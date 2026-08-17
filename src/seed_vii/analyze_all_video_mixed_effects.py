import argparse
from itertools import combinations
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/seed_vii"))

from analyze_top3_emotion_differences import (
    BANDS,
    EMOTION_COLORS,
    EMOTIONS,
    REGIONS,
    average_stimuli_by_emotion,
    load_subject_stimulus_matrices,
    max_f_permutation,
    omnibus_table,
    plot_channel_templates,
    regional_values,
    scalar_values,
)
from psd_config import DATASET, load_channel_order


PRIMARY_FORMULA = (
    "value ~ C(emotion, Treatment(reference='anger'))"
    " + C(session_id) + duration_z"
)
PRIMARY_REDUCED_FORMULA = "value ~ C(session_id) + duration_z"
INTENSITY_FORMULA = PRIMARY_FORMULA + " + mean_intensity_z"
INTENSITY_REDUCED_FORMULA = (
    PRIMARY_REDUCED_FORMULA + " + mean_intensity_z"
)
EQUAL_DURATION_FORMULA = (
    "value ~ C(emotion, Treatment(reference='anger')) + C(session_id)"
)
EQUAL_DURATION_REDUCED_FORMULA = "value ~ C(session_id)"
ALL_EMOTIONS = [*EMOTIONS, "neutral"]
RANKING_FILE = (
    ROOT
    / "derivatives/connectivity/SEED_VII/stimulus_selection"
    / "stimulus_reliability.csv"
)
EQUAL_DURATION_WINDOWS = 13
RANDOM_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit crossed participant, participant-session, and stimulus "
            "mixed-effects models to all non-neutral SEED-VII videos."
        )
    )
    parser.add_argument("--preprocessed-dataset", default="SEED_VII_v2")
    parser.add_argument("--ranking-file", type=Path, default=RANKING_FILE)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def prepare_all_stimuli(ranking_file):
    ranking = pd.read_csv(ranking_file)
    ranking = ranking[ranking["emotion"].isin(EMOTIONS)].copy()
    ranking["emotion"] = pd.Categorical(
        ranking["emotion"], EMOTIONS, ordered=True
    )
    ranking = ranking.sort_values(["emotion", "emotion_rank"])
    counts = ranking.groupby("emotion", observed=True).size()
    assert counts.reindex(EMOTIONS).eq(12).all(), counts.to_dict()
    return ranking.reset_index(drop=True)


def prepare_neutral_stimuli(ranking_file):
    neutral = pd.read_csv(ranking_file)
    neutral = neutral[neutral["emotion"] == "neutral"].copy()
    assert len(neutral) == 8
    return neutral.sort_values("stimulus_id").reset_index(drop=True)


def observation_table(subjects, stimuli, stimulus_metadata):
    stimulus_table = stimuli.merge(
        stimulus_metadata[
            ["stimulus_id", "n_subjects", "n_4s_windows"]
        ],
        on="stimulus_id",
        validate="one_to_one",
    )
    n_subjects = len(subjects)
    n_stimuli = len(stimulus_table)
    table = pd.DataFrame({
        "subject_id": np.repeat(subjects, n_stimuli),
        "stimulus_id": np.tile(stimulus_table["stimulus_id"], n_subjects),
        "session_id": np.tile(stimulus_table["session_id"], n_subjects),
        "emotion": np.tile(stimulus_table["emotion"].astype(str), n_subjects),
        "emotion_rank": np.tile(stimulus_table["emotion_rank"], n_subjects),
        "n_4s_windows": np.tile(stimulus_table["n_4s_windows"], n_subjects),
        "mean_intensity": np.tile(stimulus_table["mean_intensity"], n_subjects),
    })
    table["subject_session"] = (
        table["subject_id"].astype(str)
        + "_"
        + table["session_id"].astype(str)
    )
    table["duration_z"] = (
        table["n_4s_windows"] - table["n_4s_windows"].mean()
    ) / table["n_4s_windows"].std()
    table["mean_intensity_z"] = (
        table["mean_intensity"] - table["mean_intensity"].mean()
    ) / table["mean_intensity"].std()
    table["all_observations"] = 1
    return table


def emotion_vector(emotion, fixed_names, reference_emotion="anger"):
    vector = np.zeros(len(fixed_names))
    if "Intercept" in fixed_names:
        vector[fixed_names.index("Intercept")] = 1
    if emotion != reference_emotion:
        suffix = f"[T.{emotion}]"
        index = next(
            i
            for i, name in enumerate(fixed_names)
            if name.startswith("C(emotion") and name.endswith(suffix)
        )
        vector[index] = 1
    session_indices = [
        index
        for index, name in enumerate(fixed_names)
        if name.startswith("C(session_id)")
    ]
    for index in session_indices:
        vector[index] = 1 / (len(session_indices) + 1)
    return vector


def joint_emotion_wald(parameters, covariance):
    emotion_names = [
        name for name in parameters.index if name.startswith("C(emotion")
    ]
    estimates = parameters.loc[emotion_names].to_numpy()
    emotion_covariance = covariance.loc[
        emotion_names, emotion_names
    ].to_numpy()
    statistic = float(
        estimates @ np.linalg.pinv(emotion_covariance) @ estimates
    )
    return statistic, len(emotion_names), chi2.sf(statistic, len(emotion_names))


def fit_outcome(
    base_table,
    values,
    formula,
    reduced_formula,
    outcome,
    emotions=EMOTIONS,
):
    model_data = base_table.copy()
    model_data["value"] = values.ravel()
    model_data = model_data[np.isfinite(model_data["value"])].copy()
    model = smf.mixedlm(
        formula,
        model_data,
        groups=model_data["all_observations"],
        re_formula="0",
        vc_formula={
            "subject": "0 + C(subject_id)",
            "subject_session": "0 + C(subject_session)",
            "stimulus": "0 + C(stimulus_id)",
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = model.fit(
            reml=False,
            method=["powell", "cg"],
            maxiter=1000,
            disp=False,
        )
        reduced_model = smf.mixedlm(
            reduced_formula,
            model_data,
            groups=model_data["all_observations"],
            re_formula="0",
            vc_formula={
                "subject": "0 + C(subject_id)",
                "subject_session": "0 + C(subject_session)",
                "stimulus": "0 + C(stimulus_id)",
            },
        )
        reduced_fitted = reduced_model.fit(
            reml=False,
            method=["powell", "cg"],
            maxiter=1000,
            disp=False,
        )

    fixed_names = fitted.fe_params.index.tolist()
    fixed_covariance = fitted.cov_params().loc[
        fixed_names, fixed_names
    ]
    wald, degrees_freedom, p_value = joint_emotion_wald(
        fitted.fe_params,
        fixed_covariance,
    )
    likelihood_ratio = max(0.0, 2 * (fitted.llf - reduced_fitted.llf))
    variance_components = dict(zip(model.exog_vc.names, fitted.vcomp))
    fixed_variance = np.var(model.exog @ fitted.fe_params.to_numpy())
    total_variance = fixed_variance + fitted.vcomp.sum() + fitted.scale

    omnibus = {
        **outcome,
        "n_observations": len(model_data),
        "n_subjects": model_data["subject_id"].nunique(),
        "n_stimuli": model_data["stimulus_id"].nunique(),
        "converged": fitted.converged,
        "reduced_converged": reduced_fitted.converged,
        "likelihood_ratio_chi2": likelihood_ratio,
        "likelihood_ratio_p": chi2.sf(
            likelihood_ratio, degrees_freedom
        ),
        "wald_chi2": wald,
        "df": degrees_freedom,
        "wald_p": p_value,
        "marginal_r2": fixed_variance / total_variance,
        "subject_variance": variance_components["subject"],
        "subject_session_variance": variance_components["subject_session"],
        "stimulus_variance": variance_components["stimulus"],
        "residual_variance": fitted.scale,
        "log_likelihood": fitted.llf,
        "reduced_log_likelihood": reduced_fitted.llf,
        "aic": fitted.aic,
    }

    means = []
    emotion_vectors = {}
    for emotion in emotions:
        vector = emotion_vector(emotion, fixed_names, emotions[0])
        emotion_vectors[emotion] = vector
        estimate = vector @ fitted.fe_params.to_numpy()
        standard_error = np.sqrt(
            vector @ fixed_covariance.to_numpy() @ vector
        )
        means.append({
            **outcome,
            "emotion": emotion,
            "adjusted_mean_z": estimate,
            "standard_error": standard_error,
            "ci_95_low_z": estimate - 1.96 * standard_error,
            "ci_95_high_z": estimate + 1.96 * standard_error,
        })

    contrasts = []
    for emotion_1, emotion_2 in combinations(emotions, 2):
        vector = emotion_vectors[emotion_1] - emotion_vectors[emotion_2]
        estimate = vector @ fitted.fe_params.to_numpy()
        standard_error = np.sqrt(
            vector @ fixed_covariance.to_numpy() @ vector
        )
        z_value = estimate / standard_error
        contrasts.append({
            **outcome,
            "emotion_1": emotion_1,
            "emotion_2": emotion_2,
            "contrast": f"{emotion_1}_minus_{emotion_2}",
            "estimate_z": estimate,
            "standard_error": standard_error,
            "ci_95_low_z": estimate - 1.96 * standard_error,
            "ci_95_high_z": estimate + 1.96 * standard_error,
            "z_value": z_value,
            "p_value": 2 * norm.sf(abs(z_value)),
        })
    return omnibus, means, contrasts


def fit_family(
    base_table,
    values,
    metadata,
    formula,
    reduced_formula,
    family_name,
    emotions=EMOTIONS,
):
    omnibus_rows = []
    mean_rows = []
    contrast_rows = []
    for outcome_index, outcome in enumerate(metadata):
        omnibus, means, contrasts = fit_outcome(
            base_table,
            values[..., outcome_index],
            formula,
            reduced_formula,
            {"outcome_index": outcome_index, **outcome},
            emotions,
        )
        omnibus_rows.append(omnibus)
        mean_rows.extend(means)
        contrast_rows.extend(contrasts)
        print(
            f"{family_name}: {outcome_index + 1}/{len(metadata)} "
            "models, converged="
            f"{omnibus['converged']}/{omnibus['reduced_converged']}",
            flush=True,
        )

    omnibus = pd.DataFrame(omnibus_rows)
    omnibus["holm_p"] = multipletests(
        omnibus["likelihood_ratio_p"], method="holm"
    )[1]
    omnibus["fdr_bh_p"] = multipletests(
        omnibus["likelihood_ratio_p"], method="fdr_bh"
    )[1]

    means = pd.DataFrame(mean_rows).merge(
        omnibus[["outcome_index", "holm_p"]].rename(
            columns={"holm_p": "omnibus_holm_p"}
        ),
        on="outcome_index",
        validate="many_to_one",
    )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["holm_p"] = contrasts.groupby("outcome_index")[
        "p_value"
    ].transform(lambda values: multipletests(values, method="holm")[1])
    contrasts["fdr_bh_p"] = contrasts.groupby("outcome_index")[
        "p_value"
    ].transform(lambda values: multipletests(values, method="fdr_bh")[1])
    contrasts = contrasts.merge(
        omnibus[["outcome_index", "holm_p"]].rename(
            columns={"holm_p": "omnibus_holm_p"}
        ),
        on="outcome_index",
        validate="many_to_one",
    )
    contrasts["omnibus_gate_pass"] = contrasts["omnibus_holm_p"] < 0.05
    return omnibus, means, contrasts


def long_outcome_table(base_table, values, metadata):
    frames = []
    for outcome_index, outcome in enumerate(metadata):
        frame = base_table.copy()
        frame["value"] = values[..., outcome_index].ravel()
        for column, value in outcome.items():
            frame[column] = value
        frames.append(frame[np.isfinite(frame["value"])])
    return pd.concat(frames, ignore_index=True)


def stimulus_set_sensitivity(
    stimulus_matrices,
    stimuli,
    channels,
    n_permutations,
    random_seed,
):
    scalar_frames = []
    region_frames = []
    for set_name, maximum_rank in [
        ("top_1", 1),
        ("top_3", 3),
        ("top_5", 5),
        ("all_12", 12),
    ]:
        selected = stimuli[stimuli["emotion_rank"] <= maximum_rank]
        indices = stimuli.index.get_indexer(selected.index)
        _, emotion_z = average_stimuli_by_emotion(
            stimulus_matrices[indices],
            selected,
        )
        scalar, scalar_metadata = scalar_values(emotion_z)
        regions, region_metadata = regional_values(emotion_z, channels)
        scalar_results = omnibus_table(
            scalar,
            scalar_metadata,
            n_permutations,
            random_seed,
        )
        region_results = omnibus_table(
            regions,
            region_metadata,
            n_permutations,
            random_seed + 2,
        )
        for results in (scalar_results, region_results):
            results.insert(0, "stimulus_set", set_name)
            results.insert(1, "stimuli_per_emotion", maximum_rank)
        scalar_frames.append(scalar_results)
        region_frames.append(region_results)
        print(f"Completed {set_name} permutation sensitivity", flush=True)
    return (
        pd.concat(scalar_frames, ignore_index=True),
        pd.concat(region_frames, ignore_index=True),
    )


def plot_adjusted_scalar_means(
    output_path,
    means,
    emotions=EMOTIONS,
    filename="all_video_adjusted_scalar_means.png",
    title="All 72 videos: session- and duration-adjusted mixed-effects estimates",
):
    figure, axes = plt.subplots(2, len(BANDS), figsize=(16, 7), sharex=True)
    metrics = ["same_channel_mean_z", "cross_channel_mean_abs_z"]
    for row_index, metric in enumerate(metrics):
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            rows = means[
                (means["metric"] == metric) & (means["band"] == band)
            ].set_index("emotion").reindex(emotions)
            positions = np.arange(len(emotions))
            axis.errorbar(
                positions,
                rows["adjusted_mean_z"],
                yerr=1.96 * rows["standard_error"],
                color="#252525",
                linewidth=1,
                capsize=2,
            )
            axis.scatter(
                positions,
                rows["adjusted_mean_z"],
                color=[EMOTION_COLORS.get(emotion, "#969696") for emotion in emotions],
                zorder=3,
            )
            p_value = rows["omnibus_holm_p"].iloc[0]
            axis.set_title(f"{band}\nHolm p={p_value:.3g}")
            axis.set_xticks(positions)
            axis.set_xticklabels(emotions, rotation=45, ha="right")
            if band_index == 0:
                axis.set_ylabel(
                    "adjusted mean Fisher z"
                    if row_index == 0
                    else "adjusted mean absolute Fisher z"
                )
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(
        output_path / filename,
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def region_matrix(rows, value_column):
    region_names = list(REGIONS)
    matrix = np.full((len(region_names), len(region_names)), np.nan)
    for row in rows.itertuples(index=False):
        first = region_names.index(row.region_1)
        second = region_names.index(row.region_2)
        matrix[first, second] = getattr(row, value_column)
        matrix[second, first] = getattr(row, value_column)
    return matrix


def plot_region_omnibus(
    output_path,
    omnibus,
    filename="all_video_region_omnibus.png",
    title="All-video regional mixed-effects emotion tests",
):
    region_names = list(REGIONS)
    maximum = omnibus["likelihood_ratio_chi2"].max()
    figure, axes = plt.subplots(1, len(BANDS), figsize=(18, 4.2))
    for band_index, band in enumerate(BANDS):
        rows = omnibus[omnibus["band"] == band]
        image = axes[band_index].imshow(
            region_matrix(rows, "likelihood_ratio_chi2"),
            cmap="viridis",
            vmin=0,
            vmax=maximum,
        )
        axes[band_index].set_title(band)
        axes[band_index].set_xticks(range(len(region_names)))
        axes[band_index].set_xticklabels(
            region_names, rotation=45, ha="right", fontsize=8
        )
        axes[band_index].set_yticks(range(len(region_names)))
        axes[band_index].set_yticklabels(
            region_names if band_index == 0 else [], fontsize=8
        )
        for row in rows[rows["holm_p"] < 0.05].itertuples(index=False):
            first = region_names.index(row.region_1)
            second = region_names.index(row.region_2)
            axes[band_index].text(second, first, "*", ha="center", va="center")
            if first != second:
                axes[band_index].text(first, second, "*", ha="center", va="center")
    figure.suptitle(
        f"{title}\n* Holm FWER p < .05 across 75 region-band outcomes"
    )
    figure.colorbar(
        image,
        ax=axes.tolist(),
        fraction=0.02,
        pad=0.02,
        label="likelihood-ratio chi-square",
    )
    figure.savefig(
        output_path / filename,
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_posthoc(output_path, contrasts, prefix, label_columns):
    rows = contrasts[
        contrasts["omnibus_gate_pass"] & (contrasts["holm_p"] < 0.05)
    ].sort_values("holm_p").head(30)
    figure, axis = plt.subplots(figsize=(10, max(3, 0.28 * len(rows) + 1.5)))
    if rows.empty:
        axis.text(
            0.5,
            0.5,
            "No contrast passed omnibus gating and Holm FWER p < .05",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.axis("off")
    else:
        labels = rows.apply(
            lambda row: " | ".join(
                [str(row[column]) for column in label_columns]
                + [row["contrast"]]
            ),
            axis=1,
        )
        positions = np.arange(len(rows))
        axis.errorbar(
            rows["estimate_z"],
            positions,
            xerr=np.vstack([
                rows["estimate_z"] - rows["ci_95_low_z"],
                rows["ci_95_high_z"] - rows["estimate_z"],
            ]),
            fmt="o",
            color="#252525",
            capsize=2,
        )
        axis.axvline(0, color="#969696", linewidth=1)
        axis.set_yticks(positions)
        axis.set_yticklabels(labels, fontsize=8)
        axis.invert_yaxis()
        axis.set_xlabel("adjusted mixed-model difference (Fisher z), 95% CI")
    axis.set_title("All-video significant gated emotion contrasts")
    figure.tight_layout()
    figure.savefig(
        output_path / f"all_video_{prefix}_posthoc.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_stimulus_set_sensitivity(output_path, scalar_results):
    set_names = ["top_1", "top_3", "top_5", "all_12"]
    set_labels = [
        "top 1 per emotion",
        "top 3 per emotion",
        "top 5 per emotion",
        "all 12 per emotion\n(observed clips)",
    ]
    outcomes = [
        (band, metric)
        for band in BANDS
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z")
    ]
    matrix = np.asarray([
        [
            scalar_results[
                (scalar_results["stimulus_set"] == set_name)
                & (scalar_results["band"] == band)
                & (scalar_results["metric"] == metric)
            ]["partial_eta_squared"].iloc[0]
            for band, metric in outcomes
        ]
        for set_name in set_names
    ])
    figure, axis = plt.subplots(figsize=(13, 4))
    image = axis.imshow(matrix, cmap="viridis", aspect="auto", vmin=0)
    for row_index, set_name in enumerate(set_names):
        for column_index, (band, metric) in enumerate(outcomes):
            p_value = scalar_results[
                (scalar_results["stimulus_set"] == set_name)
                & (scalar_results["band"] == band)
                & (scalar_results["metric"] == metric)
            ]["max_f_fwer_p"].iloc[0]
            if p_value < 0.05:
                axis.text(column_index, row_index, "*", ha="center", va="center")
    axis.set_yticks(range(len(set_names)))
    axis.set_yticklabels(set_labels)
    axis.set_xticks(range(len(outcomes)))
    axis.set_xticklabels(
        [
            f"{band}\n{'ISC' if metric.startswith('same') else '|ISFC|'}"
            for band, metric in outcomes
        ],
        fontsize=8,
    )
    axis.set_title(
        "Fixed-stimulus sensitivity: videos averaged within participant and emotion\n"
        "* max-F FWER p < .05 within each 10-outcome family; "
        "video-to-video variance is not modeled"
    )
    axis.set_ylabel("Videos averaged per emotion")
    figure.colorbar(image, ax=axis, label="partial eta squared")
    figure.tight_layout()
    figure.savefig(
        output_path / "stimulus_set_scalar_sensitivity.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_model_sensitivity(output_path, variants):
    outcomes = [
        (band, metric)
        for band in BANDS
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z")
    ]
    matrix = np.asarray([
        [
            frame[
                (frame["band"] == band) & (frame["metric"] == metric)
            ]["holm_p"].iloc[0]
            for band, metric in outcomes
        ]
        for _, frame in variants
    ])
    figure, axis = plt.subplots(figsize=(13, 3.5))
    image = axis.imshow(
        -np.log10(np.maximum(matrix, 1e-12)),
        cmap="magma",
        aspect="auto",
    )
    for row, column in zip(*np.where(matrix < 0.05)):
        axis.text(column, row, "*", color="white", ha="center", va="center")
    axis.set_yticks(range(len(variants)))
    axis.set_yticklabels([name for name, _ in variants])
    axis.set_xticks(range(len(outcomes)))
    axis.set_xticklabels(
        [
            f"{band}\n{'ISC' if metric.startswith('same') else '|ISFC|'}"
            for band, metric in outcomes
        ],
        fontsize=8,
    )
    axis.set_title("All-video mixed-model sensitivity (* Holm FWER p < .05)")
    figure.colorbar(image, ax=axis, label="-log10(Holm p)")
    figure.tight_layout()
    figure.savefig(
        output_path / "mixed_model_scalar_sensitivity.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_beta_isfc_topomaps(output_path, subject_emotion_z, channels):
    """Plot descriptive electrode contributions to the beta |ISFC| result."""
    beta_index = list(BANDS).index("beta")
    beta_z = np.abs(subject_emotion_z[:, :, beta_index]).copy()
    diagonal = np.arange(len(channels))
    beta_z[..., diagonal, diagonal] = np.nan
    node_strength = np.nanmean(beta_z, axis=-1)
    assert node_strength.shape[-1] == len(channels)

    emotion_index = {emotion: index for index, emotion in enumerate(EMOTIONS)}
    displayed = ["fear", "disgust", "sad"]
    means = [
        node_strength[:, emotion_index[emotion]].mean(axis=0)
        for emotion in displayed
    ]
    contrasts = [means[0] - means[1], means[0] - means[2]]

    montage = mne.channels.read_custom_montage(
        ROOT / "data/SEED_VII/src/channel_62_pos.locs"
    )
    info = mne.create_info(list(channels), sfreq=1.0, ch_types="eeg")
    info.set_montage(montage)

    figure = plt.figure(figsize=(16, 4))
    grid = figure.add_gridspec(
        1,
        7,
        width_ratios=[1, 1, 1, 0.07, 1, 1, 0.07],
        left=0.03,
        right=0.96,
        bottom=0.17,
        top=0.78,
        wspace=0.35,
    )
    axes = [figure.add_subplot(grid[0, index]) for index in (0, 1, 2, 4, 5)]
    mean_colorbar_axis = figure.add_subplot(grid[0, 3])
    contrast_colorbar_axis = figure.add_subplot(grid[0, 6])
    mean_limits = (min(map(np.min, means)), max(map(np.max, means)))
    contrast_limit = max(
        np.max(np.abs(values)) for values in contrasts
    )

    for axis, values, title in zip(
        axes[:3], means, ["Fear", "Disgust", "Sadness"]
    ):
        mean_image, _ = mne.viz.plot_topomap(
            values,
            info,
            axes=axis,
            show=False,
            cmap="magma",
            vlim=mean_limits,
            contours=6,
            sensors="k.",
        )
        axis.set_title(title, fontsize=13)

    for axis, values, title in zip(
        axes[3:], contrasts, ["Fear − disgust", "Fear − sadness"]
    ):
        contrast_image, _ = mne.viz.plot_topomap(
            values,
            info,
            axes=axis,
            show=False,
            cmap="RdBu_r",
            vlim=(-contrast_limit, contrast_limit),
            contours=6,
            sensors="k.",
        )
        axis.set_title(title, fontsize=13)

    figure.suptitle(
        "All-video beta |ISFC| node strength (descriptive)", fontsize=16
    )
    figure.colorbar(
        mean_image,
        cax=mean_colorbar_axis,
        label="mean |Fisher z|",
    )
    figure.colorbar(
        contrast_image,
        cax=contrast_colorbar_axis,
        label="difference in mean |Fisher z|",
    )
    figure.text(
        0.5,
        0.015,
        "Corresponding whole-scalp mixed-model contrasts: both Holm p=.008; "
        "no electrode-wise inference.",
        ha="center",
        fontsize=10,
    )
    figure.savefig(
        output_path / "beta_isfc_node_strength_topomaps.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_methods(output_path, args, full_exclusions, equal_exclusions):
    text = f"""# All-video mixed-effects analysis

The primary analysis used all 72 non-neutral SEED-VII videos and v2
preprocessing. Non-overlapping 4 s log-relative-PSD trajectories were converted
to artifact-censored leave-one-subject-out ISC/ISFC matrices. Subject-video
observations with more than 20% bad-amplitude windows were excluded
(`{len(full_exclusions)}` observations).

For each of 10 scalar and 75 regional outcomes, the primary model was:

`outcome ~ emotion + session + clip duration + (1|subject) +`
` (1|subject-session) + (1|video)`.

Emotion was tested by comparing the full model with an otherwise identical
model lacking emotion, using a five-degree-of-freedom likelihood-ratio test.
Holm FWER correction was applied separately across the 10 scalar and 75
regional omnibus families. For each outcome, the 15 emotion contrasts were
Holm-corrected as one family and interpreted only after the matching corrected
omnibus test passed. Joint Wald statistics are retained as diagnostics.

Sensitivity analyses added clip mean intensity to the scalar model, repeated
the scalar and regional models on the centered {EQUAL_DURATION_WINDOWS * 4} s of every video
(`{len(equal_exclusions)}` exclusions), refitted the full-video models using
those same retained observations, added all eight neutral videos in a secondary
seven-category model, and repeated the within-subject
permutation omnibus analysis using the top 1, top 3, top 5, and all 12 ranked
videos per emotion. Prediction, audiovisual covariates, CSD, and source-space
analyses were intentionally outside scope.

Base random seed: {args.random_seed}. Permutations per stimulus-set analysis:
{args.permutations}.
"""
    (output_path / "METHODS.md").write_text(text)


def main():
    args = parse_args()
    full_path = args.output_path / "full"
    equal_path = args.output_path / "center_52s"
    sensitivity_path = args.output_path / "sensitivities"
    matched_path = sensitivity_path / "matched_observations_full"
    neutral_path = sensitivity_path / "neutral_inclusive"
    figure_path = args.output_path / "figures"
    for path in (
        full_path,
        equal_path,
        sensitivity_path,
        matched_path,
        neutral_path,
        figure_path,
    ):
        path.mkdir(parents=True, exist_ok=True)

    preprocessed_path = (
        ROOT / "derivatives/preprocessed" / args.preprocessed_dataset
    )
    stimuli = prepare_all_stimuli(args.ranking_file)
    preprocessed_metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    subjects = np.sort(preprocessed_metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, DATASET), dtype=str)

    print("Extracting all-video full-clip subject matrices", flush=True)
    matrices, stimulus_metadata, exclusions = load_subject_stimulus_matrices(
        preprocessed_path,
        stimuli,
        subjects,
    )
    stimulus_z = np.arctanh(np.clip(matrices, -0.999999, 0.999999))
    subject_stimulus_z = np.moveaxis(stimulus_z, 1, 0)
    _, subject_emotion_z = average_stimuli_by_emotion(matrices, stimuli)
    emotion_templates = np.tanh(subject_emotion_z.mean(axis=0))
    scalar, scalar_metadata = scalar_values(subject_stimulus_z)
    regions, region_metadata = regional_values(subject_stimulus_z, channels)
    base_table = observation_table(subjects, stimuli, stimulus_metadata)

    scalar_omnibus, scalar_means, scalar_posthoc = fit_family(
        base_table,
        scalar,
        scalar_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "primary scalar",
    )
    region_omnibus, region_means, region_posthoc = fit_family(
        base_table,
        regions,
        region_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "primary region",
    )
    intensity_omnibus, _, _ = fit_family(
        base_table,
        scalar,
        scalar_metadata,
        INTENSITY_FORMULA,
        INTENSITY_REDUCED_FORMULA,
        "intensity-adjusted scalar",
    )
    set_scalar, set_regions = stimulus_set_sensitivity(
        matrices,
        stimuli,
        channels,
        args.permutations,
        args.random_seed,
    )

    print("Extracting eight neutral full-clip matrices", flush=True)
    neutral_stimuli = prepare_neutral_stimuli(args.ranking_file)
    neutral_matrices, neutral_metadata, neutral_exclusions = (
        load_subject_stimulus_matrices(
            preprocessed_path,
            neutral_stimuli,
            subjects,
        )
    )
    all_emotion_stimuli = pd.concat(
        [stimuli, neutral_stimuli], ignore_index=True
    )
    all_emotion_stimuli["emotion"] = all_emotion_stimuli["emotion"].astype(str)
    all_emotion_metadata = pd.concat(
        [stimulus_metadata, neutral_metadata], ignore_index=True
    )
    all_emotion_z = np.moveaxis(
        np.arctanh(
            np.clip(
                np.concatenate([matrices, neutral_matrices]),
                -0.999999,
                0.999999,
            )
        ),
        1,
        0,
    )
    neutral_scalar, _ = scalar_values(all_emotion_z)
    neutral_regions, _ = regional_values(all_emotion_z, channels)
    neutral_base = observation_table(
        subjects,
        all_emotion_stimuli,
        all_emotion_metadata,
    )
    neutral_scalar_omnibus, neutral_scalar_means, neutral_scalar_posthoc = (
        fit_family(
            neutral_base,
            neutral_scalar,
            scalar_metadata,
            PRIMARY_FORMULA,
            PRIMARY_REDUCED_FORMULA,
            "neutral-inclusive scalar",
            ALL_EMOTIONS,
        )
    )
    neutral_region_omnibus, neutral_region_means, neutral_region_posthoc = (
        fit_family(
            neutral_base,
            neutral_regions,
            region_metadata,
            PRIMARY_FORMULA,
            PRIMARY_REDUCED_FORMULA,
            "neutral-inclusive region",
            ALL_EMOTIONS,
        )
    )

    stimuli.to_csv(full_path / "all_stimuli.csv", index=False)
    stimulus_metadata.to_csv(
        full_path / "stimulus_metadata.csv", index=False
    )
    exclusions.to_csv(
        full_path / "excluded_subject_stimuli.csv", index=False
    )
    long_outcome_table(base_table, scalar, scalar_metadata).to_csv(
        full_path / "subject_stimulus_scalar.csv", index=False
    )
    long_outcome_table(base_table, regions, region_metadata).to_csv(
        full_path / "subject_stimulus_regions.csv", index=False
    )
    scalar_omnibus.to_csv(full_path / "scalar_omnibus.csv", index=False)
    scalar_means.to_csv(full_path / "scalar_adjusted_means.csv", index=False)
    scalar_posthoc.to_csv(full_path / "scalar_posthoc.csv", index=False)
    region_omnibus.to_csv(full_path / "region_omnibus.csv", index=False)
    region_means.to_csv(full_path / "region_adjusted_means.csv", index=False)
    region_posthoc.to_csv(full_path / "region_posthoc.csv", index=False)
    np.savez_compressed(
        full_path / "subject_emotion_matrices.npz",
        fisher_z=subject_emotion_z.astype(np.float32),
        subjects=subjects,
        emotions=np.asarray(EMOTIONS),
        bands=np.asarray(list(BANDS)),
        channels=channels,
    )
    np.savez_compressed(
        full_path / "emotion_templates.npz",
        correlation=emotion_templates.astype(np.float32),
        emotions=np.asarray(EMOTIONS),
        bands=np.asarray(list(BANDS)),
        channels=channels,
    )
    intensity_omnibus.to_csv(
        sensitivity_path / "intensity_adjusted_scalar_omnibus.csv",
        index=False,
    )
    set_scalar.to_csv(
        sensitivity_path / "stimulus_set_scalar_omnibus.csv", index=False
    )
    set_regions.to_csv(
        sensitivity_path / "stimulus_set_region_omnibus.csv", index=False
    )
    all_emotion_stimuli.to_csv(
        neutral_path / "all_80_stimuli.csv", index=False
    )
    all_emotion_metadata.to_csv(
        neutral_path / "stimulus_metadata.csv", index=False
    )
    pd.concat([exclusions, neutral_exclusions], ignore_index=True).to_csv(
        neutral_path / "excluded_subject_stimuli.csv", index=False
    )
    long_outcome_table(
        neutral_base, neutral_scalar, scalar_metadata
    ).to_csv(neutral_path / "subject_stimulus_scalar.csv", index=False)
    long_outcome_table(
        neutral_base, neutral_regions, region_metadata
    ).to_csv(neutral_path / "subject_stimulus_regions.csv", index=False)
    neutral_scalar_omnibus.to_csv(
        neutral_path / "scalar_omnibus.csv", index=False
    )
    neutral_scalar_means.to_csv(
        neutral_path / "scalar_adjusted_means.csv", index=False
    )
    neutral_scalar_posthoc.to_csv(
        neutral_path / "scalar_posthoc.csv", index=False
    )
    neutral_region_omnibus.to_csv(
        neutral_path / "region_omnibus.csv", index=False
    )
    neutral_region_means.to_csv(
        neutral_path / "region_adjusted_means.csv", index=False
    )
    neutral_region_posthoc.to_csv(
        neutral_path / "region_posthoc.csv", index=False
    )

    del (
        matrices,
        neutral_matrices,
        all_emotion_z,
        neutral_scalar,
        neutral_regions,
        stimulus_z,
        subject_stimulus_z,
        subject_emotion_z,
    )
    print("Extracting centered 52 s equal-duration matrices", flush=True)
    equal_matrices, equal_metadata, equal_exclusions = (
        load_subject_stimulus_matrices(
            preprocessed_path,
            stimuli,
            subjects,
            n_windows=EQUAL_DURATION_WINDOWS,
        )
    )
    equal_z = np.moveaxis(
        np.arctanh(np.clip(equal_matrices, -0.999999, 0.999999)),
        1,
        0,
    )
    equal_scalar, _ = scalar_values(equal_z)
    equal_regions, _ = regional_values(equal_z, channels)
    equal_base = observation_table(subjects, stimuli, equal_metadata)
    equal_omnibus, equal_means, equal_posthoc = fit_family(
        equal_base,
        equal_scalar,
        scalar_metadata,
        EQUAL_DURATION_FORMULA,
        EQUAL_DURATION_REDUCED_FORMULA,
        "equal-duration scalar",
    )
    equal_region_omnibus, equal_region_means, equal_region_posthoc = fit_family(
        equal_base,
        equal_regions,
        region_metadata,
        EQUAL_DURATION_FORMULA,
        EQUAL_DURATION_REDUCED_FORMULA,
        "equal-duration region",
    )
    retained = np.isfinite(equal_scalar[..., 0])
    matched_scalar = np.where(retained[..., None], scalar, np.nan)
    matched_regions = np.where(retained[..., None], regions, np.nan)
    matched_scalar_omnibus, matched_scalar_means, matched_scalar_posthoc = (
        fit_family(
            base_table,
            matched_scalar,
            scalar_metadata,
            PRIMARY_FORMULA,
            PRIMARY_REDUCED_FORMULA,
            "matched-observation full-video scalar",
        )
    )
    matched_region_omnibus, matched_region_means, matched_region_posthoc = (
        fit_family(
            base_table,
            matched_regions,
            region_metadata,
            PRIMARY_FORMULA,
            PRIMARY_REDUCED_FORMULA,
            "matched-observation full-video region",
        )
    )
    equal_metadata.to_csv(
        equal_path / "stimulus_metadata.csv", index=False
    )
    equal_exclusions.to_csv(
        equal_path / "excluded_subject_stimuli.csv", index=False
    )
    equal_omnibus.to_csv(equal_path / "scalar_omnibus.csv", index=False)
    equal_means.to_csv(equal_path / "scalar_adjusted_means.csv", index=False)
    equal_posthoc.to_csv(equal_path / "scalar_posthoc.csv", index=False)
    equal_region_omnibus.to_csv(
        equal_path / "region_omnibus.csv", index=False
    )
    equal_region_means.to_csv(
        equal_path / "region_adjusted_means.csv", index=False
    )
    equal_region_posthoc.to_csv(
        equal_path / "region_posthoc.csv", index=False
    )
    equal_exclusions.to_csv(
        matched_path / "excluded_to_match_center_52s.csv", index=False
    )
    matched_scalar_omnibus.to_csv(
        matched_path / "scalar_omnibus.csv", index=False
    )
    matched_scalar_means.to_csv(
        matched_path / "scalar_adjusted_means.csv", index=False
    )
    matched_scalar_posthoc.to_csv(
        matched_path / "scalar_posthoc.csv", index=False
    )
    matched_region_omnibus.to_csv(
        matched_path / "region_omnibus.csv", index=False
    )
    matched_region_means.to_csv(
        matched_path / "region_adjusted_means.csv", index=False
    )
    matched_region_posthoc.to_csv(
        matched_path / "region_posthoc.csv", index=False
    )

    plot_adjusted_scalar_means(figure_path, scalar_means)
    plot_region_omnibus(figure_path, region_omnibus)
    plot_region_omnibus(
        figure_path,
        equal_region_omnibus,
        filename="equal_duration_region_omnibus.png",
        title="Centered 52 s regional mixed-effects emotion tests",
    )
    plot_region_omnibus(
        figure_path,
        neutral_region_omnibus,
        filename="neutral_inclusive_region_omnibus.png",
        title="All 80 videos: neutral-inclusive regional emotion tests",
    )
    plot_posthoc(
        figure_path,
        scalar_posthoc,
        "scalar",
        ["band", "metric"],
    )
    plot_posthoc(
        figure_path,
        region_posthoc,
        "region",
        ["band", "region_1", "region_2"],
    )
    plot_stimulus_set_sensitivity(figure_path, set_scalar)
    plot_channel_templates(args.output_path, emotion_templates, channels)
    plot_beta_isfc_topomaps(figure_path, subject_emotion_z, channels)
    plot_adjusted_scalar_means(
        figure_path,
        neutral_scalar_means,
        emotions=ALL_EMOTIONS,
        filename="neutral_inclusive_adjusted_scalar_means.png",
        title="All 80 videos: neutral-inclusive adjusted estimates",
    )
    plot_posthoc(
        figure_path,
        neutral_scalar_posthoc,
        "neutral_inclusive_scalar",
        ["band", "metric"],
    )
    plot_posthoc(
        figure_path,
        neutral_region_posthoc,
        "neutral_inclusive_region",
        ["band", "region_1", "region_2"],
    )
    plot_model_sensitivity(
        figure_path,
        [
            ("Full clips: primary\n(n=1,430)", scalar_omnibus),
            (
                "Full clips: same rows as 52 s\n(n=1,415)",
                matched_scalar_omnibus,
            ),
            (
                "Full clips + rated-intensity covariate\n(n=1,430)",
                intensity_omnibus,
            ),
            ("Centered 52 s only\n(n=1,415)", equal_omnibus),
        ],
    )
    write_methods(args.output_path, args, exclusions, equal_exclusions)

    print(f"Saved all-video analysis to {args.output_path}", flush=True)
    print(
        "Primary Holm-significant outcomes: "
        f"scalar={(scalar_omnibus['holm_p'] < 0.05).sum()}/10, "
        f"regional={(region_omnibus['holm_p'] < 0.05).sum()}/75",
        flush=True,
    )


if __name__ == "__main__":
    main()
