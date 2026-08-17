import argparse
import os
from pathlib import Path
import sys


os.environ["DATASET"] = "SEED_IV"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order
from seed_vii.analyze_all_video_mixed_effects import (
    fit_family,
    long_outcome_table,
    plot_posthoc,
)
from seed_vii.analyze_fc_isfc_joint import (
    add_secondary_gate,
    apply_secondary_correction,
    channel_pair_distances,
    cross_channel_absolute_values,
    fc_isfc_magnitude_coupling,
)
from seed_vii.analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
    max_f_permutation,
    plot_channel_templates,
    scalar_values,
)


EMOTIONS = ["sad", "fear", "happy"]
COLORS = {"sad": "#636363", "fear": "#4575b4", "happy": "#1a9850"}
LABELS = {
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}
LABEL_TO_EMOTION = {0: "neutral", 1: "sad", 2: "fear", 3: "happy"}
FORMULA = (
    "value ~ C(emotion, Treatment(reference='sad'))"
    " + C(session_id) + duration_z"
)
REDUCED_FORMULA = "value ~ C(session_id) + duration_z"
DEFAULT_PREPROCESSED_PATH = ROOT / "derivatives/preprocessed/SEED_IV_v2"
DEFAULT_OUTPUT_PATH = (
    ROOT / "derivatives/connectivity/SEED_IV/all_video_replication_preproc_v2"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Replicate the SEED-VII beta |ISFC| fear effect in SEED-IV."
    )
    parser.add_argument(
        "--preprocessed-path",
        type=Path,
        default=DEFAULT_PREPROCESSED_PATH,
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--permutations", type=int, default=10000)
    return parser.parse_args()


def stimulus_table():
    rows = []
    ranks = {emotion: 0 for emotion in EMOTIONS}
    for session_id, labels in LABELS.items():
        for trial_order, label in enumerate(labels, start=1):
            emotion = LABEL_TO_EMOTION[label]
            if emotion not in EMOTIONS:
                continue
            ranks[emotion] += 1
            rows.append({
                "stimulus_id": (session_id - 1) * 24 + trial_order,
                "session_id": session_id,
                "trial_order": trial_order,
                "emotion": emotion,
                "emotion_rank": ranks[emotion],
                "reliable_high_segment_fraction": np.nan,
            })
    table = pd.DataFrame(rows)
    assert table["emotion"].value_counts().to_dict() == {
        emotion: 18 for emotion in EMOTIONS
    }
    return table


def observation_table(subjects, stimuli, stimulus_metadata):
    stimulus = stimuli.merge(
        stimulus_metadata[["stimulus_id", "n_subjects", "n_4s_windows"]],
        on="stimulus_id",
        validate="one_to_one",
    )
    n_stimuli = len(stimulus)
    table = pd.DataFrame({
        "subject_id": np.repeat(subjects, n_stimuli),
        "stimulus_id": np.tile(stimulus["stimulus_id"], len(subjects)),
        "session_id": np.tile(stimulus["session_id"], len(subjects)),
        "emotion": np.tile(stimulus["emotion"], len(subjects)),
        "n_4s_windows": np.tile(stimulus["n_4s_windows"], len(subjects)),
    })
    table["subject_session"] = (
        table["subject_id"].astype(str) + "_" + table["session_id"].astype(str)
    )
    table["duration_z"] = (
        table["n_4s_windows"] - table["n_4s_windows"].mean()
    ) / table["n_4s_windows"].std()
    table["all_observations"] = 1
    return table


def average_by_emotion(stimulus_z, stimuli):
    return np.moveaxis(
        np.asarray([
            np.nanmean(
                stimulus_z[stimuli["emotion"].to_numpy() == emotion],
                axis=0,
            )
            for emotion in EMOTIONS
        ]),
        1,
        0,
    )


def confirmatory_contrast(posthoc):
    row = posthoc[
        (posthoc["band"] == "beta")
        & (posthoc["metric"] == "cross_channel_mean_abs_z")
        & (posthoc["emotion_1"] == "sad")
        & (posthoc["emotion_2"] == "fear")
    ].iloc[0]
    return pd.DataFrame([{
        "contrast": "fear_minus_sad",
        "band": "beta",
        "metric": "cross_channel_mean_abs_z",
        "estimate_z": -row["estimate_z"],
        "standard_error": row["standard_error"],
        "ci_95_low_z": -row["ci_95_high_z"],
        "ci_95_high_z": -row["ci_95_low_z"],
        "z_value": -row["z_value"],
        "confirmatory_two_sided_p": row["p_value"],
        "three_contrast_holm_p": row["holm_p"],
        "ten_outcome_omnibus_holm_p": row["omnibus_holm_p"],
    }])


def plot_primary_means(output_path, means, omnibus):
    figure, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    metrics = ["same_channel_mean_z", "cross_channel_mean_abs_z"]
    ylabels = ["adjusted mean Fisher z", "adjusted mean |Fisher z|"]
    for row_index, (metric, ylabel) in enumerate(zip(metrics, ylabels)):
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            rows = means[
                (means["band"] == band) & (means["metric"] == metric)
            ].set_index("emotion").reindex(EMOTIONS)
            p_value = omnibus[
                (omnibus["band"] == band) & (omnibus["metric"] == metric)
            ]["holm_p"].iloc[0]
            positions = np.arange(len(EMOTIONS))
            axis.errorbar(
                positions,
                rows["adjusted_mean_z"],
                yerr=1.96 * rows["standard_error"],
                color="#303030",
                capsize=2,
            )
            axis.scatter(
                positions,
                rows["adjusted_mean_z"],
                color=[COLORS[emotion] for emotion in EMOTIONS],
                zorder=3,
            )
            axis.set_title(f"{band}\nHolm p={p_value:.3g}")
            axis.set_xticks(positions)
            axis.set_xticklabels(EMOTIONS, rotation=35, ha="right")
            if band_index == 0:
                axis.set_ylabel(ylabel)
    figure.suptitle(
        "SEED-IV all 54 non-neutral videos: mixed-effects ISFC replication"
    )
    figure.tight_layout()
    figure_path = output_path / "figures"
    figure_path.mkdir(parents=True, exist_ok=True)
    for path in (
        output_path / "seed_iv_adjusted_isfc_means.png",
        figure_path / "all_video_adjusted_scalar_means.png",
    ):
        figure.savefig(path, dpi=300)
    plt.close(figure)


def plot_beta_topomaps(output_path, emotion_z, channels, confirmatory):
    beta_index = list(BANDS).index("beta")
    beta = np.abs(emotion_z[:, :, beta_index]).copy()
    diagonal = np.arange(len(channels))
    beta[..., diagonal, diagonal] = np.nan
    strength = np.nanmean(beta, axis=-1)
    sad = strength[:, EMOTIONS.index("sad")].mean(axis=0)
    fear = strength[:, EMOTIONS.index("fear")].mean(axis=0)
    difference = fear - sad

    info = mne.create_info(list(channels), 1.0, "eeg")
    info.set_montage(
        mne.channels.read_custom_montage(
            ROOT / "data/SEED_VII/src/channel_62_pos.locs"
        )
    )
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    limits = (min(sad.min(), fear.min()), max(sad.max(), fear.max()))
    for axis, values, title in zip(axes[:2], [fear, sad], ["Fear", "Sadness"]):
        mean_image, _ = mne.viz.plot_topomap(
            values,
            info,
            axes=axis,
            show=False,
            cmap="magma",
            vlim=limits,
            contours=6,
            sensors="k.",
        )
        axis.set_title(title)
    limit = np.max(np.abs(difference))
    difference_image, _ = mne.viz.plot_topomap(
        difference,
        info,
        axes=axes[2],
        show=False,
        cmap="RdBu_r",
        vlim=(-limit, limit),
        contours=6,
        sensors="k.",
    )
    axes[2].set_title("Fear − sadness")
    figure.colorbar(mean_image, ax=axes[:2], label="mean |Fisher z|", shrink=0.8)
    figure.colorbar(
        difference_image,
        ax=axes[2],
        label="difference",
        shrink=0.8,
    )
    p_value = confirmatory["confirmatory_two_sided_p"].iloc[0]
    figure.suptitle(
        "SEED-IV beta |ISFC| node strength "
        f"(descriptive; whole-scalp fear−sadness p={p_value:.3g})"
    )
    figure.text(0.5, 0.01, "No electrode-wise inference", ha="center")
    figure_path = output_path / "figures"
    figure_path.mkdir(parents=True, exist_ok=True)
    for path in (
        output_path / "seed_iv_beta_isfc_topomaps.png",
        figure_path / "beta_isfc_node_strength_topomaps.png",
    ):
        figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_secondary_means(output_path, fc_means, coupling_means, corrected):
    figure, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    for row_index, (analysis, means, ylabel) in enumerate((
        ("within_subject_fc", fc_means, "adjusted mean |Fisher-z FC|"),
        ("fc_isfc_coupling", coupling_means, "adjusted FC–ISFC coupling z"),
    )):
        p_values = corrected[corrected["analysis"] == analysis].set_index("band")
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            rows = means[means["band"] == band].set_index("emotion").reindex(EMOTIONS)
            positions = np.arange(len(EMOTIONS))
            axis.errorbar(
                positions,
                rows["adjusted_mean_z"],
                yerr=1.96 * rows["standard_error"],
                color="#303030",
                capsize=2,
            )
            axis.scatter(
                positions,
                rows["adjusted_mean_z"],
                color=[COLORS[emotion] for emotion in EMOTIONS],
                zorder=3,
            )
            axis.set_title(
                f"{band}\nsecondary Holm p="
                f"{p_values.loc[band, 'secondary_holm_p']:.3g}"
            )
            axis.set_xticks(positions)
            axis.set_xticklabels(EMOTIONS, rotation=35, ha="right")
            if band_index == 0:
                axis.set_ylabel(ylabel)
    figure.suptitle("SEED-IV secondary FC and FC–ISFC coupling")
    figure.tight_layout()
    figure_path = output_path / "sensitivities/fc_isfc_joint/figures"
    figure_path.mkdir(parents=True, exist_ok=True)
    for path in (
        output_path / "seed_iv_fc_isfc_adjusted_means.png",
        figure_path / "fc_isfc_adjusted_means.png",
    ):
        figure.savefig(path, dpi=300)
    plt.close(figure)


def plot_confirmatory_beta(output_path, confirmatory):
    row = confirmatory.iloc[0]
    figure, axis = plt.subplots(figsize=(8, 2.8))
    axis.errorbar(
        row["estimate_z"],
        0,
        xerr=[[row["estimate_z"] - row["ci_95_low_z"]],
              [row["ci_95_high_z"] - row["estimate_z"]]],
        fmt="o",
        color=COLORS["fear"],
        capsize=4,
    )
    axis.axvline(0, color="#969696", linewidth=1)
    axis.set_yticks([0])
    axis.set_yticklabels(["fear − sadness"])
    axis.set_xlabel("adjusted beta mean |Fisher-z ISFC| difference, 95% CI")
    axis.set_title(
        "Locked SEED-IV replication contrast\n"
        f"targeted p={row['confirmatory_two_sided_p']:.3g}; "
        f"3-contrast Holm p={row['three_contrast_holm_p']:.3g}; "
        f"10-outcome omnibus Holm p={row['ten_outcome_omnibus_holm_p']:.3g}"
    )
    figure.tight_layout()
    figure_path = output_path / "figures"
    figure_path.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        figure_path / "confirmatory_beta_fear_vs_sad.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_fixed_all18(output_path, omnibus):
    metric_labels = {
        "same_channel_mean_z": "ISC",
        "cross_channel_mean_abs_z": "|ISFC|",
    }
    rows = omnibus.set_index(["band", "metric"])
    outcomes = [
        (band, metric)
        for band in BANDS
        for metric in metric_labels
    ]
    values = np.asarray([
        rows.loc[outcome, "partial_eta_squared"] for outcome in outcomes
    ])[None]
    corrected = np.asarray([
        rows.loc[outcome, "max_f_fwer_p"] for outcome in outcomes
    ])
    figure, axis = plt.subplots(figsize=(14, 2.8))
    image = axis.imshow(values, cmap="viridis", vmin=0, vmax=values.max())
    axis.set_xticks(range(len(outcomes)))
    axis.set_xticklabels(
        [f"{band}\n{metric_labels[metric]}" for band, metric in outcomes]
    )
    axis.set_yticks([0])
    axis.set_yticklabels(["all 18 per emotion\n(observed clips)"])
    for index, p_value in enumerate(corrected):
        if p_value < 0.05:
            axis.text(index, 0, "*", ha="center", va="center")
    axis.set_title(
        "SEED-IV fixed-stimulus sensitivity: videos averaged within participant and emotion\n"
        "* max-F FWER p < .05 across 10 outcomes; video-to-video variance is not modeled"
    )
    figure.colorbar(image, ax=axis, label="partial eta squared", shrink=0.8)
    figure.tight_layout()
    figure_path = output_path / "figures"
    figure_path.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        figure_path / "stimulus_set_scalar_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_report(
    output_path,
    confirmatory,
    primary_omnibus,
    consistency,
    secondary,
):
    result = confirmatory.iloc[0]
    beta_omnibus = primary_omnibus[
        (primary_omnibus["band"] == "beta")
        & (primary_omnibus["metric"] == "cross_channel_mean_abs_z")
    ].iloc[0]
    direction = "greater" if result.estimate_z > 0 else "lower"
    text = f"""# SEED-IV replication

## Confirmatory method

The locked replication endpoint was whole-scalp beta-band cross-channel mean
absolute leave-one-subject-out ISFC for fear versus sadness. The analysis used
all 18 fear and 18 sadness videos within the full three-nonneutral-emotion
mixed model, with session and video duration as fixed covariates and random
intercepts for participant, participant-session, and video.

## Confirmatory result

Fear was {direction} than sadness by {abs(result.estimate_z):.4f} Fisher-z
units (95% CI [{result.ci_95_low_z:.4f}, {result.ci_95_high_z:.4f}]),
two-sided confirmatory p={result.confirmatory_two_sided_p:.4g}. The beta
|ISFC| three-emotion omnibus test had chi-square({int(beta_omnibus.df)})=
{beta_omnibus.likelihood_ratio_chi2:.2f}, raw p=
{beta_omnibus.likelihood_ratio_p:.4g}, and Holm p=
{beta_omnibus.holm_p:.4g} across the 10 ISFC/ISC outcomes.

The participant-level direction was fear greater than sadness in
{int(consistency.n_positive.iloc[0])}/{int(consistency.n_subjects.iloc[0])}
participants (two-sided sign-test p={consistency.sign_test_p.iloc[0]:.4g}).

## Secondary results

No within-subject FC omnibus test survived the joint 10-outcome secondary Holm
family. FC–ISFC edge-pattern coupling showed corrected emotion effects in
delta (Holm p={secondary.query("analysis == 'fc_isfc_coupling' and band == 'delta'").secondary_holm_p.iloc[0]:.4g}),
beta (Holm p={secondary.query("analysis == 'fc_isfc_coupling' and band == 'beta'").secondary_holm_p.iloc[0]:.4g}),
and gamma (Holm p={secondary.query("analysis == 'fc_isfc_coupling' and band == 'gamma'").secondary_holm_p.iloc[0]:.4g}).
These coupling findings are explicitly secondary and do not alter the locked
beta |ISFC| replication test.

## Scope

This is a stimulus-generalization replication because individual videos were
retained and video identity was modeled as a random effect. Rating-ranked
top-k analyses were not performed because SEED-IV does not provide comparable
participant intensity ratings. The topographic figure is descriptive and does
not imply electrode-wise statistical significance.
"""
    (output_path / "RESULTS.md").write_text(text)


def main():
    args = parse_args()
    args.output_path.mkdir(parents=True, exist_ok=True)
    stimuli = stimulus_table()
    metadata = pd.read_csv(args.preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, "SEED_IV"), dtype=str)
    cache_path = args.output_path / "extracted_outcomes.npz"

    if cache_path.exists():
        with np.load(cache_path) as cache:
            isfc_scalar = cache["isfc_scalar"]
            fc_scalar = cache["fc_scalar"]
            coupling = cache["coupling"]
            emotion_z = cache["emotion_z"]
        stimulus_metadata = pd.read_csv(args.output_path / "stimulus_metadata.csv")
        exclusions = pd.read_csv(args.output_path / "excluded_subject_stimuli.csv")
    else:
        isfc, stimulus_metadata, exclusions, fc = load_subject_stimulus_matrices(
            args.preprocessed_path,
            stimuli,
            subjects,
            include_within_subject=True,
        )
        isfc_z = np.arctanh(
            np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999)
        )
        fc_z = np.arctanh(
            np.clip(np.moveaxis(fc, 1, 0), -0.999999, 0.999999)
        )
        isfc_scalar, scalar_metadata = scalar_values(isfc_z)
        fc_scalar, _ = cross_channel_absolute_values(
            fc_z,
            "within_subject_mean_abs_z",
        )
        coupling = fc_isfc_magnitude_coupling(
            fc_z,
            isfc_z,
            channel_pair_distances(channels),
        )
        emotion_z = average_by_emotion(
            np.moveaxis(isfc_z, 0, 1),
            stimuli,
        )
        stimulus_metadata.to_csv(args.output_path / "stimulus_metadata.csv", index=False)
        exclusions.to_csv(args.output_path / "excluded_subject_stimuli.csv", index=False)
        np.savez_compressed(
            cache_path,
            isfc_scalar=isfc_scalar,
            fc_scalar=fc_scalar,
            coupling=coupling,
            emotion_z=emotion_z,
        )

    scalar_metadata = [
        {"band": band, "metric": metric}
        for band in BANDS
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z")
    ]
    fc_metadata = [
        {"band": band, "metric": "within_subject_mean_abs_z"}
        for band in BANDS
    ]
    coupling_metadata = [
        {"band": band, "metric": "fc_isfc_magnitude_coupling_z"}
        for band in BANDS
    ]
    base = observation_table(subjects, stimuli, stimulus_metadata)

    primary_omnibus, primary_means, primary_posthoc = fit_family(
        base,
        isfc_scalar,
        scalar_metadata,
        FORMULA,
        REDUCED_FORMULA,
        "SEED-IV ISFC",
        EMOTIONS,
    )
    confirmatory = confirmatory_contrast(primary_posthoc)

    fc_omnibus, fc_means, fc_posthoc = fit_family(
        base, fc_scalar, fc_metadata, FORMULA, REDUCED_FORMULA, "SEED-IV FC", EMOTIONS
    )
    coupling_omnibus, coupling_means, coupling_posthoc = fit_family(
        base,
        coupling,
        coupling_metadata,
        FORMULA,
        REDUCED_FORMULA,
        "SEED-IV FC-ISFC coupling",
        EMOTIONS,
    )
    secondary = apply_secondary_correction(fc_omnibus, coupling_omnibus)
    fc_posthoc = add_secondary_gate(fc_posthoc, secondary, "within_subject_fc")
    coupling_posthoc = add_secondary_gate(
        coupling_posthoc,
        secondary,
        "fc_isfc_coupling",
    )

    beta_index = next(
        index
        for index, outcome in enumerate(scalar_metadata)
        if outcome == {"band": "beta", "metric": "cross_channel_mean_abs_z"}
    )
    fear = np.nanmean(
        isfc_scalar[:, stimuli["emotion"].to_numpy() == "fear", beta_index],
        axis=1,
    )
    sad = np.nanmean(
        isfc_scalar[:, stimuli["emotion"].to_numpy() == "sad", beta_index],
        axis=1,
    )
    difference = fear - sad
    consistency = pd.DataFrame([{
        "contrast": "fear_minus_sad",
        "n_subjects": len(difference),
        "n_positive": int((difference > 0).sum()),
        "n_negative": int((difference < 0).sum()),
        "mean_difference_z": difference.mean(),
        "sign_test_p": binomtest(int((difference > 0).sum()), len(difference)).pvalue,
    }])

    fixed = max_f_permutation(emotion_z_to_scalar(emotion_z), args.permutations)
    fixed_omnibus = pd.DataFrame(scalar_metadata)
    for column, values in fixed.items():
        fixed_omnibus[column] = values

    stimuli.to_csv(args.output_path / "all_nonneutral_stimuli.csv", index=False)
    long_outcome_table(base, isfc_scalar, scalar_metadata).to_csv(
        args.output_path / "subject_stimulus_isfc_scalar.csv", index=False
    )
    primary_omnibus.to_csv(args.output_path / "isfc_scalar_omnibus.csv", index=False)
    primary_means.to_csv(args.output_path / "isfc_scalar_adjusted_means.csv", index=False)
    primary_posthoc.to_csv(args.output_path / "isfc_scalar_posthoc.csv", index=False)
    confirmatory.to_csv(args.output_path / "confirmatory_beta_fear_vs_sad.csv", index=False)
    fc_omnibus.to_csv(args.output_path / "fc_scalar_omnibus.csv", index=False)
    fc_means.to_csv(args.output_path / "fc_scalar_adjusted_means.csv", index=False)
    fc_posthoc.to_csv(args.output_path / "fc_scalar_posthoc.csv", index=False)
    coupling_omnibus.to_csv(args.output_path / "fc_isfc_coupling_omnibus.csv", index=False)
    coupling_means.to_csv(args.output_path / "fc_isfc_coupling_adjusted_means.csv", index=False)
    coupling_posthoc.to_csv(args.output_path / "fc_isfc_coupling_posthoc.csv", index=False)
    secondary.to_csv(args.output_path / "secondary_omnibus_correction.csv", index=False)
    consistency.to_csv(args.output_path / "participant_direction_consistency.csv", index=False)
    fixed_omnibus.to_csv(args.output_path / "fixed_all18_scalar_omnibus.csv", index=False)

    plot_primary_means(args.output_path, primary_means, primary_omnibus)
    plot_beta_topomaps(args.output_path, emotion_z, channels, confirmatory)
    plot_confirmatory_beta(args.output_path, confirmatory)
    plot_fixed_all18(args.output_path, fixed_omnibus)
    plot_channel_templates(
        args.output_path,
        np.tanh(emotion_z.mean(axis=0)),
        channels,
        EMOTIONS,
    )
    figure_path = args.output_path / "figures"
    plot_posthoc(
        figure_path,
        primary_posthoc,
        "scalar",
        ["band", "metric"],
    )
    plot_secondary_means(
        args.output_path,
        fc_means,
        coupling_means,
        secondary,
    )
    secondary_figure_path = (
        args.output_path / "sensitivities/fc_isfc_joint/figures"
    )
    plot_posthoc(
        secondary_figure_path,
        fc_posthoc,
        "fc_scalar",
        ["band", "metric"],
    )
    plot_posthoc(
        secondary_figure_path,
        coupling_posthoc,
        "fc_isfc_coupling",
        ["band", "metric"],
    )
    write_report(
        args.output_path,
        confirmatory,
        primary_omnibus,
        consistency,
        secondary,
    )


def emotion_z_to_scalar(emotion_z):
    return scalar_values(emotion_z)[0]


if __name__ == "__main__":
    main()
