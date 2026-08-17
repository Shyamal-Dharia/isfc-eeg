import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from plot_inter_subject_log_relative_psd_isc_templates import (
    save_emotion_template_figures,
)


DEFAULT_INPUT_PATH = (
    ROOT
    / "derivatives"
    / "connectivity"
    / "SEED_VII"
    / "selected_reliable_stimuli_log_relative_psd_isfc"
    / "full"
)
DEFAULT_SELECTION_FILE = (
    ROOT
    / "derivatives"
    / "connectivity"
    / "SEED_VII"
    / "stimulus_selection"
    / "selected_stimuli.csv"
)
CORRELATION_LIMIT = 0.999999
RANDOM_SEED = 42
EMOTION_COLORS = {
    "anger": "#d73027",
    "disgust": "#7b3294",
    "fear": "#4575b4",
    "happy": "#1a9850",
    "sad": "#636363",
    "surprise": "#fdae61",
}


def summarize_isc_matrix(matrix):
    z_values = np.arctanh(
        np.clip(matrix, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    )
    same_channel = np.eye(matrix.shape[-1], dtype=bool)
    cross_channel = ~same_channel
    same_mean_z = z_values[same_channel].mean()
    cross_mean_z = z_values[cross_channel].mean()

    return {
        "same_channel_mean_z": same_mean_z,
        "same_channel_mean_r": np.tanh(same_mean_z),
        "cross_channel_mean_z": cross_mean_z,
        "cross_channel_mean_r": np.tanh(cross_mean_z),
        "cross_channel_mean_abs_z": np.abs(z_values[cross_channel]).mean(),
    }


def summarize_distance_matrix(matrix):
    same_channel = np.eye(matrix.shape[-1], dtype=bool)
    return {
        "same_channel_mean_wasserstein": matrix[same_channel].mean(),
        "cross_channel_mean_wasserstein": matrix[~same_channel].mean(),
    }


def load_stimulus_summaries(input_path, selection_file):
    metadata = pd.read_csv(input_path / "metadata.csv")
    selection = pd.read_csv(selection_file)
    reliability_columns = [
        "stimulus_id",
        "emotion_rank",
        "mean_intensity",
        "high_rating_fraction",
        "reliable_high_segment_count",
        "reliable_high_segment_fraction",
    ]
    metadata = metadata.merge(
        selection[reliability_columns],
        left_on="trial",
        right_on="stimulus_id",
        validate="one_to_one",
    )

    rows = []
    for row in metadata.itertuples(index=False):
        with np.load(input_path / row.log_relative_psd_isc_file) as data:
            isc = data["log_relative_psd_isc"]
            wasserstein = data["log_relative_psd_wasserstein"]
            bands = data["bands"].astype(str)

        for band_index, band in enumerate(bands):
            rows.append({
                "stimulus_id": row.stimulus_id,
                "session_id": row.session_id,
                "emotion": row.emotion,
                "emotion_rank": row.emotion_rank,
                "band": band,
                "n_subjects": row.n_subjects,
                "n_subject_pairs": row.n_subject_pairs,
                "n_4s_windows": row.n_psd_windows,
                "mean_intensity": row.mean_intensity,
                "high_rating_fraction": row.high_rating_fraction,
                "reliable_high_segment_count": (
                    row.reliable_high_segment_count
                ),
                "reliable_high_segment_fraction": (
                    row.reliable_high_segment_fraction
                ),
                **summarize_isc_matrix(isc[band_index]),
                **summarize_distance_matrix(wasserstein[band_index]),
            })

    return pd.DataFrame(rows)


def summarize_emotions(stimulus_summary):
    summary = (
        stimulus_summary
        .groupby(["emotion", "band"], sort=True)
        .agg(
            n_stimuli=("stimulus_id", "nunique"),
            mean_reliable_high_segment_fraction=(
                "reliable_high_segment_fraction",
                "mean",
            ),
            same_channel_mean_z=("same_channel_mean_z", "mean"),
            same_channel_sd_z=("same_channel_mean_z", "std"),
            cross_channel_mean_z=("cross_channel_mean_z", "mean"),
            cross_channel_sd_z=("cross_channel_mean_z", "std"),
            cross_channel_mean_abs_z=("cross_channel_mean_abs_z", "mean"),
            cross_channel_sd_abs_z=("cross_channel_mean_abs_z", "std"),
            same_channel_mean_wasserstein=(
                "same_channel_mean_wasserstein",
                "mean",
            ),
            cross_channel_mean_wasserstein=(
                "cross_channel_mean_wasserstein",
                "mean",
            ),
        )
        .reset_index()
    )
    summary["same_channel_mean_r"] = np.tanh(
        summary["same_channel_mean_z"]
    )
    summary["cross_channel_mean_r"] = np.tanh(
        summary["cross_channel_mean_z"]
    )
    return summary


def reliability_associations(stimulus_summary):
    rows = []
    predictors = [
        "mean_intensity",
        "high_rating_fraction",
        "reliable_high_segment_fraction",
    ]
    outcomes = [
        "same_channel_mean_z",
        "cross_channel_mean_z",
        "cross_channel_mean_abs_z",
    ]

    for band, group in stimulus_summary.groupby("band", sort=False):
        for predictor in predictors:
            for outcome in outcomes:
                rho = spearmanr(
                    group[predictor],
                    group[outcome],
                ).statistic
                rows.append({
                    "band": band,
                    "n_stimuli": group["stimulus_id"].nunique(),
                    "predictor": predictor,
                    "outcome": outcome,
                    "spearman_rho": rho,
                    "interpretation": (
                        "exploratory; selected clips and emotion are confounded"
                    ),
                })

    return pd.DataFrame(rows)


def partial_f_statistics(values, reduced_design, full_design):
    reduced_fit = reduced_design @ (
        np.linalg.pinv(reduced_design) @ values
    )
    full_fit = full_design @ (np.linalg.pinv(full_design) @ values)
    reduced_rss = ((values - reduced_fit) ** 2).sum(axis=0)
    full_rss = ((values - full_fit) ** 2).sum(axis=0)
    numerator_df = (
        np.linalg.matrix_rank(full_design)
        - np.linalg.matrix_rank(reduced_design)
    )
    denominator_df = len(values) - np.linalg.matrix_rank(full_design)
    statistics = (
        (reduced_rss - full_rss) / numerator_df
    ) / (full_rss / denominator_df)
    return np.maximum(statistics, 0), numerator_df, denominator_df


def emotion_omnibus_permutation(
    stimulus_summary,
    n_permutations=10000,
    random_seed=RANDOM_SEED,
):
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    table = (
        stimulus_summary
        .pivot(
            index=["stimulus_id", "session_id", "emotion"],
            columns="band",
            values="cross_channel_mean_abs_z",
        )
        .reset_index()
        .sort_values("stimulus_id")
        .reset_index(drop=True)
    )
    values = table[bands].to_numpy()
    intercept = np.ones((len(table), 1))
    session_terms = pd.get_dummies(
        table["session_id"],
        drop_first=True,
        dtype=float,
    ).to_numpy()
    emotion_terms = pd.get_dummies(
        table["emotion"],
        drop_first=True,
        dtype=float,
    ).to_numpy()
    reduced_design = np.column_stack([intercept, session_terms])
    full_design = np.column_stack([
        intercept,
        session_terms,
        emotion_terms,
    ])
    observed, numerator_df, denominator_df = partial_f_statistics(
        values,
        reduced_design,
        full_design,
    )

    reduced_fit = reduced_design @ (
        np.linalg.pinv(reduced_design) @ values
    )
    reduced_residuals = values - reduced_fit
    raw_exceedances = np.zeros(len(bands), dtype=int)
    max_exceedances = np.zeros(len(bands), dtype=int)
    random = np.random.default_rng(random_seed)

    for _ in range(n_permutations):
        permuted = reduced_fit + reduced_residuals[
            random.permutation(len(table))
        ]
        permuted_statistics, _, _ = partial_f_statistics(
            permuted,
            reduced_design,
            full_design,
        )
        raw_exceedances += permuted_statistics >= observed
        max_exceedances += permuted_statistics.max() >= observed

    raw_p = (raw_exceedances + 1) / (n_permutations + 1)
    fwer_p = (max_exceedances + 1) / (n_permutations + 1)
    return pd.DataFrame({
        "band": bands,
        "n_stimuli": len(table),
        "n_emotions": table["emotion"].nunique(),
        "observed_partial_f": observed,
        "numerator_df": numerator_df,
        "denominator_df": denominator_df,
        "partial_eta_squared": (
            observed * numerator_df
        ) / (observed * numerator_df + denominator_df),
        "raw_permutation_p": raw_p,
        "max_statistic_fwer_p": fwer_p,
        "n_permutations": n_permutations,
        "nuisance_adjustment": "session_id",
    })


def significance_star(p_value):
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def plot_heatmap(
    emotion_summary,
    value,
    title,
    colorbar_label,
    output_file,
):
    table = emotion_summary.pivot(
        index="emotion",
        columns="band",
        values=value,
    )
    band_order = ["delta", "theta", "alpha", "beta", "gamma"]
    table = table.reindex(columns=band_order)

    figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    image = axis.imshow(table, cmap="viridis", aspect="auto")
    axis.set_xticks(np.arange(len(table.columns)), table.columns)
    axis.set_yticks(np.arange(len(table.index)), table.index)
    axis.set_title(title)
    midpoint = (table.to_numpy().min() + table.to_numpy().max()) / 2
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            axis.text(
                column,
                row,
                f"{table.iloc[row, column]:.3f}",
                ha="center",
                va="center",
                color=(
                    "black"
                    if table.iloc[row, column] > midpoint
                    else "white"
                ),
                fontsize=8,
            )
    figure.colorbar(image, ax=axis, label=colorbar_label)
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def plot_reliability(stimulus_summary, output_file):
    emotions = sorted(stimulus_summary["emotion"].unique())
    band_colors = {
        "delta": "#440154",
        "theta": "#3b528b",
        "alpha": "#21918c",
        "beta": "#5ec962",
        "gamma": "#fde725",
    }
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(12, 7),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for axis, emotion in zip(axes.ravel(), emotions):
        rows = stimulus_summary[stimulus_summary["emotion"] == emotion]
        for band, group in rows.groupby("band", sort=False):
            group = group.sort_values("reliable_high_segment_fraction")
            axis.plot(
                group["reliable_high_segment_fraction"],
                group["cross_channel_mean_abs_z"],
                color=band_colors[band],
                linewidth=1,
                alpha=0.6,
            )
            axis.scatter(
                group["reliable_high_segment_fraction"],
                group["cross_channel_mean_abs_z"],
                color=band_colors[band],
                label=band,
                s=45,
                edgecolor="black",
                linewidth=0.3,
            )
        axis.set_title(emotion)
        axis.set_xlabel("reliable high-label coverage")
        axis.set_ylabel("mean |Fisher-z ISFC|")

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(1.08, 0.5),
        frameon=False,
        title="band",
    )
    figure.suptitle(
        "Label reliability versus cross-channel ISFC strength by emotion"
    )
    figure.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_emotion_band_profiles(
    stimulus_summary,
    omnibus_results,
    output_file,
):
    emotions = sorted(stimulus_summary["emotion"].unique())
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    corrected_p = omnibus_results.set_index("band")[
        "max_statistic_fwer_p"
    ]
    band_labels = [
        f"{band}{significance_star(corrected_p.loc[band])}"
        for band in bands
    ]
    x = np.arange(len(bands))
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(12, 7),
        sharey=True,
        constrained_layout=True,
    )

    for axis, emotion in zip(axes.ravel(), emotions):
        rows = stimulus_summary[stimulus_summary["emotion"] == emotion]
        for stimulus_id, clip in rows.groupby("stimulus_id", sort=True):
            values = (
                clip.set_index("band")
                .loc[bands, "cross_channel_mean_abs_z"]
                .to_numpy()
            )
            axis.plot(
                x,
                values,
                color="#bdbdbd",
                marker="o",
                linewidth=1,
                alpha=0.8,
                label=f"clip {stimulus_id}",
            )
        mean_values = (
            rows.groupby("band")["cross_channel_mean_abs_z"]
            .mean()
            .reindex(bands)
        )
        axis.plot(
            x,
            mean_values,
            color=EMOTION_COLORS[emotion],
            marker="o",
            linewidth=2.5,
            label="emotion mean",
        )
        axis.set_title(emotion)
        axis.set_xticks(x, band_labels, rotation=30)
        axis.set_ylabel("mean |Fisher-z ISFC|")
        axis.legend(frameon=False, fontsize=7)

    significant_bands = corrected_p[corrected_p < 0.05].index.tolist()
    correction_note = (
        "* max-statistic FWER p < .05"
        if significant_bands
        else "No band survives max-statistic FWER correction"
    )
    figure.suptitle(
        "Cross-channel ISFC strength by emotion, band, and selected clip\n"
        f"Session-adjusted omnibus emotion test: {correction_note}"
    )
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Describe ISFC in reliability-selected SEED-VII clips."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=DEFAULT_SELECTION_FILE,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=10000,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = args.output_path or args.input_path / "descriptive_analysis"
    output_path.mkdir(parents=True, exist_ok=True)

    stimulus_summary = load_stimulus_summaries(
        args.input_path,
        args.selection_file,
    )
    emotion_summary = summarize_emotions(stimulus_summary)
    associations = reliability_associations(stimulus_summary)
    omnibus_results = emotion_omnibus_permutation(
        stimulus_summary,
        n_permutations=args.permutations,
    )

    stimulus_summary.to_csv(
        output_path / "stimulus_band_summary.csv",
        index=False,
    )
    emotion_summary.to_csv(
        output_path / "emotion_band_summary.csv",
        index=False,
    )
    associations.to_csv(
        output_path / "reliability_isfc_associations.csv",
        index=False,
    )
    omnibus_results.to_csv(
        output_path / "emotion_omnibus_permutation.csv",
        index=False,
    )
    plot_heatmap(
        emotion_summary,
        "cross_channel_mean_r",
        "Mean signed cross-channel ISFC",
        "mean ISFC (r)",
        output_path / "emotion_signed_isfc.png",
    )
    plot_heatmap(
        emotion_summary,
        "cross_channel_mean_abs_z",
        "Mean absolute cross-channel ISFC strength",
        "mean |Fisher-z ISFC|",
        output_path / "emotion_absolute_isfc.png",
    )
    plot_reliability(
        stimulus_summary,
        output_path / "reliability_vs_isfc.png",
    )
    plot_emotion_band_profiles(
        stimulus_summary,
        omnibus_results,
        output_path / "emotion_band_profiles.png",
    )
    with np.load(
        args.input_path / "templates" / "emotion_templates.npz"
    ) as data:
        save_emotion_template_figures(
            output_path,
            data["log_relative_psd_isc"],
            data["emotions"].astype(str),
            data["bands"].astype(str),
            data["channels"].astype(str),
            hide_diagonal=True,
        )

    print(
        emotion_summary.pivot(
            index="emotion",
            columns="band",
            values="cross_channel_mean_r",
        ).round(3).to_string()
    )
    print("\nSession-adjusted omnibus emotion tests:")
    print(
        omnibus_results[
            [
                "band",
                "observed_partial_f",
                "raw_permutation_p",
                "max_statistic_fwer_p",
            ]
        ].round(4).to_string(index=False)
    )
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
