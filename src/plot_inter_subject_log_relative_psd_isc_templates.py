import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from psd_config import ANALYSIS_SEGMENT, DATASET, SEGMENTS


CONTRASTS = {
    "happy_vs_neutral": ("happy", "neutral"),
    "sad_vs_neutral": ("sad", "neutral"),
    "happy_vs_sad": ("happy", "sad"),
}
EMOTION_ORDER = ["happy", "neutral", "sad"]
EMOTION_COLORS = {
    "happy": "#2ca25f",
    "neutral": "#737373",
    "sad": "#d73027",
}
EMOTION_LABELS = {
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad/negative",
}
N_PERMUTATIONS = 10000
RANDOM_SEED = 42
CORRELATION_LIMIT = 0.999999

REGIONS = {
    "frontal": [
        "FP1", "FPZ", "FP2", "AF3", "AF4",
        "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
        "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    ],
    "central": [
        "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    ],
    "temporal": ["FT7", "FT8", "T7", "T8", "TP7", "TP8"],
    "parietal": [
        "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
        "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    ],
    "occipital": ["CB1", "O1", "OZ", "O2", "CB2"],
}

REGION_PLOT_ORDER = {
    "frontal": [
        "FP1", "AF3",
        "F7", "F5", "F3", "F1",
        "FC5", "FC3", "FC1",
        "FPZ", "FZ", "FCZ",
        "FC2", "FC4", "FC6",
        "F2", "F4", "F6", "F8",
        "AF4", "FP2",
    ],
    "central": [
        "C5", "C3", "C1",
        "CP5", "CP3", "CP1",
        "CZ", "CPZ",
        "CP2", "CP4", "CP6",
        "C2", "C4", "C6",
    ],
    "temporal": ["FT7", "T7", "TP7", "FT8", "T8", "TP8"],
    "parietal": [
        "P7", "P5", "P3", "P1",
        "PO7", "PO5", "PO3",
        "PZ", "POZ",
        "PO4", "PO6", "PO8",
        "P2", "P4", "P6", "P8",
    ],
    "occipital": ["CB1", "O1", "OZ", "O2", "CB2"],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot log-relative PSD ISC templates and contrasts."
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default=ANALYSIS_SEGMENT,
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=None,
        help="Use session-specific templates from session_XX.",
    )
    parser.add_argument(
        "--analysis-name",
        default="inter_subject_log_relative_psd_isc",
    )
    return parser.parse_args()


def matrix_from_edges(rows, channels, value_column):
    index = {channel: i for i, channel in enumerate(channels)}
    matrix = np.zeros((len(channels), len(channels)), dtype=float)

    for row in rows.itertuples(index=False):
        i = index[row.channel_1]
        j = index[row.channel_2]
        value = getattr(row, value_column)
        matrix[i, j] = value
        matrix[j, i] = value

    return matrix


def star_from_p_value(p_value):
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def add_stars(axis, rows, channels, correction_column):
    index = {channel: i for i, channel in enumerate(channels)}
    significant = rows[rows[correction_column] < 0.05]

    for row in significant.itertuples(index=False):
        i = index[row.channel_1]
        j = index[row.channel_2]
        star = star_from_p_value(getattr(row, correction_column))
        axis.text(
            j,
            i,
            star,
            ha="center",
            va="center",
            color="black",
            fontsize=5,
            fontweight="bold",
        )
        if i != j:
            axis.text(
                i,
                j,
                star,
                ha="center",
                va="center",
                color="black",
                fontsize=5,
                fontweight="bold",
            )


def channel_ticks(channels):
    positions = np.arange(0, len(channels), 8)
    return positions, channels[positions]


def region_ordered_channels(channels):
    available = set(channels)
    ordered = []
    region_boundaries = []
    region_labels = []
    start = 0

    for region, region_channels in REGION_PLOT_ORDER.items():
        present_channels = [
            channel for channel in region_channels
            if channel in available and channel not in ordered
        ]
        ordered.extend(present_channels)
        end = len(ordered)
        region_boundaries.append(end - 0.5)
        region_labels.append((region, (start + end - 1) / 2))
        start = end

    ordered.extend([channel for channel in channels if channel not in ordered])
    return np.asarray(ordered), region_boundaries[:-1], region_labels


def add_region_boundaries(axis, boundaries, labels, show_ylabels=True):
    for boundary in boundaries:
        axis.axhline(boundary, color="black", linewidth=0.8)
        axis.axvline(boundary, color="black", linewidth=0.8)

    positions = [position for _, position in labels]
    names = [name for name, _ in labels]
    axis.set_xticks(positions)
    axis.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(positions)
    if show_ylabels:
        axis.set_yticklabels(names, fontsize=8)
    else:
        axis.set_yticklabels([])


def add_heatmap(axis, matrix, channels, title, vmin, vmax, cmap="coolwarm"):
    image = axis.imshow(
        matrix,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    positions, labels = channel_ticks(channels)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=90, fontsize=7)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=7)
    axis.set_title(title, fontsize=10)
    axis.tick_params(length=0)
    return image


def reordered_matrix(matrix, channels, ordered_channels):
    index = {channel: i for i, channel in enumerate(channels)}
    order = [index[channel] for channel in ordered_channels]
    return matrix[np.ix_(order, order)]


def save_emotion_template_figures(
    output_path,
    templates,
    emotions,
    bands,
    channels,
    hide_diagonal=False,
):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)
    ordered_channels, boundaries, region_labels = region_ordered_channels(
        channels
    )
    plot_templates = np.asarray(templates).copy()
    if hide_diagonal:
        diagonal = np.arange(plot_templates.shape[-1])
        plot_templates[..., diagonal, diagonal] = np.nan
    color_map = plt.get_cmap("coolwarm").copy()
    color_map.set_bad("#d9d9d9")
    n_columns = min(3, len(emotions))
    n_rows = int(np.ceil(len(emotions) / n_columns))

    for band_index, band in enumerate(bands):
        matrices = np.asarray([
            reordered_matrix(
                plot_templates[emotion_index, band_index],
                channels,
                ordered_channels,
            )
            for emotion_index in range(len(emotions))
        ])
        limit = np.nanmax(np.abs(matrices))
        figure, axes = plt.subplots(
            n_rows,
            n_columns,
            figsize=(4 * n_columns, 4.2 * n_rows),
            squeeze=False,
        )
        axes = axes.ravel()

        for emotion_index, emotion in enumerate(emotions):
            image = axes[emotion_index].imshow(
                matrices[emotion_index],
                cmap=color_map,
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
                aspect="equal",
            )
            axes[emotion_index].set_title(emotion, fontsize=10)
            axes[emotion_index].tick_params(length=0)
            add_region_boundaries(
                axes[emotion_index],
                boundaries,
                region_labels,
                show_ylabels=emotion_index % n_columns == 0,
            )

        for axis in axes[len(emotions):]:
            axis.axis("off")

        connection_label = (
            "cross-channel log-relative PSD ISFC"
            if hide_diagonal
            else "log-relative PSD ISC"
        )
        figure.suptitle(
            f"{band} {connection_label} emotion templates"
        )
        figure.colorbar(
            image,
            ax=axes[:len(emotions)].tolist(),
            fraction=0.03,
            pad=0.02,
            label="correlation (r)",
        )
        figure.savefig(
            os.path.join(figure_path, f"emotion_templates_{band}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)


def save_contrast_figures(output_path, results, bands, channels):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)
    ordered_channels, boundaries, region_labels = region_ordered_channels(
        channels
    )

    value_column = "mean_log_relative_psd_isc_difference"
    for band in bands:
        matrices = []
        titles = []

        for contrast in CONTRASTS:
            rows = results[
                (results["band"] == band)
                & (results["contrast"] == contrast)
            ]
            matrix = matrix_from_edges(rows, channels, value_column)
            matrices.append(reordered_matrix(matrix, channels, ordered_channels))
            titles.append(
                f"{contrast}\nmin FWER={rows['max_statistic_fwer_p'].min():.3f}"
            )

        limit = np.max(np.abs(matrices))
        figure, axes = plt.subplots(1, len(CONTRASTS), figsize=(12, 4.5))

        for contrast_index, (axis, matrix, title, contrast) in enumerate(
            zip(axes, matrices, titles, CONTRASTS)
        ):
            image = axis.imshow(
                matrix,
                cmap="coolwarm",
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
                aspect="equal",
            )
            axis.set_title(title, fontsize=10)
            axis.tick_params(length=0)
            add_region_boundaries(
                axis,
                boundaries,
                region_labels,
                show_ylabels=contrast_index == 0,
            )
            rows = results[
                (results["band"] == band)
                & (results["contrast"] == contrast)
            ]
            add_stars(
                axis,
                rows,
                ordered_channels,
                "max_statistic_fwer_p",
            )

        figure.suptitle(
            f"{band} emotion contrasts\n"
            "stars mark max-statistic FWER p < .05"
        )
        figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
        figure.savefig(
            os.path.join(figure_path, f"emotion_contrasts_{band}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)


def save_wasserstein_contrast_figures(output_path, results, bands, channels):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)
    ordered_channels, boundaries, region_labels = region_ordered_channels(
        channels
    )

    value_column = "mean_log_relative_psd_wasserstein_difference"
    for band in bands:
        matrices = []
        titles = []

        for contrast in CONTRASTS:
            rows = results[
                (results["band"] == band)
                & (results["contrast"] == contrast)
            ]
            matrix = matrix_from_edges(rows, channels, value_column)
            matrices.append(reordered_matrix(matrix, channels, ordered_channels))
            titles.append(
                f"{contrast}\nmin FWER="
                f"{rows['wasserstein_max_statistic_fwer_p'].min():.3f}"
            )

        limit = np.max(np.abs(matrices))
        figure, axes = plt.subplots(1, len(CONTRASTS), figsize=(12, 4.5))

        for contrast_index, (axis, matrix, title, contrast) in enumerate(
            zip(axes, matrices, titles, CONTRASTS)
        ):
            image = axis.imshow(
                matrix,
                cmap="coolwarm",
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
                aspect="equal",
            )
            axis.set_title(title, fontsize=10)
            axis.tick_params(length=0)
            add_region_boundaries(
                axis,
                boundaries,
                region_labels,
                show_ylabels=contrast_index == 0,
            )
            rows = results[
                (results["band"] == band)
                & (results["contrast"] == contrast)
            ]
            add_stars(
                axis,
                rows,
                ordered_channels,
                "wasserstein_max_statistic_fwer_p",
            )

        figure.suptitle(
            f"{band} Wasserstein distance emotion contrasts\n"
            "negative values mean stronger matching in the positive condition; "
            "stars mark max-statistic FWER p < .05"
        )
        figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
        figure.savefig(
            os.path.join(figure_path, f"wasserstein_contrasts_{band}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)


def save_wasserstein_count_summary(output_path, results):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)

    rows = []
    for (contrast, band), group in results.groupby(
        ["contrast", "band"],
        sort=True,
    ):
        significant = group[group["wasserstein_fdr_q"] < 0.05]
        rows.append({
            "contrast": contrast,
            "band": band,
            "n_fdr_significant": len(significant),
            "n_negative": int(
                (
                    significant[
                        "mean_log_relative_psd_wasserstein_difference"
                    ]
                    < 0
                ).sum()
            ),
            "n_positive": int(
                (
                    significant[
                        "mean_log_relative_psd_wasserstein_difference"
                    ]
                    > 0
                ).sum()
            ),
            "min_fdr_q": group["wasserstein_fdr_q"].min(),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(
        os.path.join(figure_path, "wasserstein_fdr_count_summary.csv"),
        index=False,
    )

    bands = sorted(summary["band"].unique())
    contrasts = list(CONTRASTS)
    x = np.arange(len(bands))
    width = 0.25

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for contrast_index, contrast in enumerate(contrasts):
        values = (
            summary[summary["contrast"] == contrast]
            .set_index("band")
            .loc[bands, "n_fdr_significant"]
            .to_numpy()
        )
        axis.bar(
            x + (contrast_index - 1) * width,
            values,
            width,
            label=contrast,
        )

    axis.set_xticks(x)
    axis.set_xticklabels(bands)
    axis.set_ylabel("FDR-significant channel pairs")
    axis.set_title("Wasserstein distance significant effects by band")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(
        os.path.join(figure_path, "wasserstein_fdr_count_summary.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def unique_pair_values(matrices):
    n_channels = matrices.shape[-1]
    i, j = np.triu_indices(n_channels)
    return matrices[:, i, j].reshape(-1)


def distribution_wasserstein(values_a, values_b):
    return np.abs(np.sort(values_a) - np.sort(values_b)).mean()


def plot_emotion_distributions(axis, values_by_emotion, title, xlabel):
    pooled = np.concatenate([
        values for values in values_by_emotion.values()
        if len(values) > 0
    ])
    bins = np.linspace(pooled.min(), pooled.max(), 50)
    if np.isclose(bins[0], bins[-1]):
        bins = np.linspace(bins[0] - 0.001, bins[-1] + 0.001, 50)

    for emotion in EMOTION_ORDER:
        values = values_by_emotion.get(emotion, np.array([]))
        if len(values) == 0:
            continue

        color = EMOTION_COLORS[emotion]
        mean = values.mean()
        axis.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=color,
            label=f"{EMOTION_LABELS[emotion]} mean={mean:.3f}",
        )
        axis.axvline(mean, color=color, linestyle="--", linewidth=1.4)

    axis.set_title(title, fontsize=10)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Density")
    axis.legend(frameon=False, fontsize=8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_emotion_distribution_figures(
    output_path,
    stimulus_templates,
    stimulus_wasserstein_templates,
    stimulus_metadata,
    bands,
):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)

    summary_rows = []
    distance_rows = []
    emotions = stimulus_metadata["emotion"].to_numpy()

    for band_index, band in enumerate(bands):
        isc_by_emotion = {}
        wasserstein_by_emotion = {}

        for emotion in EMOTION_ORDER:
            selected = emotions == emotion
            isc_values = unique_pair_values(
                stimulus_templates[selected, band_index]
            )
            wasserstein_values = unique_pair_values(
                stimulus_wasserstein_templates[selected, band_index]
            )
            isc_by_emotion[emotion] = isc_values
            wasserstein_by_emotion[emotion] = wasserstein_values

            for feature, values in [
                ("log_relative_psd_isc", isc_values),
                ("log_relative_psd_wasserstein", wasserstein_values),
            ]:
                summary_rows.append({
                    "band": band,
                    "emotion": emotion,
                    "feature": feature,
                    "n_values": len(values),
                    "min": values.min(),
                    "max": values.max(),
                    "mean": values.mean(),
                    "median": np.median(values),
                    "std": values.std(ddof=0),
                })

        for feature, values_by_emotion in [
            ("log_relative_psd_isc", isc_by_emotion),
            ("log_relative_psd_wasserstein", wasserstein_by_emotion),
        ]:
            for contrast, (emotion_a, emotion_b) in CONTRASTS.items():
                values_a = values_by_emotion[emotion_a]
                values_b = values_by_emotion[emotion_b]
                distance_rows.append({
                    "band": band,
                    "contrast": contrast,
                    "emotion_a": emotion_a,
                    "emotion_b": emotion_b,
                    "feature": feature,
                    "wasserstein_distance_between_emotion_distributions": (
                        distribution_wasserstein(values_a, values_b)
                    ),
                    "mean_a": values_a.mean(),
                    "mean_b": values_b.mean(),
                    "mean_difference_a_minus_b": (
                        values_a.mean() - values_b.mean()
                    ),
                })

        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        plot_emotion_distributions(
            axes[0],
            isc_by_emotion,
            "ISC/ISFC distribution",
            "log-relative PSD ISC/ISFC",
        )
        plot_emotion_distributions(
            axes[1],
            wasserstein_by_emotion,
            "Wasserstein distance distribution",
            "distance between subject distributions",
        )
        axes[1].text(
            0.98,
            0.95,
            "lower = closer",
            transform=axes[1].transAxes,
            ha="right",
            va="top",
            fontsize=8,
        )
        figure.suptitle(f"{band} emotion-wise distributions")
        figure.tight_layout()
        figure.savefig(
            os.path.join(figure_path, f"emotion_distributions_{band}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(figure_path, "emotion_distribution_summary.csv"),
        index=False,
    )
    pd.DataFrame(distance_rows).to_csv(
        os.path.join(figure_path, "emotion_distribution_pair_distances.csv"),
        index=False,
    )


def save_significant_tables(output_path, results, channels):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)

    results = results.copy()
    results["fdr_significant"] = results["fdr_q"] < 0.05
    results["fwer_significant"] = results["max_statistic_fwer_p"] < 0.05
    results["fwer_star"] = results["max_statistic_fwer_p"].apply(star_from_p_value)

    significant_edges = results[
        results["fdr_significant"] | results["fwer_significant"]
    ].copy()
    significant_edges = significant_edges.sort_values(
        ["contrast", "max_statistic_fwer_p", "fdr_q", "permutation_p"]
    )
    significant_edges.to_csv(
        os.path.join(figure_path, "significant_edges.csv"),
        index=False,
    )

    node_rows = []
    for correction_name, column in [
        ("fdr", "fdr_q"),
        ("fwer", "max_statistic_fwer_p"),
    ]:
        significant = results[results[column] < 0.05]
        for (contrast, band), group in significant.groupby(
            ["contrast", "band"],
            sort=True,
        ):
            for channel in channels:
                mask = (
                    (group["channel_1"] == channel)
                    | (group["channel_2"] == channel)
                )
                channel_rows = group[mask]
                if len(channel_rows) == 0:
                    continue

                node_rows.append({
                    "correction": correction_name,
                    "contrast": contrast,
                    "band": band,
                    "channel": channel,
                    "n_significant_incident_edges": len(channel_rows),
                    "min_corrected_p": channel_rows[column].min(),
                    "max_abs_difference": (
                        channel_rows[
                            "mean_log_relative_psd_isc_difference"
                        ].abs().max()
                    ),
                })

    node_columns = [
        "correction",
        "contrast",
        "band",
        "channel",
        "n_significant_incident_edges",
        "min_corrected_p",
        "max_abs_difference",
    ]
    node_summary = pd.DataFrame(node_rows, columns=node_columns)
    node_summary.to_csv(
        os.path.join(figure_path, "significant_nodes.csv"),
        index=False,
    )

    fwer_nodes = node_summary[node_summary["correction"] == "fwer"]
    for contrast in CONTRASTS:
        contrast_nodes = fwer_nodes[fwer_nodes["contrast"] == contrast]
        if len(contrast_nodes) == 0:
            continue

        top_nodes = (
            contrast_nodes
            .sort_values(
                ["n_significant_incident_edges", "max_abs_difference"],
                ascending=[False, False],
            )
            .head(20)
        )
        labels = top_nodes["band"] + ":" + top_nodes["channel"]
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.barh(labels[::-1], top_nodes["n_significant_incident_edges"][::-1])
        axis.set_xlabel("FWER-significant incident edges")
        axis.set_title(f"{contrast} significant nodes")
        figure.tight_layout()
        figure.savefig(
            os.path.join(figure_path, f"significant_nodes_{contrast}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)


def fisher_z(values):
    values = np.asarray(values, dtype=np.float64)
    clipped = np.clip(values, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    return np.arctanh(clipped)


def region_pairs():
    names = list(REGIONS)
    return [
        (names[i], names[j])
        for i in range(len(names))
        for j in range(i, len(names))
    ]


def region_feature_values(stimulus_templates, bands, channels):
    channel_index = {channel: i for i, channel in enumerate(channels)}
    pairs = region_pairs()
    values = np.empty(
        (stimulus_templates.shape[0], len(bands), len(pairs)),
        dtype=np.float64,
    )

    for pair_index, (region_1, region_2) in enumerate(pairs):
        region_1_indices = np.asarray([
            channel_index[channel]
            for channel in REGIONS[region_1]
            if channel in channel_index
        ])
        region_2_indices = np.asarray([
            channel_index[channel]
            for channel in REGIONS[region_2]
            if channel in channel_index
        ])

        if region_1 == region_2:
            rows, cols = np.triu_indices(len(region_1_indices))
            selected = stimulus_templates[
                :,
                :,
                region_1_indices[rows],
                region_1_indices[cols],
            ]
        else:
            selected = stimulus_templates[
                :,
                :,
                region_1_indices[:, None],
                region_2_indices[None, :],
            ]
            selected = selected.reshape(
                stimulus_templates.shape[0],
                stimulus_templates.shape[1],
                -1,
            )

        values[:, :, pair_index] = selected.mean(axis=-1)

    return values, pairs


def calculate_contrast(values, labels, positive, negative):
    return (
        values[labels == positive].mean(axis=0)
        - values[labels == negative].mean(axis=0)
    )


def save_region_level_results(
    output_path,
    stimulus_templates,
    stimulus_metadata,
    bands,
    channels,
):
    figure_path = os.path.join(output_path, "figures")
    os.makedirs(figure_path, exist_ok=True)

    values, pairs = region_feature_values(stimulus_templates, bands, channels)
    labels = stimulus_metadata["emotion"].to_numpy()
    z_values = fisher_z(values)
    random = np.random.default_rng(RANDOM_SEED)

    observed = {
        name: calculate_contrast(z_values, labels, positive, negative)
        for name, (positive, negative) in CONTRASTS.items()
    }
    observed_r_scale = {
        name: (
            np.tanh(z_values[labels == positive].mean(axis=0))
            - np.tanh(z_values[labels == negative].mean(axis=0))
        )
        for name, (positive, negative) in CONTRASTS.items()
    }
    exceedances = {
        name: np.zeros_like(values, dtype=np.int32)
        for name, values in observed.items()
    }
    max_exceedances = {
        name: np.zeros_like(values, dtype=np.int32)
        for name, values in observed.items()
    }

    for _ in range(N_PERMUTATIONS):
        permuted_labels = random.permutation(labels)
        for name, (positive, negative) in CONTRASTS.items():
            permuted = calculate_contrast(
                z_values,
                permuted_labels,
                positive,
                negative,
            )
            absolute_permuted = np.abs(permuted)
            exceedances[name] += absolute_permuted >= np.abs(observed[name])
            max_exceedances[name] += (
                absolute_permuted.max() >= np.abs(observed[name])
            )

    rows = []
    for contrast_name in CONTRASTS:
        p_values = (
            exceedances[contrast_name] + 1
        ) / (
            N_PERMUTATIONS + 1
        )
        fwer_values = (
            max_exceedances[contrast_name] + 1
        ) / (
            N_PERMUTATIONS + 1
        )
        q_values = multipletests(
            p_values.reshape(-1),
            method="fdr_bh",
        )[1].reshape(p_values.shape)

        for band_index, band in enumerate(bands):
            for pair_index, (region_1, region_2) in enumerate(pairs):
                rows.append({
                    "contrast": contrast_name,
                    "band": band,
                    "region_1": region_1,
                    "region_2": region_2,
                    "mean_log_relative_psd_isc_difference": (
                        observed_r_scale[contrast_name][
                            band_index,
                            pair_index,
                        ]
                    ),
                    "mean_log_relative_psd_isc_z_difference": (
                        observed[contrast_name][band_index, pair_index]
                    ),
                    "permutation_p": p_values[band_index, pair_index],
                    "fdr_q": q_values[band_index, pair_index],
                    "max_statistic_fwer_p": fwer_values[
                        band_index,
                        pair_index,
                    ],
                    "n_permutations": N_PERMUTATIONS,
                })

    region_results = pd.DataFrame(rows)
    region_results.to_csv(
        os.path.join(figure_path, "region_level_contrasts.csv"),
        index=False,
    )
    save_region_figures(figure_path, region_results, bands)


def save_region_figures(figure_path, region_results, bands):
    regions = list(REGIONS)
    value_column = "mean_log_relative_psd_isc_difference"

    for band in bands:
        matrices = []
        row_groups = []
        titles = []

        for contrast in CONTRASTS:
            rows = region_results[
                (region_results["band"] == band)
                & (region_results["contrast"] == contrast)
            ]
            matrix = np.zeros((len(regions), len(regions)))
            for row in rows.itertuples(index=False):
                i = regions.index(row.region_1)
                j = regions.index(row.region_2)
                value = getattr(row, value_column)
                matrix[i, j] = value
                matrix[j, i] = value
            matrices.append(matrix)
            row_groups.append(rows)
            titles.append(
                f"{contrast}\n"
                f"min q={rows['fdr_q'].min():.3f}; "
                f"FWER={rows['max_statistic_fwer_p'].min():.3f}"
            )

        limit = np.max(np.abs(matrices))
        figure, axes = plt.subplots(1, len(CONTRASTS), figsize=(11, 4))
        for axis, matrix, rows, title in zip(
            axes,
            matrices,
            row_groups,
            titles,
        ):
            image = axis.imshow(
                matrix,
                cmap="coolwarm",
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
            axis.set_xticks(np.arange(len(regions)))
            axis.set_xticklabels(regions, rotation=45, ha="right", fontsize=8)
            axis.set_yticks(np.arange(len(regions)))
            axis.set_yticklabels(regions, fontsize=8)
            axis.set_title(title, fontsize=10)
            axis.tick_params(length=0)

            for row in rows[rows["fdr_q"] < 0.05].itertuples(index=False):
                i = regions.index(row.region_1)
                j = regions.index(row.region_2)
                star = star_from_p_value(row.fdr_q)
                axis.text(
                    j,
                    i,
                    star,
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                    fontweight="bold",
                )
                if i != j:
                    axis.text(
                        i,
                        j,
                        star,
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=9,
                        fontweight="bold",
                    )

        figure.suptitle(
            f"{band} region-level emotion contrasts\n"
            "stars mark region FDR q < .05"
        )
        figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
        figure.savefig(
            os.path.join(figure_path, f"region_contrasts_{band}.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)


def save_correction_summary(output_path, results):
    summary = []
    for contrast, group in results.groupby("contrast", sort=True):
        summary.append({
            "contrast": contrast,
            "raw_p_lt_05": int((group["permutation_p"] < 0.05).sum()),
            "fdr_q_lt_05": int((group["fdr_q"] < 0.05).sum()),
            "fwer_p_lt_05": int((group["max_statistic_fwer_p"] < 0.05).sum()),
            "min_raw_p": group["permutation_p"].min(),
            "min_fdr_q": group["fdr_q"].min(),
            "min_fwer_p": group["max_statistic_fwer_p"].min(),
        })

    summary = pd.DataFrame(summary)
    summary.to_csv(
        os.path.join(output_path, "figures", "correction_summary.csv"),
        index=False,
    )

    figure, axis = plt.subplots(figsize=(7, 4))
    x = np.arange(len(summary))
    width = 0.25
    axis.bar(x - width, summary["min_raw_p"], width, label="raw p")
    axis.bar(x, summary["min_fdr_q"], width, label="FDR q")
    axis.bar(x + width, summary["min_fwer_p"], width, label="FWER p")
    axis.axhline(0.05, color="black", linewidth=1, linestyle="--")
    axis.set_xticks(x)
    axis.set_xticklabels(summary["contrast"], rotation=20, ha="right")
    axis.set_ylabel("minimum p/q value")
    axis.set_ylim(0, 1)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(
        os.path.join(output_path, "figures", "correction_summary.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    args = parse_args()
    output_path = os.path.join(
        os.getcwd(),
        "derivatives",
        "connectivity",
        DATASET,
        args.analysis_name,
        args.segment,
    )
    if args.session_id is not None:
        output_path = os.path.join(output_path, f"session_{args.session_id:02d}")

    with np.load(os.path.join(output_path, "templates", "emotion_templates.npz")) as data:
        templates = data["log_relative_psd_isc"]
        emotions = data["emotions"].astype(str)
        bands = data["bands"].astype(str)
        channels = data["channels"].astype(str)

    with np.load(
        os.path.join(output_path, "templates", "stimulus_templates.npz"),
        allow_pickle=True,
    ) as data:
        stimulus_templates = data["log_relative_psd_isc"]
        stimulus_wasserstein_templates = data["log_relative_psd_wasserstein"]
        stimulus_metadata = pd.DataFrame({
            "trial": data["trials"],
            "emotion": data["emotions"].astype(str),
        })

    results = pd.read_csv(
        os.path.join(output_path, "permutation_tests", "emotion_contrasts.csv")
    )

    save_emotion_template_figures(
        output_path,
        templates,
        emotions,
        bands,
        channels,
    )
    save_contrast_figures(output_path, results, bands, channels)
    save_wasserstein_contrast_figures(output_path, results, bands, channels)
    save_wasserstein_count_summary(output_path, results)
    save_emotion_distribution_figures(
        output_path,
        stimulus_templates,
        stimulus_wasserstein_templates,
        stimulus_metadata,
        bands,
    )
    save_significant_tables(output_path, results, channels)
    save_correction_summary(output_path, results)
    save_region_level_results(
        output_path,
        stimulus_templates,
        stimulus_metadata,
        bands,
        channels,
    )

    print(f"Saved figures to {os.path.join(output_path, 'figures')}")


if __name__ == "__main__":
    main()
