import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from plot_inter_subject_log_relative_psd_isc_templates import (
    REGIONS,
    REGION_PLOT_ORDER,
)


DEFAULT_INPUT_PATH = (
    ROOT
    / "derivatives"
    / "connectivity"
    / "SEED_VII"
    / "all_nonneutral_log_relative_psd_isfc"
    / "full"
)
CORRELATION_LIMIT = 0.999999
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]
THRESHOLD_STANDARD_DEVIATIONS = [1, 2]
REGION_COLORS = {
    "frontal": "#d73027",
    "central": "#fc8d59",
    "temporal": "#4575b4",
    "parietal": "#91bfdb",
    "occipital": "#984ea3",
}


def hubness_scores(matrix, threshold_standard_deviations):
    z_matrix = np.arctanh(
        np.clip(matrix, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    )
    off_diagonal = ~np.eye(matrix.shape[0], dtype=bool)
    edge_values = z_matrix[off_diagonal]
    threshold = (
        edge_values.mean()
        + threshold_standard_deviations * edge_values.std()
    )
    adjacency = (z_matrix > threshold) & off_diagonal
    hubness = adjacency.sum(axis=1) / (matrix.shape[0] - 1)
    density = adjacency.sum() / off_diagonal.sum()
    return hubness, density, threshold


def channel_regions(channels):
    mapping = {}
    for region, region_channels in REGIONS.items():
        for channel in region_channels:
            if channel in channels:
                mapping[channel] = region
    return mapping


def load_stimulus_hubness(input_path):
    metadata = pd.read_csv(input_path / "metadata.csv")
    rows = []

    for row in metadata.itertuples(index=False):
        with np.load(input_path / row.log_relative_psd_isc_file) as data:
            matrices = data["log_relative_psd_isc"]
            bands = data["bands"].astype(str)
            channels = data["channels"].astype(str)

        regions = channel_regions(channels)
        for threshold_sd in THRESHOLD_STANDARD_DEVIATIONS:
            for band_index, band in enumerate(bands):
                hubness, density, threshold = hubness_scores(
                    matrices[band_index],
                    threshold_sd,
                )
                for channel, value in zip(channels, hubness):
                    rows.append({
                        "stimulus_id": row.trial,
                        "session_id": row.session_id,
                        "emotion": row.emotion,
                        "band": band,
                        "threshold_sd": threshold_sd,
                        "channel": channel,
                        "region": regions[channel],
                        "hubness": value,
                        "network_density": density,
                        "hubness_above_density": value - density,
                        "fisher_z_threshold": threshold,
                    })

    return pd.DataFrame(rows)


def summarize_common_hubness(stimulus_hubness):
    emotion_summary = (
        stimulus_hubness
        .groupby(
            ["emotion", "threshold_sd", "band", "channel", "region"],
            sort=False,
        )
        .agg(
            n_stimuli=("stimulus_id", "nunique"),
            mean_hubness=("hubness", "mean"),
            sd_hubness=("hubness", "std"),
            mean_network_density=("network_density", "mean"),
            mean_hubness_above_density=(
                "hubness_above_density",
                "mean",
            ),
        )
        .reset_index()
    )
    common_summary = (
        emotion_summary
        .groupby(
            ["threshold_sd", "band", "channel", "region"],
            sort=False,
        )
        .agg(
            n_emotions=("emotion", "nunique"),
            minimum_emotion_mean_hubness=("mean_hubness", "min"),
            mean_emotion_hubness=("mean_hubness", "mean"),
            minimum_emotion_excess_hubness=(
                "mean_hubness_above_density",
                "min",
            ),
        )
        .reset_index()
    )
    return emotion_summary, common_summary


def exact_common_hub_tests(stimulus_hubness):
    emotions = sorted(stimulus_hubness["emotion"].unique())
    channels = stimulus_hubness["channel"].drop_duplicates().tolist()
    feature_order = pd.MultiIndex.from_product(
        [
            THRESHOLD_STANDARD_DEVIATIONS,
            BAND_ORDER,
            channels,
        ],
        names=["threshold_sd", "band", "channel"],
    )
    uncorrected_p_values = []
    global_fwer_p_values = []
    observed_means = []

    for emotion in emotions:
        values = (
            stimulus_hubness[
                stimulus_hubness["emotion"] == emotion
            ]
            .pivot(
                index="stimulus_id",
                columns=["threshold_sd", "band", "channel"],
                values="hubness_above_density",
            )
            .reindex(columns=feature_order)
            .sort_index()
            .to_numpy()
        )
        observed = values.mean(axis=0)
        bit_patterns = np.arange(
            2 ** len(values),
            dtype=np.uint64,
        )[:, None]
        bits = (
            bit_patterns
            >> np.arange(len(values), dtype=np.uint64)
        ) & 1
        signs = 2 * bits.astype(float) - 1
        permutation_means = signs @ values / len(values)
        maximum_statistics = permutation_means.max(axis=1)

        observed_means.append(observed)
        uncorrected_p_values.append(
            (
                permutation_means
                >= observed[None, :] - 1e-15
            ).mean(axis=0)
        )
        global_fwer_p_values.append(
            (
                maximum_statistics[:, None]
                >= observed[None, :] - 1e-15
            ).mean(axis=0)
        )

    observed_means = np.asarray(observed_means)
    uncorrected_p_values = np.asarray(uncorrected_p_values)
    global_fwer_p_values = np.asarray(global_fwer_p_values)
    conjunction_p = uncorrected_p_values.max(axis=0)
    conjunction_global_fwer_p = global_fwer_p_values.max(axis=0)
    limiting_indices = uncorrected_p_values.argmax(axis=0)
    result = feature_order.to_frame(index=False)
    result["all_emotion_means_above_density"] = (
        observed_means > 0
    ).all(axis=0)
    result["minimum_emotion_excess_hubness"] = (
        observed_means.min(axis=0)
    )
    result["limiting_emotion"] = [
        emotions[index] for index in limiting_indices
    ]
    result["conjunction_p"] = conjunction_p
    result["conjunction_global_max_fwer_p"] = (
        conjunction_global_fwer_p
    )
    result["conjunction_fdr_q"] = multipletests(
        conjunction_p,
        method="fdr_bh",
    )[1]
    for emotion_index, emotion in enumerate(emotions):
        result[f"{emotion}_mean_excess_hubness"] = observed_means[
            emotion_index
        ]
        result[f"{emotion}_positive_p"] = uncorrected_p_values[
            emotion_index
        ]
        result[f"{emotion}_global_max_fwer_p"] = global_fwer_p_values[
            emotion_index
        ]
    return result


def ordered_channels(channels):
    available = set(channels)
    ordered = []
    for region_channels in REGION_PLOT_ORDER.values():
        ordered.extend([
            channel
            for channel in region_channels
            if channel in available and channel not in ordered
        ])
    ordered.extend([
        channel for channel in channels if channel not in ordered
    ])
    return ordered


def plot_common_hubness_heatmap(common_summary, tests, threshold_sd, output_file):
    channels = ordered_channels(
        common_summary["channel"].drop_duplicates().tolist()
    )
    values = (
        common_summary[common_summary["threshold_sd"] == threshold_sd]
        .pivot(
            index="channel",
            columns="band",
            values="minimum_emotion_mean_hubness",
        )
        .reindex(index=channels, columns=BAND_ORDER)
    )
    corrected = (
        tests[tests["threshold_sd"] == threshold_sd]
        .pivot(
            index="channel",
            columns="band",
            values="conjunction_global_max_fwer_p",
        )
        .reindex(index=channels, columns=BAND_ORDER)
    )

    figure, axis = plt.subplots(
        figsize=(7.5, 15),
        constrained_layout=True,
    )
    image = axis.imshow(values, cmap="viridis", aspect="auto", vmin=0)
    axis.set_xticks(np.arange(len(BAND_ORDER)), BAND_ORDER)
    axis.set_yticks(
        np.arange(len(channels)),
        channels,
        fontsize=7,
    )
    axis.set_title(
        f"Common normalized-degree hubness: mean + {threshold_sd} SD\n"
        "minimum emotion mean; * global max-stat conjunction FWER p < .05"
    )
    for row in range(len(channels)):
        for column in range(len(BAND_ORDER)):
            if corrected.iloc[row, column] < 0.05:
                axis.text(
                    column,
                    row,
                    "*",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                )
    figure.colorbar(
        image,
        ax=axis,
        label="minimum normalized degree across emotions",
    )
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def plot_top_common_hubs(common_summary, tests, threshold_sd, output_file):
    figure, axes = plt.subplots(
        1,
        len(BAND_ORDER),
        figsize=(17, 5),
        sharex=True,
        constrained_layout=True,
    )

    for axis, band in zip(axes, BAND_ORDER):
        rows = common_summary[
            (common_summary["threshold_sd"] == threshold_sd)
            & (common_summary["band"] == band)
        ].nlargest(10, "minimum_emotion_mean_hubness")
        rows = rows.sort_values("minimum_emotion_mean_hubness")
        p_values = tests[
            (tests["threshold_sd"] == threshold_sd)
            & (tests["band"] == band)
        ].set_index("channel")["conjunction_global_max_fwer_p"]
        bars = axis.barh(
            rows["channel"],
            rows["minimum_emotion_mean_hubness"],
            color=[REGION_COLORS[region] for region in rows["region"]],
        )
        for bar, channel in zip(bars, rows["channel"]):
            if p_values.loc[channel] < 0.05:
                axis.text(
                    bar.get_width(),
                    bar.get_y() + bar.get_height() / 2,
                    " *",
                    va="center",
                    fontweight="bold",
                )
        axis.set_title(band)
        axis.set_xlabel("minimum emotion hubness")

    figure.suptitle(
        f"Top hubs shared across all emotions: mean + {threshold_sd} SD\n"
        "* global max-stat conjunction FWER p < .05"
    )
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze normalized-degree hubs common to all emotions."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = args.output_path or args.input_path / "hubness_analysis"
    output_path.mkdir(parents=True, exist_ok=True)

    stimulus_hubness = load_stimulus_hubness(args.input_path)
    emotion_summary, common_summary = summarize_common_hubness(
        stimulus_hubness
    )
    tests = exact_common_hub_tests(stimulus_hubness)
    common_summary = common_summary.merge(
        tests[
            [
                "threshold_sd",
                "band",
                "channel",
                "conjunction_p",
                "conjunction_fdr_q",
                "conjunction_global_max_fwer_p",
                "limiting_emotion",
            ]
        ],
        on=["threshold_sd", "band", "channel"],
        validate="one_to_one",
    )

    stimulus_hubness.to_csv(
        output_path / "stimulus_hubness.csv",
        index=False,
    )
    emotion_summary.to_csv(
        output_path / "emotion_hubness.csv",
        index=False,
    )
    common_summary.to_csv(
        output_path / "common_hubness.csv",
        index=False,
    )
    tests.to_csv(
        output_path / "common_hubness_conjunction_tests.csv",
        index=False,
    )

    for threshold_sd in THRESHOLD_STANDARD_DEVIATIONS:
        plot_common_hubness_heatmap(
            common_summary,
            tests,
            threshold_sd,
            output_path / f"common_hubness_{threshold_sd}sd.png",
        )
        plot_top_common_hubs(
            common_summary,
            tests,
            threshold_sd,
            output_path / f"top_common_hubs_{threshold_sd}sd.png",
        )

    significant = tests[
        tests["conjunction_global_max_fwer_p"] < 0.05
    ].sort_values(
        ["threshold_sd", "band", "conjunction_global_max_fwer_p"]
    )
    print("Globally FWER-significant common hubs:")
    if significant.empty:
        print("None.")
    else:
        print(
            significant[
                [
                    "threshold_sd",
                    "band",
                    "channel",
                    "minimum_emotion_excess_hubness",
                    "conjunction_p",
                    "conjunction_global_max_fwer_p",
                    "limiting_emotion",
                ]
            ].round(4).to_string(index=False)
        )

    print("\nTop descriptive common hubs:")
    print(
        common_summary.nlargest(
            20,
            "minimum_emotion_mean_hubness",
        )[
            [
                "threshold_sd",
                "band",
                "channel",
                "region",
                "minimum_emotion_mean_hubness",
                "conjunction_fdr_q",
            ]
        ].round(4).to_string(index=False)
    )
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
