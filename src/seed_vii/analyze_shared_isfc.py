import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import (
    dendrogram,
    fcluster,
    leaves_list,
    linkage,
)
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from plot_inter_subject_log_relative_psd_isc_templates import REGIONS


DEFAULT_INPUT_PATH = (
    ROOT
    / "derivatives"
    / "connectivity"
    / "SEED_VII"
    / "selected_reliable_stimuli_log_relative_psd_isfc"
    / "full"
)
CORRELATION_LIMIT = 0.999999
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]


def fisher_z(values):
    return np.arctanh(
        np.clip(values, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    )


def region_feature_table(templates, emotions, bands, channels):
    channel_index = {channel: index for index, channel in enumerate(channels)}
    region_indices = {
        region: np.asarray([
            channel_index[channel]
            for channel in region_channels
            if channel in channel_index
        ])
        for region, region_channels in REGIONS.items()
    }
    rows = []

    for emotion_index, emotion in enumerate(emotions):
        for band_index, band in enumerate(bands):
            matrix = fisher_z(templates[emotion_index, band_index])
            for region_1, region_2 in combinations_with_replacement(REGIONS, 2):
                indices_1 = region_indices[region_1]
                indices_2 = region_indices[region_2]
                if region_1 == region_2:
                    row_indices, column_indices = np.triu_indices(
                        len(indices_1),
                        k=1,
                    )
                    values = matrix[
                        indices_1[row_indices],
                        indices_1[column_indices],
                    ]
                else:
                    values = matrix[np.ix_(indices_1, indices_2)].ravel()

                mean_z = values.mean()
                rows.append({
                    "emotion": emotion,
                    "band": band,
                    "region_1": region_1,
                    "region_2": region_2,
                    "n_channel_pairs": len(values),
                    "mean_z": mean_z,
                    "mean_r": np.tanh(mean_z),
                })

    return pd.DataFrame(rows)


def common_region_connections(region_features):
    rows = []
    group_columns = ["band", "region_1", "region_2"]

    for group_values, group in region_features.groupby(
        group_columns,
        sort=False,
    ):
        values = group["mean_z"].to_numpy()
        positive = np.all(values > 0)
        negative = np.all(values < 0)
        sign_consistent = positive or negative
        common_z = 0.0
        if sign_consistent:
            common_z = np.sign(values[0]) * np.min(np.abs(values))

        rows.append({
            **dict(zip(group_columns, group_values)),
            "n_emotions": len(values),
            "sign_consistent": sign_consistent,
            "common_z": common_z,
            "common_r": np.tanh(common_z),
            "common_abs_z": abs(common_z),
            "mean_z_across_emotions": values.mean(),
            "min_z_across_emotions": values.min(),
            "max_z_across_emotions": values.max(),
        })

    return pd.DataFrame(rows)


def load_stimulus_region_features(input_path):
    metadata = pd.read_csv(input_path / "metadata.csv")
    tables = []

    for row in metadata.itertuples(index=False):
        with np.load(input_path / row.log_relative_psd_isc_file) as data:
            table = region_feature_table(
                data["log_relative_psd_isc"][None, ...],
                np.asarray([row.emotion]),
                data["bands"].astype(str),
                data["channels"].astype(str),
            )
        table.insert(0, "stimulus_id", row.trial)
        table.insert(1, "session_id", row.session_id)
        tables.append(table)

    return pd.concat(tables, ignore_index=True)


def exact_positive_sign_flip_p(values):
    values = np.asarray(values, dtype=float)
    bit_patterns = np.arange(2 ** len(values), dtype=np.uint64)[:, None]
    bits = (
        bit_patterns
        >> np.arange(len(values), dtype=np.uint64)
    ) & 1
    signs = 2 * bits.astype(float) - 1
    permutation_means = (signs @ values) / len(values)
    return np.mean(permutation_means >= values.mean() - 1e-15)


def common_conjunction_tests(stimulus_region_features):
    emotions = sorted(stimulus_region_features["emotion"].unique())
    rows = []
    group_columns = ["band", "region_1", "region_2"]

    for group_values, group in stimulus_region_features.groupby(
        group_columns,
        sort=False,
    ):
        row = dict(zip(group_columns, group_values))
        emotion_p_values = {}
        emotion_means = {}
        for emotion in emotions:
            values = group.loc[
                group["emotion"] == emotion,
                "mean_z",
            ].to_numpy()
            emotion_means[emotion] = values.mean()
            emotion_p_values[emotion] = exact_positive_sign_flip_p(values)
            row[f"{emotion}_n_stimuli"] = len(values)
            row[f"{emotion}_mean_z"] = values.mean()
            row[f"{emotion}_positive_p"] = emotion_p_values[emotion]

        limiting_emotion = max(
            emotion_p_values,
            key=emotion_p_values.get,
        )
        row.update({
            "all_emotion_means_positive": all(
                mean > 0 for mean in emotion_means.values()
            ),
            "common_minimum_mean_z": min(emotion_means.values()),
            "limiting_emotion": limiting_emotion,
            "conjunction_p": emotion_p_values[limiting_emotion],
        })
        rows.append(row)

    results = pd.DataFrame(rows)
    results["holm_fwer_p"] = multipletests(
        results["conjunction_p"],
        method="holm",
    )[1]
    results["fdr_q"] = multipletests(
        results["conjunction_p"],
        method="fdr_bh",
    )[1]
    return results


def standardized_pattern_matrix(region_features, emotions):
    feature_rows = []
    for emotion in emotions:
        emotion_rows = region_features[
            region_features["emotion"] == emotion
        ]
        values = []
        for band in BAND_ORDER:
            band_values = (
                emotion_rows[emotion_rows["band"] == band]
                .sort_values(["region_1", "region_2"])["mean_z"]
                .to_numpy()
            )
            values.extend(
                (band_values - band_values.mean()) / band_values.std()
            )
        feature_rows.append(values)
    return np.asarray(feature_rows)


def emotion_pattern_similarity(region_features, emotions):
    patterns = standardized_pattern_matrix(region_features, emotions)
    similarity = np.corrcoef(patterns)
    similarity_table = pd.DataFrame(
        similarity,
        index=emotions,
        columns=emotions,
    )
    pair_rows = []
    for first, second in combinations_with_replacement(range(len(emotions)), 2):
        if first == second:
            continue
        pair_rows.append({
            "emotion_1": emotions[first],
            "emotion_2": emotions[second],
            "pattern_correlation": similarity[first, second],
            "correlation_distance": 1 - similarity[first, second],
        })
    return similarity_table, pd.DataFrame(pair_rows)


def plot_common_regions(
    common_connections,
    output_file,
    conjunction_tests=None,
):
    regions = list(REGIONS)
    figure, axes = plt.subplots(
        1,
        len(BAND_ORDER),
        figsize=(17, 3.8),
        constrained_layout=True,
    )
    limit = common_connections["common_abs_z"].max()

    for axis, band in zip(axes, BAND_ORDER):
        matrix = np.zeros((len(regions), len(regions)))
        rows = common_connections[common_connections["band"] == band]
        corrected_p = {}
        if conjunction_tests is not None:
            test_rows = conjunction_tests[
                conjunction_tests["band"] == band
            ]
            corrected_p = {
                (row.region_1, row.region_2): row.holm_fwer_p
                for row in test_rows.itertuples(index=False)
            }
        for row in rows.itertuples(index=False):
            first = regions.index(row.region_1)
            second = regions.index(row.region_2)
            matrix[first, second] = row.common_abs_z
            matrix[second, first] = row.common_abs_z

        image = axis.imshow(
            matrix,
            cmap="magma",
            vmin=0,
            vmax=limit,
        )
        axis.set_xticks(
            np.arange(len(regions)),
            regions,
            rotation=45,
            ha="right",
            fontsize=8,
        )
        axis.set_yticks(np.arange(len(regions)), regions, fontsize=8)
        axis.set_title(band)
        for row in range(len(regions)):
            for column in range(len(regions)):
                first, second = sorted(
                    [regions[row], regions[column]],
                    key=regions.index,
                )
                star = ""
                if corrected_p.get((first, second), 1) < 0.05:
                    star = "\n*"
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:.3f}{star}",
                    ha="center",
                    va="center",
                    color=(
                        "black"
                        if matrix[row, column] > limit / 2
                        else "white"
                    ),
                    fontsize=7,
                )

    title = (
        "Conservative shared ISFC across all six emotions\n"
        "minimum same-sign |Fisher-z| across emotion templates"
    )
    if conjunction_tests is not None:
        title += (
            "; * exact conjunction test, Holm FWER p < .05"
        )
    figure.suptitle(title)
    figure.colorbar(
        image,
        ax=axes.tolist(),
        label="shared |Fisher-z ISFC|",
        fraction=0.025,
    )
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def plot_similarity(similarity, output_file):
    emotions = similarity.index.to_numpy()
    distance = np.clip(1 - similarity.to_numpy(), 0, 2)
    np.fill_diagonal(distance, 0)
    tree = linkage(
        squareform(distance, checks=False),
        method="average",
    )
    order = leaves_list(tree)
    ordered = similarity.iloc[order, order]

    figure, axis = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    image = axis.imshow(ordered, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(
        np.arange(len(emotions)),
        ordered.columns,
        rotation=45,
        ha="right",
    )
    axis.set_yticks(np.arange(len(emotions)), ordered.index)
    axis.set_title("Similarity of emotion ISFC patterns")
    for row in range(len(emotions)):
        for column in range(len(emotions)):
            value = ordered.iloc[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.5 else "black",
                fontsize=8,
            )
    figure.colorbar(image, ax=axis, label="pattern correlation")
    figure.savefig(output_file, dpi=200)
    plt.close(figure)
    return tree


def plot_dendrogram(tree, emotions, output_file):
    figure, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    dendrogram(
        tree,
        labels=emotions,
        leaf_rotation=25,
        leaf_font_size=10,
        color_threshold=None,
        ax=axis,
    )
    axis.set_ylabel("correlation distance (1 − r)")
    axis.set_title(
        "Hierarchical grouping of emotion ISFC patterns\n"
        "average linkage; region-by-band features"
    )
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def plot_top_common_connections(common_connections, output_file):
    summary = (
        common_connections
        .groupby(["region_1", "region_2"], sort=False)
        .agg(
            mean_common_abs_z=("common_abs_z", "mean"),
            minimum_common_abs_z=("common_abs_z", "min"),
            consistent_bands=("sign_consistent", "sum"),
        )
        .reset_index()
        .sort_values("mean_common_abs_z", ascending=False)
    )
    summary["connection"] = (
        summary["region_1"] + "–" + summary["region_2"]
    )

    figure, axis = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    top = summary.head(12).sort_values("mean_common_abs_z")
    axis.barh(
        top["connection"],
        top["mean_common_abs_z"],
        color="#3b528b",
    )
    axis.set_xlabel("mean conservative shared |Fisher-z ISFC|")
    axis.set_title("Strongest region connections shared across emotions")
    figure.savefig(output_file, dpi=200)
    plt.close(figure)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Find shared regional ISFC and group emotions by pattern similarity."
        )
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
    output_path = (
        args.output_path
        or args.input_path / "shared_pattern_analysis"
    )
    output_path.mkdir(parents=True, exist_ok=True)

    with np.load(
        args.input_path / "templates" / "emotion_templates.npz"
    ) as data:
        templates = data["log_relative_psd_isc"]
        emotions = data["emotions"].astype(str)
        bands = data["bands"].astype(str)
        channels = data["channels"].astype(str)

    region_features = region_feature_table(
        templates,
        emotions,
        bands,
        channels,
    )
    common_connections = common_region_connections(region_features)
    stimulus_region_features = load_stimulus_region_features(args.input_path)
    conjunction_tests = common_conjunction_tests(
        stimulus_region_features
    )
    similarity, similarity_pairs = emotion_pattern_similarity(
        region_features,
        emotions,
    )

    region_features.to_csv(
        output_path / "emotion_region_features.csv",
        index=False,
    )
    common_connections.to_csv(
        output_path / "common_region_connections.csv",
        index=False,
    )
    stimulus_region_features.to_csv(
        output_path / "stimulus_region_features.csv",
        index=False,
    )
    conjunction_tests.to_csv(
        output_path / "common_region_conjunction_tests.csv",
        index=False,
    )
    similarity.to_csv(
        output_path / "emotion_pattern_similarity.csv",
    )
    similarity_pairs.sort_values(
        "pattern_correlation",
        ascending=False,
    ).to_csv(
        output_path / "emotion_similarity_pairs.csv",
        index=False,
    )

    plot_common_regions(
        common_connections,
        output_path / "common_regions_by_band.png",
        conjunction_tests=conjunction_tests,
    )
    tree = plot_similarity(
        similarity,
        output_path / "emotion_similarity_heatmap.png",
    )
    plot_dendrogram(
        tree,
        emotions,
        output_path / "emotion_similarity_dendrogram.png",
    )
    cluster_assignments = pd.DataFrame({"emotion": emotions})
    for n_clusters in (2, 3, 4):
        cluster_assignments[f"cluster_k{n_clusters}"] = fcluster(
            tree,
            n_clusters,
            criterion="maxclust",
        )
    cluster_assignments.to_csv(
        output_path / "emotion_cluster_assignments.csv",
        index=False,
    )
    common_summary = plot_top_common_connections(
        common_connections,
        output_path / "top_common_region_connections.png",
    )
    common_summary.to_csv(
        output_path / "common_region_summary.csv",
        index=False,
    )

    print("Closest emotion pairs:")
    print(
        similarity_pairs.nlargest(6, "pattern_correlation")[
            ["emotion_1", "emotion_2", "pattern_correlation"]
        ].round(3).to_string(index=False)
    )
    print("\nStrongest common region connections:")
    print(
        common_summary.head(8)[
            [
                "connection",
                "mean_common_abs_z",
                "minimum_common_abs_z",
                "consistent_bands",
            ]
        ].round(3).to_string(index=False)
    )
    print("\nDescriptive three-cluster grouping:")
    print(
        cluster_assignments.sort_values("cluster_k3").to_string(index=False)
    )
    significant = conjunction_tests[
        conjunction_tests["holm_fwer_p"] < 0.05
    ].sort_values(["band", "holm_fwer_p"])
    print("\nSignificantly common region-band connections:")
    if significant.empty:
        print("None after Holm FWER correction.")
    else:
        print(
            significant[
                [
                    "band",
                    "region_1",
                    "region_2",
                    "common_minimum_mean_z",
                    "conjunction_p",
                    "holm_fwer_p",
                    "limiting_emotion",
                ]
            ].round(4).to_string(index=False)
        )
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
