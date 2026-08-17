import argparse
from itertools import combinations
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from extract_inter_subject_log_relative_psd_isc import (
    align_subject_features,
    calculate_pair_isc,
    windowed_log_relative_psd,
)
from psd_config import BANDS, NPERSEG
from seed_vii.analyze_top3_emotion_differences import (
    MAX_BAD_WINDOW_FRACTION,
    centered_window_slice,
    standardize_valid_features,
)


DATASETS = {
    "SEED-IV": "/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed/SEED_IV_v2",
    "SEED-V": "/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed/SEED_V_v2",
    "SEED-VII": "/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed/SEED_VII_v2",
}
SEGMENTS = {"full": None, "centered_40s": 10}
TOPOLOGIES = ("signed", "absolute")
EFFECTS = ("clip_identity", "emotion_category")
RANDOM_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Independent split-half RSA of complete ISFC edge patterns "
            "across SEED-IV, SEED-V, and SEED-VII."
        )
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(
            "/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/"
            "CROSS_DATASET_FULL_EDGE_RSA"
        ),
    )
    parser.add_argument("--splits", type=int, default=50)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def dataset_tables(name, preprocessed_path):
    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    stimuli = (
        metadata[["stimulus_id", "session_id", "trial_order", "emotion"]]
        .drop_duplicates()
        .query("emotion != 'neutral'")
        .sort_values("stimulus_id")
        .reset_index(drop=True)
    )
    subjects = np.sort(metadata["subject_id"].unique())
    assert (len(subjects), len(stimuli)) == {
        "SEED-IV": (15, 54),
        "SEED-V": (16, 36),
        "SEED-VII": (20, 72),
    }[name]
    return metadata, stimuli, subjects


def balanced_splits(n_subjects, n_splits, rng):
    memberships = np.zeros((n_splits, n_subjects), dtype=bool)
    n_first = n_subjects // 2
    for split in range(n_splits):
        memberships[split, rng.permutation(n_subjects)[:n_first]] = True
    return memberships


def load_features(preprocessed_path, group, n_windows):
    subjects = []
    features = []
    masks = []
    for row in group.sort_values("subject_id").itertuples(index=False):
        mask = np.load(preprocessed_path / row.artifact_mask_file).astype(bool)
        window_slice = centered_window_slice(len(mask), n_windows)
        mask = mask[window_slice]
        if mask.mean() > MAX_BAD_WINDOW_FRACTION:
            continue

        epoch = np.load(preprocessed_path / row.epoch_file)
        if n_windows is not None:
            epoch = epoch[
                :,
                window_slice.start * NPERSEG:window_slice.stop * NPERSEG,
            ]
        feature = windowed_log_relative_psd(epoch, noverlap=0)
        assert feature.shape[-1] == len(mask)
        subjects.append(row.subject_id)
        features.append(feature)
        masks.append(mask)

    features = align_subject_features(features)
    masks = np.asarray([mask[:features.shape[-1]] for mask in masks])
    features, masks = standardize_valid_features(features, masks)
    return np.asarray(subjects), features, masks


def pair_edge_patterns(subjects, features, masks, subject_lookup):
    rows, columns = np.triu_indices(features.shape[-2], k=1)
    pairs = np.asarray(list(combinations(range(len(subjects)), 2)))
    pair_subjects = np.asarray([
        [subject_lookup[subjects[first]], subject_lookup[subjects[second]]]
        for first, second in pairs
    ])
    edges = np.empty(
        (len(pairs), len(BANDS), len(rows)),
        dtype=np.float32,
    )
    for pair_index, (first, second) in enumerate(pairs):
        valid = ~(masks[first] | masks[second])
        matrix = calculate_pair_isc(
            features[first][..., valid],
            features[second][..., valid],
        )
        edges[pair_index] = np.arctanh(
            np.clip(matrix[..., rows, columns], -0.999999, 0.999999)
        )
    return pair_subjects, edges


def split_templates(
    preprocessed_path,
    metadata,
    stimuli,
    subjects,
    memberships,
    n_windows,
):
    n_edges = 62 * 61 // 2
    templates = np.empty(
        (
            len(memberships),
            2,
            len(stimuli),
            len(BANDS),
            n_edges,
        ),
        dtype=np.float32,
    )
    subject_lookup = {subject: index for index, subject in enumerate(subjects)}
    for stimulus_index, stimulus in enumerate(stimuli.itertuples(index=False)):
        group = metadata[metadata["stimulus_id"] == stimulus.stimulus_id]
        feature_subjects, features, masks = load_features(
            preprocessed_path,
            group,
            n_windows,
        )
        pair_subjects, pair_edges = pair_edge_patterns(
            feature_subjects,
            features,
            masks,
            subject_lookup,
        )
        for split_index, membership in enumerate(memberships):
            first = membership[pair_subjects].all(axis=1)
            second = (~membership[pair_subjects]).all(axis=1)
            assert first.sum() >= 3 and second.sum() >= 3
            templates[split_index, 0, stimulus_index] = pair_edges[first].mean(axis=0)
            templates[split_index, 1, stimulus_index] = pair_edges[second].mean(axis=0)
        print(
            f"{stimulus.stimulus_id:02d} {stimulus.emotion}: "
            f"{len(feature_subjects)} subjects, {features.shape[-1]} windows",
            flush=True,
        )
    return templates


def pattern_similarities(templates):
    output = np.empty(
        (len(TOPOLOGIES), len(BANDS), templates.shape[2], templates.shape[2]),
        dtype=np.float64,
    )
    for topology_index, topology in enumerate(TOPOLOGIES):
        patterns = templates.copy()
        if topology == "absolute":
            np.abs(patterns, out=patterns)
        patterns -= patterns.mean(axis=-1, keepdims=True)
        norms = np.linalg.norm(patterns, axis=-1, keepdims=True)
        patterns /= np.maximum(norms, np.finfo(np.float32).eps)
        similarities = np.zeros(output.shape[1:], dtype=np.float64)
        for split in range(patterns.shape[0]):
            for band in range(len(BANDS)):
                matrix = patterns[split, 0, :, band] @ patterns[split, 1, :, band].T
                similarities[band] += (matrix + matrix.T) / 2
        output[topology_index] = similarities / patterns.shape[0]
    return output


def condition_statistics(similarities, sessions, emotions):
    video_statistics = video_level_statistics(
        similarities, sessions, emotions
    )
    return {
        name: values.mean(axis=-1)
        for name, values in video_statistics.items()
    }


def video_level_statistics(similarities, sessions, emotions):
    same_session = sessions[:, None] == sessions[None, :]
    same_emotion = emotions[:, None] == emotions[None, :]
    diagonal = np.eye(len(sessions), dtype=bool)
    category_match = same_session & same_emotion & ~diagonal
    category_control = same_session & ~same_emotion & ~diagonal
    same_clip = np.diagonal(similarities, axis1=-2, axis2=-1)
    same_category = (
        (similarities * category_match).sum(axis=-1)
        / category_match.sum(axis=-1)
    )
    different_category = (
        (similarities * category_control).sum(axis=-1)
        / category_control.sum(axis=-1)
    )
    return {
        "clip_identity": same_clip - same_category,
        "emotion_category": same_category - different_category,
        "same_clip_similarity": same_clip,
        "same_emotion_different_clip_similarity": same_category,
        "different_emotion_similarity": different_category,
    }


def permute_within_groups(groups, rng):
    permuted = np.arange(len(groups))
    for group in pd.Series(groups).drop_duplicates():
        indices = np.flatnonzero(groups == group)
        permuted[indices] = rng.permutation(indices)
    return permuted


def permutation_inference(
    similarities,
    sessions,
    emotions,
    topologies,
    n_permutations,
    rng,
):
    observed = condition_statistics(similarities, sessions, emotions)
    raw_exceedances = {
        effect: np.zeros((len(topologies), len(BANDS)), dtype=np.int64)
        for effect in EFFECTS
    }
    max_exceedances = {
        effect: np.zeros((len(topologies), len(BANDS)), dtype=np.int64)
        for effect in EFFECTS
    }
    identity_groups = np.asarray([
        f"{session}:{emotion}"
        for session, emotion in zip(sessions, emotions)
    ])

    for _ in range(n_permutations):
        identity_order = permute_within_groups(identity_groups, rng)
        identity_null = condition_statistics(
            similarities[..., identity_order],
            sessions,
            emotions,
        )["clip_identity"]

        emotion_order = permute_within_groups(sessions, rng)
        permuted_emotions = emotions[emotion_order]
        same_session = sessions[:, None] == sessions[None, :]
        same_emotion = emotions[:, None] == permuted_emotions[None, :]
        diagonal = np.eye(len(sessions), dtype=bool)
        category_null = (
            similarities[..., same_session & same_emotion & ~diagonal].mean(axis=-1)
            - similarities[
                ..., same_session & ~same_emotion & ~diagonal
            ].mean(axis=-1)
        )
        nulls = {
            "clip_identity": identity_null,
            "emotion_category": category_null,
        }
        family_maximum = max(null.max() for null in nulls.values())
        for effect, null in nulls.items():
            raw_exceedances[effect] += null >= observed[effect]
            max_exceedances[effect] += family_maximum >= observed[effect]

    denominator = n_permutations + 1
    rows = []
    for effect in EFFECTS:
        for topology_index, topology in enumerate(topologies):
            for band_index, band in enumerate(BANDS):
                rows.append({
                    "effect": effect,
                    "topology": topology,
                    "band": band,
                    "estimate": observed[effect][topology_index, band_index],
                    "permutation_p": (
                        raw_exceedances[effect][topology_index, band_index] + 1
                    ) / denominator,
                    "max_stat_fwer_p": (
                        max_exceedances[effect][topology_index, band_index] + 1
                    ) / denominator,
                    "same_clip_similarity": observed["same_clip_similarity"][
                        topology_index, band_index
                    ],
                    "same_emotion_different_clip_similarity": observed[
                        "same_emotion_different_clip_similarity"
                    ][topology_index, band_index],
                    "different_emotion_similarity": observed[
                        "different_emotion_similarity"
                    ][topology_index, band_index],
                })
    return pd.DataFrame(rows)


def analyze_dataset(name, preprocessed_path, output_path, n_splits, n_permutations):
    print(f"\n### {name}", flush=True)
    preprocessed_path = Path(preprocessed_path)
    metadata, stimuli, subjects = dataset_tables(name, preprocessed_path)
    rng = np.random.default_rng(RANDOM_SEED)
    memberships = balanced_splits(len(subjects), n_splits, rng)
    segment_similarities = []
    for segment, n_windows in SEGMENTS.items():
        print(f"\n{segment}", flush=True)
        cache_path = output_path / f"{name}_{segment}_similarities.npz"
        if cache_path.exists():
            cache = np.load(cache_path)
            assert np.array_equal(
                cache["stimulus_id"], stimuli["stimulus_id"].to_numpy()
            )
            similarities = cache["similarities"]
            print(f"reusing {cache_path.name}", flush=True)
        else:
            templates = split_templates(
                preprocessed_path,
                metadata,
                stimuli,
                subjects,
                memberships,
                n_windows,
            )
            similarities = pattern_similarities(templates)
            del templates
        segment_similarities.append(similarities)
        np.savez_compressed(
            cache_path,
            similarities=similarities,
            stimulus_id=stimuli["stimulus_id"].to_numpy(),
            session_id=stimuli["session_id"].to_numpy(),
            emotion=stimuli["emotion"].astype(str).to_numpy(),
            topology=np.asarray(TOPOLOGIES),
            bands=np.asarray(list(BANDS)),
            n_splits=n_splits,
        )

    similarities = np.stack(segment_similarities)
    flat = similarities.reshape(
        len(SEGMENTS) * len(TOPOLOGIES),
        len(BANDS),
        len(stimuli),
        len(stimuli),
    )
    combined_topologies = np.asarray([
        f"{segment}:{topology}"
        for segment in SEGMENTS
        for topology in TOPOLOGIES
    ])
    results = permutation_inference(
        flat,
        stimuli["session_id"].to_numpy(),
        stimuli["emotion"].astype(str).to_numpy(),
        combined_topologies,
        n_permutations,
        rng,
    )
    results[["segment", "topology"]] = results["topology"].str.split(
        ":", n=1, expand=True
    )
    results.insert(0, "dataset", name)
    results["n_subjects"] = len(subjects)
    results["n_stimuli"] = len(stimuli)
    video_statistics = video_level_statistics(
        flat,
        stimuli["session_id"].to_numpy(),
        stimuli["emotion"].astype(str).to_numpy(),
    )
    video_rows = []
    for combined_index, combined_topology in enumerate(combined_topologies):
        segment, topology = combined_topology.split(":")
        for band_index, band in enumerate(BANDS):
            for stimulus_index, stimulus in stimuli.iterrows():
                for effect in EFFECTS:
                    video_rows.append({
                        "dataset": name,
                        "stimulus_id": stimulus.stimulus_id,
                        "session_id": stimulus.session_id,
                        "emotion": stimulus.emotion,
                        "effect": effect,
                        "segment": segment,
                        "topology": topology,
                        "band": band,
                        "estimate": video_statistics[effect][
                            combined_index, band_index, stimulus_index
                        ],
                        "same_clip_similarity": video_statistics[
                            "same_clip_similarity"
                        ][combined_index, band_index, stimulus_index],
                        "same_emotion_different_clip_similarity": video_statistics[
                            "same_emotion_different_clip_similarity"
                        ][combined_index, band_index, stimulus_index],
                        "different_emotion_similarity": video_statistics[
                            "different_emotion_similarity"
                        ][combined_index, band_index, stimulus_index],
                    })
    return results, stimuli, segment_similarities, pd.DataFrame(video_rows)


def common_results(results):
    keys = ["effect", "segment", "topology", "band"]
    common = (
        results.groupby(keys, as_index=False)
        .agg(
            common_intersection_p=("max_stat_fwer_p", "max"),
            minimum_estimate=("estimate", "min"),
            datasets_significant=("max_stat_fwer_p", lambda values: int((values < 0.05).sum())),
        )
    )
    common["significant_all_three"] = (
        (common["datasets_significant"] == 3)
        & (common["minimum_estimate"] > 0)
    )
    return common.sort_values(
        ["significant_all_three", "common_intersection_p"],
        ascending=[False, True],
    )


def first_exposure_inference(
    dataset, stimuli, segment_similarities, n_permutations
):
    selected = np.sort(
        stimuli.groupby(["session_id", "emotion"])["trial_order"]
        .idxmin()
        .to_numpy()
    )
    similarities = np.stack(segment_similarities).reshape(
        len(SEGMENTS) * len(TOPOLOGIES),
        len(BANDS),
        len(stimuli),
        len(stimuli),
    )
    sessions = stimuli["session_id"].to_numpy()
    emotions = stimuli["emotion"].astype(str).to_numpy()
    observed_by_video = video_level_statistics(
        similarities, sessions, emotions
    )["clip_identity"][..., selected]
    observed = observed_by_video.mean(axis=-1)
    raw_exceedances = np.zeros_like(observed, dtype=np.int64)
    max_exceedances = np.zeros_like(observed, dtype=np.int64)
    groups = np.asarray([
        f"{session}:{emotion}"
        for session, emotion in zip(sessions, emotions)
    ])
    same_category = (
        (sessions[:, None] == sessions[None, :])
        & (emotions[:, None] == emotions[None, :])
        & ~np.eye(len(stimuli), dtype=bool)
    )
    rng = np.random.default_rng(RANDOM_SEED)
    for _ in range(n_permutations):
        order = permute_within_groups(groups, rng)
        permuted = similarities[..., order]
        null_by_video = np.diagonal(
            permuted, axis1=-2, axis2=-1
        ) - (
            (permuted * same_category).sum(axis=-1)
            / same_category.sum(axis=-1)
        )
        null = null_by_video[..., selected].mean(axis=-1)
        raw_exceedances += null >= observed
        max_exceedances += null.max() >= observed

    combined_topologies = [
        (segment, topology)
        for segment in SEGMENTS
        for topology in TOPOLOGIES
    ]
    denominator = n_permutations + 1
    rows = []
    for outcome_index, (segment, topology) in enumerate(combined_topologies):
        for band_index, band in enumerate(BANDS):
            values = observed_by_video[outcome_index, band_index]
            rows.append({
                "dataset": dataset,
                "segment": segment,
                "topology": topology,
                "band": band,
                "estimate": observed[outcome_index, band_index],
                "permutation_p": (
                    raw_exceedances[outcome_index, band_index] + 1
                ) / denominator,
                "max_stat_fwer_p": (
                    max_exceedances[outcome_index, band_index] + 1
                ) / denominator,
                "n_first_videos": len(selected),
                "positive_first_videos": int((values > 0).sum()),
                "median_video_effect": np.median(values),
            })
    selected_videos = stimuli.iloc[selected].copy()
    selected_videos.insert(0, "dataset", dataset)
    return pd.DataFrame(rows), selected_videos


def first_exposure_common_results(results):
    keys = ["segment", "topology", "band"]
    common = results.groupby(keys, as_index=False).agg(
        common_intersection_p=("max_stat_fwer_p", "max"),
        minimum_estimate=("estimate", "min"),
        datasets_significant=(
            "max_stat_fwer_p", lambda values: int((values < 0.05).sum())
        ),
    )
    common["significant_all_three"] = (
        (common["datasets_significant"] == 3)
        & (common["minimum_estimate"] > 0)
    )
    return common.sort_values(
        ["significant_all_three", "common_intersection_p"],
        ascending=[False, True],
    )


def plot_first_exposure(results, output_path):
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for axis, (segment, topology) in zip(
        axes.flat,
        [(segment, topology) for segment in SEGMENTS for topology in TOPOLOGIES],
    ):
        subset = results[
            (results["segment"] == segment)
            & (results["topology"] == topology)
        ]
        for dataset, group in subset.groupby("dataset", sort=False):
            group = group.set_index("band").reindex(BANDS)
            axis.plot(list(BANDS), group["estimate"], marker="o", label=dataset)
            for band, row in group.iterrows():
                if row.max_stat_fwer_p < 0.05:
                    axis.text(band, row.estimate, "*", ha="center", va="bottom")
        axis.axhline(0, color="#969696", linewidth=1)
        axis.set_title(f"{segment.replace('_', ' ')} — {topology}")
        axis.set_ylabel("first-video same-clip advantage")
    axes[0, 0].legend()
    figure.suptitle(
        "First within-session presentation of each emotion\n"
        "* max-stat FWER p < .05 within the 20-outcome post-hoc family"
    )
    figure.tight_layout()
    figure.savefig(
        output_path / "first_within_session_emotion_exposure.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_first_exposure_report(results, common, selected, output_path):
    significant = common[common["significant_all_three"]]
    common_rows = "\n".join(
        f"- {row.segment}, {row.topology}, {row.band}: "
        f"intersection p={row.common_intersection_p:.4g}."
        for row in significant.itertuples()
    ) or "- None."
    best_rows = "\n".join(
        f"| {row.dataset} | {row.segment} | {row.topology} | {row.band} | "
        f"{row.estimate:.4f} | {row.positive_first_videos}/{row.n_first_videos} | "
        f"{row.max_stat_fwer_p:.4g} |"
        for row in results.sort_values(
            ["dataset", "max_stat_fwer_p"]
        ).groupby("dataset", sort=False).head(3).itertuples()
    )
    counts = ", ".join(
        f"{dataset}: {count}"
        for dataset, count in selected.groupby("dataset").size().items()
    )
    text = f"""# First within-session emotion-presentation sensitivity

## Rationale and method

This post-hoc analysis asks whether exact-clip ISFC reproducibility is already
present for the earliest occurrence of each emotion within each session. It is
not a test of first lifetime exposure or first study exposure in later sessions.

The video with the smallest trial order in each observed session-by-emotion
cell was selected ({counts}). Its same-clip edge-pattern correlation across
independent participant halves was contrasted with its correlations to all
later videos carrying the same emotion in that session. The 50 participant
splits were averaged; the selected videos were the statistical units.

Ten thousand permutations reassigned the matching video within each
session-by-emotion cell. Maximum-statistic correction controlled FWER across
2 segments x 2 topology definitions x 5 bands = 20 outcomes in each dataset.
This is a separate exploratory sensitivity family and does not convert the
original analysis into a prospective confirmatory test.

## Common result across all datasets

{common_rows}

## Three strongest corrected outcomes in each dataset

| Dataset | Segment | Topology | Band | Mean video effect | Positive videos | FWER p |
|---|---|---|---|---:|---:|---:|
{best_rows}
"""
    (output_path / "FIRST_WITHIN_SESSION_RESULTS.md").write_text(text)


def plot_effects(results, output_path):
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for row, effect in enumerate(EFFECTS):
        for column, segment in enumerate(SEGMENTS):
            axis = axes[row, column]
            subset = results[(results["effect"] == effect) & (results["segment"] == segment)]
            x = np.arange(len(BANDS))
            for dataset_index, (dataset, group) in enumerate(subset.groupby("dataset", sort=False)):
                signed = group[group["topology"] == "signed"].set_index("band").reindex(BANDS)
                axis.plot(x, signed["estimate"], marker="o", label=dataset)
                for band_index, p_value in enumerate(signed["max_stat_fwer_p"]):
                    if p_value < 0.05:
                        axis.text(band_index, signed["estimate"].iloc[band_index], "*", ha="center", va="bottom")
            axis.axhline(0, color="#969696", linewidth=1)
            axis.set_xticks(x)
            axis.set_xticklabels(BANDS)
            axis.set_title(f"{effect.replace('_', ' ')} — {segment.replace('_', ' ')}")
            axis.set_ylabel("pattern-similarity difference")
    axes[0, 0].legend()
    figure.suptitle("Independent split-half signed full-ISFC-edge topology\n* within-dataset max-stat FWER p < .05 across 40 outcomes")
    figure.tight_layout()
    figure.savefig(output_path / "cross_dataset_edge_pattern_effects.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_similarity_matrices(dataset_outputs, common, output_path):
    significant = common[common["significant_all_three"]]
    selected = significant.iloc[0] if len(significant) else common.iloc[0]
    segment_index = list(SEGMENTS).index(selected.segment)
    topology_index = TOPOLOGIES.index(selected.topology)
    band_index = list(BANDS).index(selected.band)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    images = []
    matrices = [
        values[2][segment_index][topology_index, band_index]
        for values in dataset_outputs.values()
    ]
    limit = max(np.abs(matrix).max() for matrix in matrices)
    for axis, (dataset, (_, stimuli, _, _)), matrix in zip(
        axes,
        dataset_outputs.items(),
        matrices,
    ):
        order = np.lexsort((stimuli["emotion"].astype(str), stimuli["session_id"]))
        image = axis.imshow(
            matrix[np.ix_(order, order)],
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        images.append(image)
        axis.set_title(dataset)
        axis.set_xlabel("clip template: participant half B")
        axis.set_ylabel("clip template: participant half A")
    figure.colorbar(images[-1], ax=axes, label="edge-pattern correlation", shrink=0.8)
    figure.suptitle(
        f"{selected.segment.replace('_', ' ')} {selected.band} {selected.topology} full-edge topology\n"
        "clips ordered by session and emotion; diagonal is exact-clip replication"
    )
    figure.savefig(output_path / "cross_dataset_edge_similarity_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_video_level_effects(video_results, common, output_path):
    selected = common[common["significant_all_three"]]
    figure, axes = plt.subplots(
        1, len(selected), figsize=(4.4 * len(selected), 4.8), squeeze=False
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    rng = np.random.default_rng(RANDOM_SEED)
    for axis, outcome in zip(axes[0], selected.itertuples()):
        subset = video_results[
            (video_results["effect"] == outcome.effect)
            & (video_results["segment"] == outcome.segment)
            & (video_results["topology"] == outcome.topology)
            & (video_results["band"] == outcome.band)
        ]
        groups = [
            group["estimate"].to_numpy()
            for _, group in subset.groupby("dataset", sort=False)
        ]
        axis.boxplot(groups, widths=0.5, showfliers=False)
        for index, values in enumerate(groups, start=1):
            jitter = rng.uniform(-0.14, 0.14, len(values))
            axis.scatter(
                index + jitter, values, s=14, alpha=0.55,
                color=colors[index - 1], edgecolors="none",
            )
        axis.axhline(0, color="#969696", linewidth=1)
        axis.set_xticks(range(1, len(DATASETS) + 1), DATASETS, rotation=20)
        axis.set_title(f"{outcome.band} — {outcome.topology}")
        axis.set_ylabel("same-video minus other same-emotion video r")
    figure.suptitle(
        "Full-clip ISFC topology: one exact-clip contrast per video\n"
        "Boxes summarize videos; statistical p-values come from video-label permutations"
    )
    figure.tight_layout()
    figure.savefig(
        output_path / "cross_dataset_video_level_clip_effects.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_report(
    results, video_results, common, output_path, n_splits, n_permutations
):
    significant = common[common["significant_all_three"]]
    if len(significant):
        rows = "\n".join(
            f"- {row.effect}, {row.segment}, {row.topology}, {row.band}: "
            f"intersection p={row.common_intersection_p:.4g}."
            for row in significant.itertuples()
        )
        conclusion = (
            "At least one full-edge feature replicated in all three datasets. "
            "The common effect is an intersection-union result: every dataset "
            "independently passed its 40-outcome max-statistic correction."
        )
    else:
        rows = "- None."
        conclusion = (
            "No full-edge feature survived correction independently in all "
            "three datasets. The next predefined feature family is required."
        )
    common_keys = significant[["effect", "segment", "topology", "band"]]
    details = results.merge(common_keys)
    detail_rows = "\n".join(
        f"| {row.topology} | {row.band} | {row.dataset} | "
        f"{row.estimate:.4f} | {row.same_clip_similarity:.4f} | "
        f"{row.same_emotion_different_clip_similarity:.4f} | "
        f"{row.max_stat_fwer_p:.4g} |"
        for row in details.sort_values(
            ["topology", "band", "dataset"]
        ).itertuples()
    ) or "| — | — | — | — | — | — | — |"
    common_outcomes = significant[["topology", "band"]].drop_duplicates()
    sensitivity = results[
        (results["effect"] == "clip_identity")
        & (results["segment"] == "centered_40s")
    ].merge(common_outcomes)
    sensitivity_rows = "\n".join(
        f"| {row.topology} | {row.band} | {row.dataset} | "
        f"{row.estimate:.4f} | {row.max_stat_fwer_p:.4g} |"
        for row in sensitivity.sort_values(
            ["topology", "band", "dataset"]
        ).itertuples()
    ) or "| — | — | — | — | — |"
    category_minima = (
        results[results["effect"] == "emotion_category"]
        .groupby("dataset")["max_stat_fwer_p"]
        .min()
    )
    category_summary = ", ".join(
        f"{dataset} minimum FWER p={p_value:.3g}"
        for dataset, p_value in category_minima.items()
    )
    video_summary = (
        video_results.merge(
            significant[["effect", "segment", "topology", "band"]]
        )
        .groupby(["topology", "band", "dataset"], as_index=False)
        .agg(
            videos=("estimate", "size"),
            positive_videos=("estimate", lambda values: int((values > 0).sum())),
            median_effect=("estimate", "median"),
        )
    )
    video_rows = "\n".join(
        f"| {row.topology} | {row.band} | {row.dataset} | "
        f"{row.positive_videos}/{row.videos} | {row.median_effect:.4f} |"
        for row in video_summary.itertuples()
    ) or "| — | — | — | — | — |"
    text = f"""# Cross-dataset full-ISFC-edge representational analysis

## Method

For every non-neutral clip, participants were repeatedly divided into two
independent balanced halves ({n_splits} fixed random splits). Within each half,
all participant-pair ISFC matrices were Fisher transformed and averaged. The
1,891 unique off-diagonal edges were retained rather than reduced to a scalar.
Each edge vector was mean-centered and L2-normalized, so template similarity
measures spatial edge topology independently of whole-scalp mean magnitude.

Signed and absolute edge topology were tested in the five frequency bands for
both full clips and centered 40-s segments, the longest equal duration available
for every clip across all three datasets. Exact-clip reproducibility was the
same-clip template correlation minus correlations with other clips of the same
emotion in the same session. Emotion-category structure was the correlation
between different clips with the same label minus different-label clips in the
same session. Thus the category test cannot be driven by exact-clip identity.

Inference used {n_permutations:,} stimulus-label permutations. The maximum null
statistic across both effects, two segment definitions, two topology definitions,
and five bands controlled FWER across all 40 attempted full-edge outcomes within
each dataset. A feature was declared common only if the same directional outcome
was corrected-significant independently in SEED-IV, SEED-V, and SEED-VII; the
intersection-union p-value is the largest of the three corrected p-values.
The statistical unit was the video: the {n_splits} participant splits were
averaged to stabilize each video's independently estimated templates and were
not counted as repeated observations.

## Common corrected results

{rows}

| Topology | Band | Dataset | Exact-clip effect | Same clip r | Other same-emotion clip r | FWER p |
|---|---|---|---:|---:|---:|---:|
{detail_rows}

No emotion-category outcome survived the same correction in any dataset
({category_summary}).

### Video-level distribution

| Topology | Band | Dataset | Videos with positive same-video effect | Median effect |
|---|---|---|---:|---:|
{video_rows}

These counts describe heterogeneity among videos; they are not separate
per-video significance tests. The corrected inference above permutes video
identities and tests the dataset-level mean video contrast.

## Equal-duration sensitivity

The common full-clip outcomes did **not** all replicate with centered 40-s
segments:

| Topology | Band | Dataset | Exact-clip effect | FWER p |
|---|---|---|---:|---:|
{sensitivity_rows}

Therefore the common result is a full-video stimulus effect, not a
duration-independent effect. Clip duration, the amount of sampled content, or
content outside the centered 40 s may contribute to it.

## Interpretation

{conclusion}

A common exact-clip effect with an absent or weaker emotion-category effect
supports reproducible stimulus-specific EEG representations and heterogeneity
within nominal emotion categories. It does not by itself show that emotional
complexity caused the heterogeneity, because audiovisual and narrative features
were not controlled.
"""
    (output_path / "RESULTS.md").write_text(text)


def self_check():
    sessions = np.repeat([1, 2], 6)
    emotions = np.tile(np.repeat(["fear", "sad"], 3), 2)
    same_session = sessions[:, None] == sessions[None, :]
    same_emotion = emotions[:, None] == emotions[None, :]
    diagonal = np.eye(len(sessions), dtype=bool)
    matrix = np.zeros((len(sessions), len(sessions)))
    matrix[same_session & ~same_emotion] = 0.1
    matrix[same_session & same_emotion & ~diagonal] = 0.3
    matrix[diagonal] = 0.9
    similarities = np.broadcast_to(
        matrix,
        (len(TOPOLOGIES), len(BANDS), *matrix.shape),
    ).copy()
    observed = condition_statistics(similarities, sessions, emotions)
    assert np.allclose(observed["clip_identity"], 0.6)
    assert np.allclose(observed["emotion_category"], 0.2)
    results = permutation_inference(
        similarities,
        sessions,
        emotions,
        TOPOLOGIES,
        100,
        np.random.default_rng(RANDOM_SEED),
    )
    assert len(results) == len(EFFECTS) * len(TOPOLOGIES) * len(BANDS)
    assert results["max_stat_fwer_p"].between(0, 1).all()
    print("Full-edge RSA self-check passed")


def main():
    args = parse_args()
    if args.check:
        self_check()
        return
    args.output_path.mkdir(parents=True, exist_ok=True)
    outputs = {}
    result_frames = []
    video_frames = []
    first_exposure_frames = []
    first_video_frames = []
    for dataset, path in DATASETS.items():
        output = analyze_dataset(
            dataset,
            path,
            args.output_path,
            args.splits,
            args.permutations,
        )
        outputs[dataset] = output
        result_frames.append(output[0])
        video_frames.append(output[3])
        first_results, first_videos = first_exposure_inference(
            dataset, output[1], output[2], args.permutations
        )
        first_exposure_frames.append(first_results)
        first_video_frames.append(first_videos)
    results = pd.concat(result_frames, ignore_index=True)
    video_results = pd.concat(video_frames, ignore_index=True)
    first_exposure_results = pd.concat(
        first_exposure_frames, ignore_index=True
    )
    first_videos = pd.concat(first_video_frames, ignore_index=True)
    common = common_results(results)
    first_common = first_exposure_common_results(first_exposure_results)
    results.to_csv(args.output_path / "dataset_edge_pattern_results.csv", index=False)
    video_results.to_csv(
        args.output_path / "video_level_edge_pattern_results.csv", index=False
    )
    common.to_csv(args.output_path / "common_edge_pattern_results.csv", index=False)
    first_exposure_results.to_csv(
        args.output_path / "first_within_session_edge_pattern_results.csv",
        index=False,
    )
    first_common.to_csv(
        args.output_path / "first_within_session_common_results.csv",
        index=False,
    )
    first_videos.to_csv(
        args.output_path / "first_within_session_selected_videos.csv",
        index=False,
    )
    plot_effects(results, args.output_path)
    plot_similarity_matrices(outputs, common, args.output_path)
    plot_video_level_effects(video_results, common, args.output_path)
    plot_first_exposure(first_exposure_results, args.output_path)
    write_report(
        results, video_results, common, args.output_path,
        args.splits, args.permutations,
    )
    write_first_exposure_report(
        first_exposure_results, first_common, first_videos, args.output_path
    )
    print("\nCommon corrected results:")
    print(common[common["significant_all_three"]].to_string(index=False))
    print("\nFirst-exposure common corrected results:")
    print(first_common[first_common["significant_all_three"]].to_string(index=False))


if __name__ == "__main__":
    main()
