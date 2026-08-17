import argparse
from pathlib import Path
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_full_isfc_edge_patterns import (
    DATASETS,
    RANDOM_SEED,
    SEGMENTS,
    TOPOLOGIES,
    load_features,
    pair_edge_patterns,
)
from psd_config import BANDS


EMOTION_SETS = {
    "fear_happy_sad": ("fear", "happy", "sad"),
    "neutral_inclusive": ("fear", "happy", "sad", "neutral"),
}
DATASET_PAIRS = (
    ("SEED-IV", "SEED-V"),
    ("SEED-IV", "SEED-VII"),
    ("SEED-V", "SEED-VII"),
)
N_CHANNELS = 62
STIMULUS_TABLES = {
    "SEED-IV": Path("data/SEED_IV/SEED-IV_stimulation.xlsx"),
    "SEED-V": Path("data/SEED-V/SEED-V_stimulation.xlsx"),
    "SEED-VII": Path("data/SEED_VII/SEED-VII_stimulation.xlsx"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cross-dataset RSA of complete ISFC edge patterns."
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(
            "/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/"
            "CROSS_DATASET_EMOTION_EDGE_RSA"
        ),
    )
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def dataset_tables(preprocessed_path):
    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    stimuli = (
        metadata[["stimulus_id", "session_id", "trial_order", "emotion"]]
        .drop_duplicates()
        .query("emotion in @EMOTION_SETS['neutral_inclusive']")
        .sort_values("stimulus_id")
        .reset_index(drop=True)
    )
    subjects = np.sort(metadata["subject_id"].unique())
    return metadata, stimuli, subjects


def group_edge_templates(
    preprocessed_path, metadata, stimuli, subjects, n_windows
):
    subject_lookup = {
        subject: index for index, subject in enumerate(subjects)
    }
    templates = np.empty(
        (len(stimuli), len(BANDS), N_CHANNELS * (N_CHANNELS - 1) // 2),
        dtype=np.float32,
    )
    for stimulus_index, stimulus in enumerate(stimuli.itertuples(index=False)):
        group = metadata[metadata["stimulus_id"] == stimulus.stimulus_id]
        feature_subjects, features, masks = load_features(
            preprocessed_path, group, n_windows
        )
        _, pair_edges = pair_edge_patterns(
            feature_subjects, features, masks, subject_lookup
        )
        templates[stimulus_index] = pair_edges.mean(axis=0)
        print(
            f"{stimulus.stimulus_id:02d} {stimulus.emotion}: "
            f"{len(feature_subjects)} subjects, {features.shape[-1]} windows",
            flush=True,
        )
    return templates


def load_or_build_dataset(name, path, output_path):
    print(f"\n### {name}", flush=True)
    preprocessed_path = Path(path)
    metadata, stimuli, subjects = dataset_tables(preprocessed_path)
    templates = {}
    for segment, n_windows in SEGMENTS.items():
        cache_path = output_path / f"{name}_{segment}_edge_templates.npz"
        print(f"\n{segment}", flush=True)
        if cache_path.exists():
            cache = np.load(cache_path)
            assert np.array_equal(
                cache["stimulus_id"], stimuli["stimulus_id"].to_numpy()
            )
            templates[segment] = cache["templates"]
            print(f"reusing {cache_path.name}", flush=True)
            continue
        templates[segment] = group_edge_templates(
            preprocessed_path,
            metadata,
            stimuli,
            subjects,
            n_windows,
        )
        np.savez_compressed(
            cache_path,
            templates=templates[segment],
            stimulus_id=stimuli["stimulus_id"].to_numpy(),
            session_id=stimuli["session_id"].to_numpy(),
            trial_order=stimuli["trial_order"].to_numpy(),
            emotion=stimuli["emotion"].astype(str).to_numpy(),
            bands=np.asarray(list(BANDS)),
        )
    return stimuli, templates


def normalized_patterns(templates, topology):
    patterns = templates.astype(np.float64, copy=True)
    if topology == "absolute":
        np.abs(patterns, out=patterns)
    patterns -= patterns.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(patterns, axis=-1, keepdims=True)
    return patterns / np.maximum(norms, np.finfo(float).eps)


def outcome_similarities(first, second):
    matrices = []
    labels = []
    for segment in SEGMENTS:
        for topology in TOPOLOGIES:
            patterns_a = normalized_patterns(first[segment], topology)
            patterns_b = normalized_patterns(second[segment], topology)
            for band_index, band in enumerate(BANDS):
                matrices.append(
                    patterns_a[:, band_index] @ patterns_b[:, band_index].T
                )
                labels.append((segment, topology, band))
    return np.asarray(matrices), labels


def emotion_weights(labels_a, labels_b, emotions):
    encoded_a = np.asarray([emotions.index(label) for label in labels_a])
    encoded_b = np.asarray([emotions.index(label) for label in labels_b])
    n_emotions = len(emotions)
    counts_a = np.bincount(encoded_a, minlength=n_emotions)
    counts_b = np.bincount(encoded_b, minlength=n_emotions)
    denominator = counts_a[encoded_a, None] * counts_b[encoded_b]
    same = encoded_a[:, None] == encoded_b[None, :]
    return np.where(
        same,
        1 / n_emotions,
        -1 / (n_emotions * (n_emotions - 1)),
    ) / denominator


def permuted_labels(labels, sessions, batch_size, rng):
    output = np.broadcast_to(labels, (batch_size, len(labels))).copy()
    for session in np.unique(sessions):
        indices = np.flatnonzero(sessions == session)
        orders = np.argsort(
            rng.random((batch_size, len(indices))), axis=1
        )
        output[:, indices] = labels[indices][orders]
    return output


def batched_emotion_weights(labels_a, labels_b, emotions):
    lookup = {emotion: index for index, emotion in enumerate(emotions)}
    encoded_a = np.vectorize(lookup.__getitem__)(labels_a)
    encoded_b = np.vectorize(lookup.__getitem__)(labels_b)
    n_emotions = len(emotions)
    counts_a = np.bincount(encoded_a[0], minlength=n_emotions)
    counts_b = np.bincount(encoded_b[0], minlength=n_emotions)
    denominator = (
        counts_a[encoded_a][:, :, None]
        * counts_b[encoded_b][:, None, :]
    )
    same = encoded_a[:, :, None] == encoded_b[:, None, :]
    return np.where(
        same,
        1 / n_emotions,
        -1 / (n_emotions * (n_emotions - 1)),
    ) / denominator


def pair_inference(
    pair_name,
    stimuli_a,
    stimuli_b,
    matrices,
    outcome_labels,
    n_permutations,
):
    prepared = {}
    for set_name, emotions in EMOTION_SETS.items():
        selected_a = stimuli_a["emotion"].isin(emotions).to_numpy()
        selected_b = stimuli_b["emotion"].isin(emotions).to_numpy()
        labels_a = stimuli_a.loc[selected_a, "emotion"].astype(str).to_numpy()
        labels_b = stimuli_b.loc[selected_b, "emotion"].astype(str).to_numpy()
        sessions_a = stimuli_a.loc[selected_a, "session_id"].to_numpy()
        sessions_b = stimuli_b.loc[selected_b, "session_id"].to_numpy()
        similarities = matrices[:, selected_a][:, :, selected_b]
        weights = emotion_weights(labels_a, labels_b, emotions)
        prepared[set_name] = {
            "emotions": emotions,
            "labels_a": labels_a,
            "labels_b": labels_b,
            "sessions_a": sessions_a,
            "sessions_b": sessions_b,
            "similarities": similarities,
            "observed": np.einsum("oij,ij->o", similarities, weights),
        }

    raw_exceedances = {
        name: np.zeros(len(outcome_labels), dtype=np.int64)
        for name in EMOTION_SETS
    }
    max_exceedances = {
        name: np.zeros(len(outcome_labels), dtype=np.int64)
        for name in EMOTION_SETS
    }
    rng = np.random.default_rng(RANDOM_SEED)
    completed = 0
    while completed < n_permutations:
        batch_size = min(100, n_permutations - completed)
        nulls = {}
        for set_name, values in prepared.items():
            labels_a = permuted_labels(
                values["labels_a"], values["sessions_a"], batch_size, rng
            )
            labels_b = permuted_labels(
                values["labels_b"], values["sessions_b"], batch_size, rng
            )
            weights = batched_emotion_weights(
                labels_a, labels_b, values["emotions"]
            )
            nulls[set_name] = np.einsum(
                "pij,oij->po", weights, values["similarities"], optimize=True
            )
        family_maximum = np.maximum.reduce([
            null.max(axis=1) for null in nulls.values()
        ])
        for set_name, null in nulls.items():
            observed = prepared[set_name]["observed"]
            raw_exceedances[set_name] += (
                null >= observed[None]
            ).sum(axis=0)
            max_exceedances[set_name] += (
                family_maximum[:, None] >= observed[None]
            ).sum(axis=0)
        completed += batch_size

    rows = []
    denominator = n_permutations + 1
    for set_name, values in prepared.items():
        weights = emotion_weights(
            values["labels_a"], values["labels_b"], values["emotions"]
        )
        same_weights = np.maximum(weights, 0)
        different_weights = np.maximum(-weights, 0)
        same = np.einsum(
            "oij,ij->o", values["similarities"], same_weights
        )
        different = np.einsum(
            "oij,ij->o", values["similarities"], different_weights
        )
        for outcome_index, (segment, topology, band) in enumerate(outcome_labels):
            rows.append({
                "dataset_pair": pair_name,
                "emotion_set": set_name,
                "segment": segment,
                "topology": topology,
                "band": band,
                "estimate": values["observed"][outcome_index],
                "same_emotion_similarity": same[outcome_index],
                "different_emotion_similarity": different[outcome_index],
                "permutation_p": (
                    raw_exceedances[set_name][outcome_index] + 1
                ) / denominator,
                "max_stat_fwer_p": (
                    max_exceedances[set_name][outcome_index] + 1
                ) / denominator,
                "n_clips_a": values["similarities"].shape[1],
                "n_clips_b": values["similarities"].shape[2],
            })
    return pd.DataFrame(rows)


def common_results(results):
    keys = ["emotion_set", "segment", "topology", "band"]
    common = results.groupby(keys, as_index=False).agg(
        common_intersection_p=("max_stat_fwer_p", "max"),
        minimum_estimate=("estimate", "min"),
        pairs_significant=(
            "max_stat_fwer_p", lambda values: int((values < 0.05).sum())
        ),
    )
    common["significant_all_three"] = (
        (common["pairs_significant"] == 3)
        & (common["minimum_estimate"] > 0)
    )
    return common.sort_values(
        ["significant_all_three", "common_intersection_p"],
        ascending=[False, True],
    )


def source_keys(title):
    keys = set()
    for part in str(title).split("/"):
        normalized = unicodedata.normalize("NFKC", part).lower()
        normalized = re.sub(
            r"\b(?:ep(?:isode)?|s)\s*\d+\b", "", normalized
        )
        normalized = re.sub(r"第\s*\d+\s*集", "", normalized)
        normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", normalized)
        if normalized:
            keys.add(normalized)
    return keys


def stimulus_titles(dataset, stimuli):
    names = []
    path = STIMULUS_TABLES[dataset]
    for sheet in pd.ExcelFile(path).sheet_names:
        table = pd.read_excel(path, sheet_name=sheet, header=None)
        names.extend(
            str(value).strip()
            for value in table.iloc[1:, 0].dropna()
            if "(Label)" not in str(value)
        )
    assert stimuli["stimulus_id"].max() <= len(names)
    output = stimuli.copy()
    output["source_title"] = [
        names[stimulus_id - 1] for stimulus_id in output["stimulus_id"]
    ]
    output["source_keys"] = output["source_title"].map(source_keys)
    return output


def source_overlap_audit(dataset_outputs):
    source_tables = {
        dataset: stimulus_titles(dataset, output[0])
        for dataset, output in dataset_outputs.items()
    }
    rows = []
    for first, second in DATASET_PAIRS:
        pair_name = f"{first}_x_{second}"
        for dataset, other in ((first, second), (second, first)):
            table = source_tables[dataset]
            other_keys = set().union(*source_tables[other]["source_keys"])
            for row in table.itertuples(index=False):
                rows.append({
                    "dataset_pair": pair_name,
                    "dataset": dataset,
                    "other_dataset": other,
                    "stimulus_id": row.stimulus_id,
                    "session_id": row.session_id,
                    "trial_order": row.trial_order,
                    "emotion": row.emotion,
                    "source_title": row.source_title,
                    "source_overlaps_other_dataset": bool(
                        row.source_keys & other_keys
                    ),
                })
    return pd.DataFrame(rows)


def plot_effects(results, output_path):
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    primary = results[results["emotion_set"] == "fear_happy_sad"]
    for axis, (segment, topology) in zip(
        axes.flat,
        [(segment, topology) for segment in SEGMENTS for topology in TOPOLOGIES],
    ):
        subset = primary[
            (primary["segment"] == segment)
            & (primary["topology"] == topology)
        ]
        for pair, group in subset.groupby("dataset_pair", sort=False):
            group = group.set_index("band").reindex(BANDS)
            axis.plot(
                list(BANDS), group["estimate"], marker="o",
                label=pair.replace("_x_", " ↔ "),
            )
            for band, row in group.iterrows():
                if row.max_stat_fwer_p < 0.05:
                    axis.text(band, row.estimate, "*", ha="center", va="bottom")
        axis.axhline(0, color="#969696", linewidth=1)
        axis.set_title(f"{segment.replace('_', ' ')} — {topology}")
        axis.set_ylabel("same- minus different-emotion similarity")
    axes[0, 0].legend()
    figure.suptitle(
        "Cross-dataset full-edge ISFC emotion similarity: fear, happiness, sadness\n"
        "* pairwise max-stat FWER p < .05 across all 40 outcomes; "
        "movie sources overlap across datasets"
    )
    figure.tight_layout()
    figure.savefig(
        output_path / "cross_dataset_emotion_edge_effects.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_best_matrices(dataset_outputs, pair_matrices, common, output_path):
    significant = common[common["significant_all_three"]]
    selected = significant.iloc[0] if len(significant) else common.iloc[0]
    emotions = EMOTION_SETS[selected.emotion_set]
    outcome_labels = next(iter(pair_matrices.values()))[1]
    outcome_index = outcome_labels.index(
        (selected.segment, selected.topology, selected.band)
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    shown = []
    for axis, (first, second) in zip(axes, DATASET_PAIRS):
        stimuli_a = dataset_outputs[first][0]
        stimuli_b = dataset_outputs[second][0]
        selected_a = stimuli_a["emotion"].isin(emotions).to_numpy()
        selected_b = stimuli_b["emotion"].isin(emotions).to_numpy()
        matrix = pair_matrices[(first, second)][0][outcome_index]
        matrix = matrix[selected_a][:, selected_b]
        order_a = np.argsort(
            pd.Categorical(stimuli_a.loc[selected_a, "emotion"], emotions).codes,
            kind="stable",
        )
        order_b = np.argsort(
            pd.Categorical(stimuli_b.loc[selected_b, "emotion"], emotions).codes,
            kind="stable",
        )
        image = axis.imshow(
            matrix[np.ix_(order_a, order_b)],
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            interpolation="nearest",
            aspect="auto",
        )
        shown.append(image)
        axis.set_title(f"{first} ↔ {second}")
        axis.set_xlabel(second + " clips")
        axis.set_ylabel(first + " clips")
    figure.colorbar(shown[-1], ax=axes, label="edge-pattern correlation", shrink=0.8)
    figure.suptitle(
        f"{selected.emotion_set.replace('_', '/')} — "
        f"{selected.segment.replace('_', ' ')} {selected.band} {selected.topology}\n"
        "clips ordered by emotion; no outcome was significant in all three pairs"
    )
    figure.savefig(
        output_path / "cross_dataset_emotion_similarity_matrices.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_report(results, common, overlap, output_path, n_permutations):
    significant = common[common["significant_all_three"]]
    common_rows = "\n".join(
        f"- {row.emotion_set}, {row.segment}, {row.topology}, {row.band}: "
        f"intersection p={row.common_intersection_p:.4g}."
        for row in significant.itertuples()
    ) or "- None."
    best = results.sort_values(
        ["dataset_pair", "max_stat_fwer_p"]
    ).groupby("dataset_pair", sort=False).head(5)
    best_rows = "\n".join(
        f"| {row.dataset_pair} | {row.emotion_set} | {row.segment} | "
        f"{row.topology} | {row.band} | {row.estimate:.4f} | "
        f"{row.max_stat_fwer_p:.4g} |"
        for row in best.itertuples()
    )
    overlap_summary = (
        overlap[
            overlap["emotion"].isin(EMOTION_SETS["fear_happy_sad"])
        ]
        .groupby(["dataset_pair", "dataset", "emotion"], as_index=False)
        .agg(
            total_clips=("stimulus_id", "size"),
            overlapping_sources=("source_overlaps_other_dataset", "sum"),
        )
    )
    overlap_summary["source_disjoint_clips"] = (
        overlap_summary["total_clips"]
        - overlap_summary["overlapping_sources"]
    )
    overlap_rows = "\n".join(
        f"| {row.dataset_pair} | {row.dataset} | {row.emotion} | "
        f"{row.source_disjoint_clips}/{row.total_clips} |"
        for row in overlap_summary.itertuples()
    )
    text = f"""# Cross-dataset emotion-pattern analysis

## Method

For every clip labelled fear, happiness, sadness, or neutral, all available
participant-pair ISFC matrices were Fisher transformed and averaged to form a
group template. Participants are independent across datasets, but the stimulus
audit below shows that movie sources are extensively reused, so the raw
cross-dataset comparisons are not stimulus-independent. The 1,891 off-diagonal
edges were retained, mean-centered, and L2-normalized.

The primary emotion set was fear/happiness/sadness, which is balanced within
every dataset. Neutral-inclusive analysis was predefined as secondary. Each
emotion contributed equally to the same-emotion mean and each ordered emotion
pair contributed equally to the different-emotion mean.

Centered 40-s segments were primary and full clips were a sensitivity. Signed
and absolute topology were evaluated in five bands. Inference used
{n_permutations:,} permutations that shuffled emotion labels within sessions in
both datasets. A maximum statistic controlled FWER jointly across 2 emotion
sets x 2 segments x 2 topologies x 5 bands = 40 outcomes for each dataset
pair. A feature was considered cross-dataset invariant only if the identical
positive outcome was corrected-significant in all three dataset pairs.

## Common corrected result

{common_rows}

## Five strongest outcomes per dataset pair

| Dataset pair | Emotion set | Segment | Topology | Band | Effect | FWER p |
|---|---|---|---|---|---:|---:|
{best_rows}

## Stimulus-independence audit

The stimulus spreadsheets show extensive reuse of the same films and series
across SEED datasets. The table reports clips remaining after conservatively
removing every source film/series also present in the paired dataset:

| Dataset pair | Dataset | Emotion | Source-disjoint clips/total |
|---|---|---|---:|
{overlap_rows}

No dataset pair retains at least one source-disjoint fear, happiness, and
sadness clip on both sides. In particular, every SEED-V fear, happiness, and
sadness source appears in SEED-VII. Therefore a fully stimulus-independent
three-dataset emotion-signature test is not identifiable from these datasets.
The significant full-clip SEED-V/SEED-VII beta/gamma outcomes are confounded by
stimulus-source reuse and cannot be interpreted as universal emotion effects.

## Interpretation rule

A common positive result would require both statistical replication and
stimulus independence. Neither requirement is met here: there is no common
corrected outcome, and the stimulus sets overlap extensively. These ISFC
features therefore do not support the proposed strong emotion-signature claim.
"""
    (output_path / "RESULTS.md").write_text(text)


def self_check():
    emotions = ("fear", "happy", "sad")
    labels = np.repeat(emotions, 2)
    matrix = np.where(labels[:, None] == labels[None, :], 0.7, 0.2)
    weights = emotion_weights(labels, labels, emotions)
    assert np.isclose((matrix * weights).sum(), 0.5)
    rng = np.random.default_rng(RANDOM_SEED)
    batches = permuted_labels(labels, np.repeat([1, 2], 3), 20, rng)
    assert batches.shape == (20, 6)
    assert all(np.array_equal(np.sort(row[:3]), np.sort(labels[:3])) for row in batches)
    print("Cross-dataset emotion RSA self-check passed")


def main():
    args = parse_args()
    if args.check:
        self_check()
        return
    args.output_path.mkdir(parents=True, exist_ok=True)
    dataset_outputs = {
        name: load_or_build_dataset(name, path, args.output_path)
        for name, path in DATASETS.items()
    }
    pair_matrices = {}
    result_frames = []
    for first, second in DATASET_PAIRS:
        print(f"\n### {first} ↔ {second}", flush=True)
        matrices, labels = outcome_similarities(
            dataset_outputs[first][1], dataset_outputs[second][1]
        )
        pair_matrices[(first, second)] = (matrices, labels)
        result_frames.append(pair_inference(
            f"{first}_x_{second}",
            dataset_outputs[first][0],
            dataset_outputs[second][0],
            matrices,
            labels,
            args.permutations,
        ))
    results = pd.concat(result_frames, ignore_index=True)
    common = common_results(results)
    overlap = source_overlap_audit(dataset_outputs)
    results.to_csv(args.output_path / "dataset_pair_results.csv", index=False)
    common.to_csv(args.output_path / "common_results.csv", index=False)
    overlap.to_csv(args.output_path / "stimulus_source_overlap.csv", index=False)
    plot_effects(results, args.output_path)
    plot_best_matrices(dataset_outputs, pair_matrices, common, args.output_path)
    write_report(results, common, overlap, args.output_path, args.permutations)
    print("\nCommon corrected results:")
    print(common[common["significant_all_three"]].to_string(index=False))


if __name__ == "__main__":
    main()
