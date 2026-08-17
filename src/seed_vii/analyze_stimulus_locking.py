import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from extract_inter_subject_log_relative_psd_isc import (
    align_subject_features,
    calculate_group_isc,
    windowed_log_relative_psd,
)
from psd_config import BANDS, DATASET, NOVERLAP, SEGMENTS, select_segment


METRICS = np.asarray([
    "same_channel_mean_z",
    "cross_channel_mean_abs_z",
])
RANDOM_SEED = 42
N_PERMUTATIONS = 10000


def summarize_isc(matrix):
    z_values = np.arctanh(matrix)
    same_channel = np.eye(matrix.shape[-1], dtype=bool)
    return np.asarray([
        z_values[:, same_channel].mean(axis=1),
        np.abs(z_values[:, ~same_channel]).mean(axis=1),
    ])


def circular_shift_null(subject_features, n_permutations, random):
    observed = summarize_isc(calculate_group_isc(subject_features)[0])
    null = np.empty((n_permutations, *observed.shape), dtype=np.float32)
    n_subjects, _, _, n_windows = subject_features.shape

    for permutation_index in range(n_permutations):
        shifts = random.integers(0, n_windows, size=n_subjects)
        shifts[0] = 0
        shifted = np.asarray([
            np.roll(features, shift, axis=-1)
            for features, shift in zip(subject_features, shifts)
        ])
        null[permutation_index] = summarize_isc(
            calculate_group_isc(shifted)[0]
        )

    return observed, null


def permutation_p_values(observed, null):
    denominator = len(null) + 1
    raw_p = ((null >= observed).sum(axis=0) + 1) / denominator
    null_band_maximum = null.max(axis=2)
    max_band_fwer_p = (
        (
            null_band_maximum[:, :, None]
            >= observed[None, :, :]
        ).sum(axis=0)
        + 1
    ) / denominator
    return raw_p, max_band_fwer_p


def result_rows(observed, null, metadata):
    raw_p, max_band_fwer_p = permutation_p_values(observed, null)
    rows = []
    for metric_index, metric in enumerate(METRICS):
        for band_index, band in enumerate(BANDS):
            rows.append({
                **metadata,
                "metric": metric,
                "band": band,
                "observed_mean_z": observed[metric_index, band_index],
                "shift_null_mean_z": null[:, metric_index, band_index].mean(),
                "observed_minus_shift_null_z": (
                    observed[metric_index, band_index]
                    - null[:, metric_index, band_index].mean()
                ),
                "permutation_p": raw_p[metric_index, band_index],
                "max_band_fwer_p": max_band_fwer_p[
                    metric_index,
                    band_index,
                ],
                "n_permutations": len(null),
            })
    return rows


def load_subject_features(group, preprocessed_path, segment, noverlap):
    subject_features = []
    for row in group.sort_values("subject_id").itertuples(index=False):
        data = np.load(preprocessed_path / row.epoch_file)
        data, _ = select_segment(data, segment)
        subject_features.append(
            windowed_log_relative_psd(data, noverlap=noverlap)
        )
    return align_subject_features(subject_features)


def run_groups(args, analysis_path):
    preprocessed_path = (
        ROOT / "derivatives" / "preprocessed" / args.preprocessed_dataset
    )
    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    if args.stimulus_selection:
        selection = pd.read_csv(args.stimulus_selection)
        selected = selection.loc[selection["selected"], "stimulus_id"]
        metadata = metadata[metadata["stimulus_id"].isin(selected)]

    groups = list(metadata.groupby(["session_id", "trial"], sort=True))
    indexed_groups = list(enumerate(groups, start=1))
    if args.group_index is not None:
        indexed_groups = [indexed_groups[args.group_index - 1]]

    parts_path = analysis_path / "stimulus_locking" / "parts"
    parts_path.mkdir(parents=True, exist_ok=True)
    noverlap = 0 if args.non_overlapping_windows else NOVERLAP

    for group_index, ((session_id, trial), group) in indexed_groups:
        features = load_subject_features(
            group,
            preprocessed_path,
            args.segment,
            noverlap,
        )
        observed, null = circular_shift_null(
            features,
            args.permutations,
            np.random.default_rng(args.random_seed + group_index),
        )
        first = group.iloc[0]
        output_file = parts_path / f"group-{group_index:02d}.npz"
        np.savez_compressed(
            output_file,
            observed=observed,
            null=null,
            metrics=METRICS,
            bands=np.asarray(list(BANDS)),
            group_index=group_index,
            session_id=session_id,
            trial=trial,
            emotion=first["emotion"],
            n_subjects=len(features),
            n_psd_windows=features.shape[-1],
            n_permutations=args.permutations,
            random_seed=args.random_seed + group_index,
            shift_method=(
                "independent_uniform_circular_subject_shifts;"
                "first_subject_fixed"
            ),
        )
        print(
            f"Saved group {group_index}: session {session_id}, "
            f"trial {trial}, {features.shape[-1]} windows to {output_file}"
        )


def combine_parts(args, analysis_path):
    output_path = analysis_path / "stimulus_locking"
    part_files = sorted((output_path / "parts").glob("group-*.npz"))
    if (
        args.expected_groups is not None
        and len(part_files) != args.expected_groups
    ):
        raise ValueError(
            f"Expected {args.expected_groups} group files, found {len(part_files)}"
        )

    parts = []
    for part_file in part_files:
        with np.load(part_file) as part:
            parts.append({key: part[key] for key in part.files})

    observed = np.stack([part["observed"] for part in parts])
    null = np.stack([part["null"] for part in parts])
    emotions = np.asarray([part["emotion"].item() for part in parts])

    clip_rows = []
    for part in parts:
        clip_rows.extend(result_rows(
            part["observed"],
            part["null"],
            {
                "scope": "stimulus",
                "emotion": part["emotion"].item(),
                "stimulus_id": int(part["trial"]),
                "session_id": int(part["session_id"]),
                "n_stimuli": 1,
            },
        ))

    summary_rows = []
    scopes = [("all", np.ones(len(parts), dtype=bool))]
    scopes.extend(
        (emotion, emotions == emotion)
        for emotion in sorted(set(emotions))
    )
    for scope, selected in scopes:
        summary_rows.extend(result_rows(
            observed[selected].mean(axis=0),
            null[selected].mean(axis=0),
            {
                "scope": scope,
                "emotion": scope if scope != "all" else "all",
                "stimulus_id": "all",
                "session_id": "all",
                "n_stimuli": int(selected.sum()),
            },
        ))

    pd.DataFrame(clip_rows).to_csv(
        output_path / "clip_results.csv",
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        output_path / "summary.csv",
        index=False,
    )
    print(f"Combined {len(parts)} groups in {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Test whether SEED-VII log-relative PSD ISFC depends on "
            "same-clip temporal alignment."
        )
    )
    parser.add_argument("--segment", choices=SEGMENTS, default="full")
    parser.add_argument("--preprocessed-dataset", default=DATASET)
    parser.add_argument(
        "--analysis-name",
        default="all_nonneutral_log_relative_psd_isfc",
    )
    parser.add_argument("--stimulus-selection")
    parser.add_argument("--non-overlapping-windows", action="store_true")
    parser.add_argument("--group-index", type=int)
    parser.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "derivatives",
    )
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--expected-groups", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    analysis_path = (
        args.output_root
        / "connectivity"
        / DATASET
        / args.analysis_name
        / args.segment
    )
    if args.combine:
        combine_parts(args, analysis_path)
    else:
        run_groups(args, analysis_path)


if __name__ == "__main__":
    main()
