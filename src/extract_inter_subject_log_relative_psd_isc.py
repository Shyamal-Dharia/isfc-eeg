import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.signal import spectrogram

from psd_config import (
    ANALYSIS_SEGMENT,
    BANDS,
    DATASET,
    NOVERLAP,
    NPERSEG,
    PSD_TOTAL_BAND,
    SEGMENTS,
    SFREQ,
    WINDOW_SECONDS,
    load_channel_order,
    select_segment,
)


CORRELATION_LIMIT = 0.999999


def frequency_mask(frequencies, low, high):
    if high == PSD_TOTAL_BAND[1]:
        return (frequencies >= low) & (frequencies <= high)
    return (frequencies >= low) & (frequencies < high)


def integrate_power(psd, frequencies, low, high):
    mask = frequency_mask(frequencies, low, high)
    return np.trapezoid(psd[:, mask, :], frequencies[mask], axis=1)


def windowed_log_relative_psd(data, noverlap=NOVERLAP):
    frequencies, _, psd = spectrogram(
        data,
        fs=SFREQ,
        window="hann",
        nperseg=NPERSEG,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        mode="psd",
        axis=-1,
    )

    total_power = integrate_power(psd, frequencies, *PSD_TOTAL_BAND)
    total_power = np.maximum(total_power, np.finfo(total_power.dtype).tiny)

    features = np.empty(
        (len(BANDS), data.shape[0], psd.shape[-1]),
        dtype=np.float32,
    )
    for band_index, (low, high) in enumerate(BANDS.values()):
        band_power = integrate_power(psd, frequencies, low, high)
        relative_power = band_power / total_power
        relative_power = np.maximum(
            relative_power,
            np.finfo(relative_power.dtype).tiny,
        )
        features[band_index] = np.log(relative_power)

    mean = features.mean(axis=-1, keepdims=True)
    std = features.std(axis=-1, keepdims=True)
    std[std == 0] = 1
    return (features - mean) / std


def calculate_pair_isc(features_a, features_b):
    n_bands, n_channels, n_windows = features_a.shape
    correlations = np.empty(
        (n_bands, n_channels, n_channels),
        dtype=np.float32,
    )

    for band_index in range(n_bands):
        values = features_a[band_index] @ features_b[band_index].T
        values = values / n_windows

        # A(i)-B(j) and A(j)-B(i) are two cross-subject measurements.
        correlations[band_index] = (values + values.T) / 2

    return np.clip(correlations, -CORRELATION_LIMIT, CORRELATION_LIMIT)


def calculate_pair_wasserstein(features_a, features_b):
    n_bands, n_channels, _ = features_a.shape
    sorted_a = np.sort(features_a, axis=-1)
    sorted_b = np.sort(features_b, axis=-1)
    distances = np.empty(
        (n_bands, n_channels, n_channels),
        dtype=np.float32,
    )

    for band_index in range(n_bands):
        values = np.abs(
            sorted_a[band_index, :, None, :]
            - sorted_b[band_index, None, :, :]
        ).mean(axis=-1)

        # A(i)-B(j) and A(j)-B(i) are two cross-subject measurements.
        distances[band_index] = (values + values.T) / 2

    return distances


def calculate_group_isc(subject_features):
    z_sum = None
    pair_sum = None
    pair_sum_squares = None
    n_pairs = 0

    for subject_a, subject_b in itertools.combinations(subject_features, 2):
        pair_correlation = calculate_pair_isc(subject_a, subject_b)
        pair_z = np.arctanh(pair_correlation)

        if z_sum is None:
            z_sum = np.zeros_like(pair_z, dtype=np.float64)
            pair_sum = np.zeros_like(pair_correlation, dtype=np.float64)
            pair_sum_squares = np.zeros_like(
                pair_correlation,
                dtype=np.float64,
            )

        z_sum += pair_z
        pair_sum += pair_correlation
        pair_sum_squares += pair_correlation ** 2
        n_pairs += 1

    group_mean = np.tanh(z_sum / n_pairs)
    raw_pair_mean = pair_sum / n_pairs
    pair_variance = (
        pair_sum_squares - n_pairs * raw_pair_mean ** 2
    ) / (n_pairs - 1)
    pair_std = np.sqrt(np.maximum(pair_variance, 0))

    return (
        group_mean.astype(np.float32),
        pair_std.astype(np.float32),
        n_pairs,
    )


def calculate_group_wasserstein(subject_features):
    pair_sum = None
    pair_sum_squares = None
    n_pairs = 0

    for subject_a, subject_b in itertools.combinations(subject_features, 2):
        pair_distance = calculate_pair_wasserstein(subject_a, subject_b)

        if pair_sum is None:
            pair_sum = np.zeros_like(pair_distance, dtype=np.float64)
            pair_sum_squares = np.zeros_like(
                pair_distance,
                dtype=np.float64,
            )

        pair_sum += pair_distance
        pair_sum_squares += pair_distance ** 2
        n_pairs += 1

    group_mean = pair_sum / n_pairs
    pair_variance = (
        pair_sum_squares - n_pairs * group_mean ** 2
    ) / (n_pairs - 1)
    pair_std = np.sqrt(np.maximum(pair_variance, 0))

    return (
        group_mean.astype(np.float32),
        pair_std.astype(np.float32),
        n_pairs,
    )


def align_subject_features(subject_features):
    n_windows = min(features.shape[-1] for features in subject_features)
    return np.asarray([
        features[..., :n_windows]
        for features in subject_features
    ])


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate group inter-subject correlations and Wasserstein "
            "distances of log-relative PSD time courses for each session "
            "and stimulus."
        )
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default=ANALYSIS_SEGMENT,
        help="Centered 60-second analysis window.",
    )
    parser.add_argument(
        "--group-index",
        type=int,
        default=None,
        help=(
            "Process one 1-based session-stimulus group. This is intended "
            "for a 45-task SLURM array."
        ),
    )
    parser.add_argument(
        "--preprocessed-dataset",
        default=DATASET,
        help="Name under derivatives/preprocessed/ to read epochs from.",
    )
    parser.add_argument(
        "--analysis-name",
        default="inter_subject_log_relative_psd_isc",
        help="Name under derivatives/connectivity/DATASET/ to write results.",
    )
    parser.add_argument(
        "--stimulus-selection",
        default=None,
        help=(
            "CSV containing stimulus_id and selected columns. Only selected "
            "stimuli are analyzed."
        ),
    )
    parser.add_argument(
        "--non-overlapping-windows",
        action="store_true",
        help="Use non-overlapping 4-second windows.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    project_path = os.getcwd()
    preprocessed_path = os.path.join(
        project_path,
        "derivatives",
        "preprocessed",
        args.preprocessed_dataset,
    )
    output_path = os.path.join(
        project_path,
        "derivatives",
        "connectivity",
        DATASET,
        args.analysis_name,
        args.segment,
    )
    os.makedirs(output_path, exist_ok=True)
    metadata_parts_path = os.path.join(output_path, "metadata_parts")
    os.makedirs(metadata_parts_path, exist_ok=True)

    metadata = pd.read_csv(
        os.path.join(preprocessed_path, "metadata.csv")
    )
    if args.stimulus_selection:
        selection = pd.read_csv(args.stimulus_selection)
        selected_stimuli = selection.loc[
            selection["selected"],
            "stimulus_id",
        ]
        metadata = metadata[
            metadata["stimulus_id"].isin(selected_stimuli)
        ]
    channels = load_channel_order(project_path, DATASET)
    noverlap = 0 if args.non_overlapping_windows else NOVERLAP

    output_rows = []
    groups = list(metadata.groupby(["session_id", "trial"], sort=True))

    if args.group_index is not None:
        groups = [groups[args.group_index - 1]]

    for (session_id, trial), group in groups:
        group = group.sort_values("subject_id")
        subject_features = []
        segment_start_sample = None
        segment_duration_sec = None

        for row in group.itertuples(index=False):
            data = np.load(os.path.join(preprocessed_path, row.epoch_file))
            data, start_sample = select_segment(data, args.segment)
            features = windowed_log_relative_psd(data, noverlap=noverlap)
            subject_features.append(features)

            if segment_start_sample is None:
                segment_start_sample = start_sample
                segment_duration_sec = data.shape[-1] / SFREQ

        subject_features = align_subject_features(subject_features)
        group_mean, pair_std, n_pairs = calculate_group_isc(
            subject_features
        )
        wasserstein_mean, wasserstein_pair_std, _ = (
            calculate_group_wasserstein(subject_features)
        )

        first_row = group.iloc[0]
        output_name = (
            f"ses-{session_id:02d}_trial-{trial:02d}_"
            f"label-{first_row['label']}_{first_row['emotion']}_"
            "inter-subject-log-relative-psd-isc.npz"
        )

        np.savez_compressed(
            os.path.join(output_path, output_name),
            log_relative_psd_isc=group_mean,
            log_relative_psd_wasserstein=wasserstein_mean,
            pair_std=pair_std,
            wasserstein_pair_std=wasserstein_pair_std,
            bands=np.asarray(list(BANDS), dtype=str),
            band_limits_hz=np.asarray(list(BANDS.values())),
            channels=np.asarray(channels, dtype=str),
            sfreq=SFREQ,
            window_seconds=WINDOW_SECONDS,
            nperseg=NPERSEG,
            noverlap=noverlap,
            n_psd_windows=subject_features.shape[-1],
            segment_mode=args.segment,
            segment_start_sec=segment_start_sample / SFREQ,
            segment_duration_sec=segment_duration_sec,
            feature="log_relative_psd",
            relative_power_denominator="within_window_channel_total_1_50_hz_psd",
            feature_transform="log(relative_power)",
            feature_standardization=(
                "zscore_within_subject_trial_channel_band_across_windows"
            ),
            pair_aggregation="fisher_z_mean",
            wasserstein_pair_aggregation="arithmetic_mean",
            wasserstein_distance=(
                "1d_first_wasserstein_between_empirical_window_distributions"
            ),
            session_id=session_id,
            trial=trial,
            label=first_row["label"],
            emotion=first_row["emotion"],
            n_subjects=len(subject_features),
            n_subject_pairs=n_pairs,
        )

        output_rows.append({
            "session_id": session_id,
            "trial": trial,
            "label": first_row["label"],
            "emotion": first_row["emotion"],
            "n_subjects": len(subject_features),
            "n_subject_pairs": n_pairs,
            "segment_mode": args.segment,
            "segment_start_sec": segment_start_sample / SFREQ,
            "segment_duration_sec": segment_duration_sec,
            "n_psd_windows": subject_features.shape[-1],
            "log_relative_psd_isc_file": output_name,
        })

        print(
            f"Session {session_id}, trial {trial:02d}: "
            f"{len(subject_features)} subjects, {n_pairs} pairs, "
            f"{subject_features.shape[-1]} PSD windows"
        )

    output_metadata = pd.DataFrame(output_rows)
    if args.group_index is None:
        metadata_file = os.path.join(output_path, "metadata.csv")
    else:
        metadata_file = os.path.join(
            metadata_parts_path,
            f"group-{args.group_index:02d}.csv",
        )

    output_metadata.to_csv(metadata_file, index=False)

    print(
        "Saved "
        f"{len(output_metadata)} session-stimulus log-relative PSD ISC matrices"
    )
    print(f"Metadata: {metadata_file}")


if __name__ == "__main__":
    main()
