import argparse
from itertools import combinations, combinations_with_replacement
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from extract_inter_subject_log_relative_psd_isc import (
    align_subject_features,
    calculate_pair_isc,
    windowed_log_relative_psd,
)
from plot_inter_subject_log_relative_psd_isc_templates import (
    REGIONS,
    region_ordered_channels,
    reordered_matrix,
    save_emotion_template_figures,
)
from psd_config import BANDS, DATASET, NPERSEG, load_channel_order


EMOTIONS = ["anger", "disgust", "fear", "happy", "sad", "surprise"]
EMOTION_COLORS = {
    "anger": "#d73027",
    "disgust": "#7b3294",
    "fear": "#4575b4",
    "happy": "#1a9850",
    "sad": "#636363",
    "surprise": "#fdae61",
}
CORRELATION_LIMIT = 0.999999
MAX_BAD_WINDOW_FRACTION = 0.20
RANDOM_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare subject-level leave-one-out ISFC among the three most "
            "reliably intense clips for each non-neutral SEED-VII emotion."
        )
    )
    parser.add_argument("--preprocessed-dataset", default="SEED_VII_v2")
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=(
            ROOT
            / "derivatives/connectivity/SEED_VII/stimulus_selection"
            / "selected_stimuli.csv"
        ),
    )
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def repeated_measures_f(values):
    """One-factor repeated-measures F and partial eta squared by outcome."""
    values = np.asarray(values, dtype=np.float64)
    n_subjects, n_emotions, _ = values.shape
    grand_mean = values.mean(axis=(0, 1))
    subject_means = values.mean(axis=1)
    emotion_means = values.mean(axis=0)
    ss_total = ((values - grand_mean) ** 2).sum(axis=(0, 1))
    ss_subject = n_emotions * (
        (subject_means - grand_mean) ** 2
    ).sum(axis=0)
    ss_emotion = n_subjects * (
        (emotion_means - grand_mean) ** 2
    ).sum(axis=0)
    ss_error = np.maximum(
        ss_total - ss_subject - ss_emotion,
        np.finfo(float).eps,
    )
    statistic = (ss_emotion / (n_emotions - 1)) / (
        ss_error / ((n_subjects - 1) * (n_emotions - 1))
    )
    partial_eta_squared = ss_emotion / (ss_emotion + ss_error)
    return statistic, partial_eta_squared


def random_emotion_orders(rng, batch_size, n_subjects, n_emotions):
    return rng.random((batch_size, n_subjects, n_emotions)).argsort(axis=2)


def max_f_permutation(values, n_permutations, random_seed=RANDOM_SEED):
    """Raw and max-F FWER p-values for a complete subject x emotion table."""
    values = np.asarray(values, dtype=np.float32)
    observed, partial_eta_squared = repeated_measures_f(values)
    n_subjects, n_emotions, n_outcomes = values.shape
    grand_mean = values.mean(axis=(0, 1), dtype=np.float64)
    subject_means = values.mean(axis=1, dtype=np.float64)
    ss_total = ((values - grand_mean) ** 2).sum(axis=(0, 1))
    ss_subject = n_emotions * (
        (subject_means - grand_mean) ** 2
    ).sum(axis=0)
    emotion_invariant = ss_total - ss_subject
    raw_exceedances = np.zeros(n_outcomes, dtype=np.int64)
    max_exceedances = np.zeros(n_outcomes, dtype=np.int64)
    rng = np.random.default_rng(random_seed)

    # ponytail: batch permutation arrays; increase only if this becomes I/O bound.
    batch_limit = 32 if n_outcomes > 1000 else 256
    completed = 0
    while completed < n_permutations:
        batch_size = min(batch_limit, n_permutations - completed)
        orders = random_emotion_orders(
            rng,
            batch_size,
            n_subjects,
            n_emotions,
        )
        indices = np.broadcast_to(
            orders[..., None],
            (batch_size, n_subjects, n_emotions, n_outcomes),
        )
        permuted = np.take_along_axis(
            np.broadcast_to(
                values[None],
                (batch_size,) + values.shape,
            ),
            indices,
            axis=2,
        )
        emotion_means = permuted.mean(axis=1, dtype=np.float64)
        ss_emotion = n_subjects * (
            (emotion_means - grand_mean) ** 2
        ).sum(axis=1)
        ss_error = np.maximum(
            emotion_invariant[None] - ss_emotion,
            np.finfo(float).eps,
        )
        statistics = (ss_emotion / (n_emotions - 1)) / (
            ss_error / ((n_subjects - 1) * (n_emotions - 1))
        )
        raw_exceedances += (statistics >= observed[None]).sum(axis=0)
        batch_maximum = statistics.max(axis=1)
        max_exceedances += (
            batch_maximum[:, None] >= observed[None]
        ).sum(axis=0)
        completed += batch_size

    denominator = n_permutations + 1
    return {
        "f_statistic": observed,
        "partial_eta_squared": partial_eta_squared,
        "permutation_p": (raw_exceedances + 1) / denominator,
        "max_f_fwer_p": (max_exceedances + 1) / denominator,
    }


def paired_t_statistics(differences):
    differences = np.asarray(differences, dtype=np.float64)
    mean = differences.mean(axis=0)
    standard_deviation = differences.std(axis=0, ddof=1)
    standard_error = standard_deviation / np.sqrt(differences.shape[0])
    statistic = np.divide(
        mean,
        standard_error,
        out=np.zeros_like(mean),
        where=standard_error > 0,
    )
    cohens_dz = np.divide(
        mean,
        standard_deviation,
        out=np.zeros_like(mean),
        where=standard_deviation > 0,
    )
    return statistic, mean, standard_error, cohens_dz


def max_t_posthoc(values, n_permutations, random_seed=RANDOM_SEED):
    """All paired emotion contrasts with max-|t| FWER across the family."""
    values = np.asarray(values, dtype=np.float32)
    n_subjects, n_emotions, n_outcomes = values.shape
    emotion_pairs = np.asarray(list(combinations(range(n_emotions), 2)))
    differences = (
        values[:, emotion_pairs[:, 0], :]
        - values[:, emotion_pairs[:, 1], :]
    )
    observed, mean, standard_error, cohens_dz = paired_t_statistics(
        differences
    )
    raw_exceedances = np.zeros_like(observed, dtype=np.int64)
    max_exceedances = np.zeros_like(observed, dtype=np.int64)
    rng = np.random.default_rng(random_seed)
    completed = 0

    while completed < n_permutations:
        batch_size = min(128, n_permutations - completed)
        orders = random_emotion_orders(
            rng,
            batch_size,
            n_subjects,
            n_emotions,
        )
        indices = np.broadcast_to(
            orders[..., None],
            (batch_size, n_subjects, n_emotions, n_outcomes),
        )
        permuted = np.take_along_axis(
            np.broadcast_to(
                values[None],
                (batch_size,) + values.shape,
            ),
            indices,
            axis=2,
        )
        permuted_differences = (
            permuted[:, :, emotion_pairs[:, 0], :]
            - permuted[:, :, emotion_pairs[:, 1], :]
        )
        statistics = paired_t_statistics(
            np.moveaxis(permuted_differences, 1, 0)
        )[0]
        absolute_statistics = np.abs(statistics)
        raw_exceedances += (
            absolute_statistics >= np.abs(observed)[None]
        ).sum(axis=0)
        batch_maximum = absolute_statistics.max(axis=(1, 2))
        max_exceedances += (
            batch_maximum[:, None, None] >= np.abs(observed)[None]
        ).sum(axis=0)
        completed += batch_size

    denominator = n_permutations + 1
    critical_t = student_t.ppf(0.975, n_subjects - 1)
    return {
        "emotion_pairs": emotion_pairs,
        "t_statistic": observed,
        "mean_difference_z": mean,
        "ci_95_low_z": mean - critical_t * standard_error,
        "ci_95_high_z": mean + critical_t * standard_error,
        "cohens_dz": cohens_dz,
        "permutation_p": (raw_exceedances + 1) / denominator,
        "max_t_fwer_p": (max_exceedances + 1) / denominator,
    }


def standardize_valid_features(subject_features, bad_window_masks=None):
    subject_features = np.asarray(subject_features, dtype=np.float32)
    if bad_window_masks is None:
        bad_window_masks = np.zeros(
            (len(subject_features), subject_features.shape[-1]),
            dtype=bool,
        )
    bad_window_masks = np.asarray(bad_window_masks, dtype=bool)
    cleaned_features = np.empty_like(subject_features)
    for subject_index, features in enumerate(subject_features):
        valid = ~bad_window_masks[subject_index]
        mean = features[..., valid].mean(axis=-1, keepdims=True)
        standard_deviation = features[..., valid].std(
            axis=-1, keepdims=True
        )
        standard_deviation[standard_deviation == 0] = 1
        cleaned = (features - mean) / standard_deviation
        cleaned[..., ~valid] = 0
        cleaned_features[subject_index] = cleaned
    return cleaned_features, bad_window_masks


def within_subject_correlations(subject_features, bad_window_masks=None):
    """Correlate channels within each subject after artifact censoring."""
    cleaned_features, bad_window_masks = standardize_valid_features(
        subject_features,
        bad_window_masks,
    )
    return np.asarray([
        calculate_pair_isc(features[..., ~mask], features[..., ~mask])
        for features, mask in zip(cleaned_features, bad_window_masks)
    ])


def loo_correlations(subject_features, bad_window_masks=None):
    """Correlate each subject with the artifact-censored mean of the others."""
    cleaned_features, bad_window_masks = standardize_valid_features(
        subject_features,
        bad_window_masks,
    )

    reference_sum = cleaned_features.sum(axis=0, dtype=np.float64)
    valid_subject_count = (~bad_window_masks).sum(axis=0)
    matrices = []
    for subject_index, features in enumerate(cleaned_features):
        target_valid = ~bad_window_masks[subject_index]
        reference_count = valid_subject_count - target_valid.astype(int)
        valid = target_valid & (reference_count >= 2)
        reference = (
            reference_sum[..., valid] - features[..., valid]
        ) / reference_count[valid]
        reference -= reference.mean(axis=-1, keepdims=True)
        reference_std = reference.std(axis=-1, keepdims=True)
        reference_std[reference_std == 0] = 1
        reference = (reference / reference_std).astype(np.float32)
        matrices.append(calculate_pair_isc(features[..., valid], reference))
    return np.asarray(matrices)


def correction_columns(frame, p_column):
    p_values = frame[p_column].to_numpy()
    frame["holm_p"] = multipletests(p_values, method="holm")[1]
    frame["fdr_bh_p"] = multipletests(p_values, method="fdr_bh")[1]
    return frame


def prepare_selection(selection_file):
    selection = pd.read_csv(selection_file)
    selection = selection[
        selection["selected"] & selection["emotion"].isin(EMOTIONS)
    ].copy()
    selection["emotion"] = pd.Categorical(
        selection["emotion"], EMOTIONS, ordered=True
    )
    selection = selection.sort_values(["emotion", "emotion_rank"])
    counts = selection.groupby("emotion", observed=True).size()
    assert counts.reindex(EMOTIONS).eq(3).all(), counts.to_dict()
    return selection


def centered_window_slice(total_windows, requested_windows):
    if requested_windows is None:
        return slice(0, total_windows)
    if requested_windows > total_windows:
        raise ValueError(
            f"Requested {requested_windows} windows from {total_windows}"
        )
    start = (total_windows - requested_windows) // 2
    return slice(start, start + requested_windows)


def load_subject_stimulus_matrices(
    preprocessed_path,
    selection,
    subjects,
    n_windows=None,
    include_within_subject=False,
    required_clean_channels=None,
):
    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    metadata = metadata[
        metadata["stimulus_id"].isin(selection["stimulus_id"])
    ].copy()
    selection_lookup = selection.set_index("stimulus_id")
    bands = np.asarray(list(BANDS), dtype=str)
    channels = np.asarray(load_channel_order(ROOT, DATASET), dtype=str)
    matrices = np.full(
        (
            len(selection),
            len(subjects),
            len(bands),
            len(channels),
            len(channels),
        ),
        np.nan,
        dtype=np.float32,
    )
    within_matrices = (
        np.full_like(matrices, np.nan) if include_within_subject else None
    )
    exclusions = []
    stimulus_rows = []
    subject_index = {subject: index for index, subject in enumerate(subjects)}
    required_clean_channels = set(required_clean_channels or [])

    for stimulus_index, stimulus in enumerate(
        selection.itertuples(index=False)
    ):
        group = metadata[
            metadata["stimulus_id"] == stimulus.stimulus_id
        ].sort_values("subject_id")
        feature_subjects = []
        feature_arrays = []
        artifact_masks = []
        window_count = None

        for row in group.itertuples(index=False):
            interpolated = getattr(row, "bad_channels_interpolated", np.nan)
            interpolated = (
                set()
                if pd.isna(interpolated)
                else set(str(interpolated).split(";"))
            )
            reconstructed_roi = sorted(
                required_clean_channels & interpolated
            )
            if reconstructed_roi:
                exclusions.append({
                    "subject_id": row.subject_id,
                    "stimulus_id": row.stimulus_id,
                    "emotion": row.emotion,
                    "bad_artifact_windows": np.nan,
                    "artifact_windows": np.nan,
                    "bad_artifact_window_fraction": np.nan,
                    "threshold": np.nan,
                    "source_cnt": getattr(
                        row,
                        "source_cnt",
                        getattr(row, "source_mat", ""),
                    ),
                    "interpolated_roi_channels": ";".join(reconstructed_roi),
                    "reason": "required_roi_channel_interpolated",
                })
                continue

            artifact_mask = np.load(
                preprocessed_path / row.artifact_mask_file
            ).astype(bool)
            window_slice = centered_window_slice(len(artifact_mask), n_windows)
            artifact_mask = artifact_mask[window_slice]
            bad_fraction = artifact_mask.mean()
            if bad_fraction > MAX_BAD_WINDOW_FRACTION:
                exclusions.append({
                    "subject_id": row.subject_id,
                    "stimulus_id": row.stimulus_id,
                    "emotion": row.emotion,
                    "bad_artifact_windows": int(artifact_mask.sum()),
                    "artifact_windows": len(artifact_mask),
                    "bad_artifact_window_fraction": bad_fraction,
                    "threshold": MAX_BAD_WINDOW_FRACTION,
                    "source_cnt": getattr(
                        row,
                        "source_cnt",
                        getattr(row, "source_mat", ""),
                    ),
                    "reason": "bad_amplitude_window_fraction_above_0.20",
                })
                continue

            epoch = np.load(preprocessed_path / row.epoch_file)
            if n_windows is not None:
                start_sample = window_slice.start * NPERSEG
                end_sample = window_slice.stop * NPERSEG
                epoch = epoch[:, start_sample:end_sample]
            features = windowed_log_relative_psd(epoch, noverlap=0)
            assert features.shape[-1] == len(artifact_mask), (
                row.subject_id,
                row.stimulus_id,
                features.shape[-1],
                len(artifact_mask),
            )
            feature_subjects.append(row.subject_id)
            feature_arrays.append(features)
            artifact_masks.append(artifact_mask)

        feature_arrays = align_subject_features(feature_arrays)
        window_count = feature_arrays.shape[-1]
        artifact_masks = np.asarray([
            mask[:window_count] for mask in artifact_masks
        ])
        loo_matrices = loo_correlations(feature_arrays, artifact_masks)
        if include_within_subject:
            fc_matrices = within_subject_correlations(
                feature_arrays,
                artifact_masks,
            )
        for subject, matrix in zip(feature_subjects, loo_matrices):
            matrices[stimulus_index, subject_index[subject]] = matrix
        if include_within_subject:
            for subject, matrix in zip(feature_subjects, fc_matrices):
                within_matrices[stimulus_index, subject_index[subject]] = matrix

        selected = selection_lookup.loc[stimulus.stimulus_id]
        stimulus_rows.append({
            "stimulus_id": stimulus.stimulus_id,
            "session_id": stimulus.session_id,
            "emotion": str(stimulus.emotion),
            "emotion_rank": stimulus.emotion_rank,
            "reliable_high_segment_fraction": (
                selected.reliable_high_segment_fraction
            ),
            "n_subjects": len(feature_subjects),
            "n_4s_windows": window_count,
        })
        print(
            f"Stimulus {stimulus.stimulus_id:02d} {stimulus.emotion}: "
            f"{len(feature_subjects)} subjects, {window_count} windows",
            flush=True,
        )

    output = matrices, pd.DataFrame(stimulus_rows), pd.DataFrame(exclusions)
    return (*output, within_matrices) if include_within_subject else output


def average_stimuli_by_emotion(stimulus_matrices, selection):
    stimulus_z = np.arctanh(
        np.clip(stimulus_matrices, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    )
    emotion_z = []
    for emotion in EMOTIONS:
        indices = np.flatnonzero(
            selection["emotion"].astype(str).to_numpy() == emotion
        )
        emotion_z.append(np.nanmean(stimulus_z[indices], axis=0))
    emotion_z = np.moveaxis(np.asarray(emotion_z), 1, 0)
    assert np.isfinite(emotion_z).all()
    return stimulus_z, emotion_z


def scalar_values(emotion_z):
    n_channels = emotion_z.shape[-1]
    diagonal = np.eye(n_channels, dtype=bool)
    values = []
    metadata = []
    for band_index, band in enumerate(BANDS):
        band_values = emotion_z[:, :, band_index]
        values.append(band_values[..., diagonal].mean(axis=-1))
        metadata.append({"band": band, "metric": "same_channel_mean_z"})
        values.append(np.abs(band_values[..., ~diagonal]).mean(axis=-1))
        metadata.append({
            "band": band,
            "metric": "cross_channel_mean_abs_z",
        })
    return np.stack(values, axis=-1), metadata


def regional_values(emotion_z, channels):
    channel_index = {channel: index for index, channel in enumerate(channels)}
    region_pairs = list(combinations_with_replacement(REGIONS, 2))
    values = []
    metadata = []
    for band_index, band in enumerate(BANDS):
        band_values = emotion_z[:, :, band_index]
        for region_1, region_2 in region_pairs:
            indices_1 = [channel_index[name] for name in REGIONS[region_1]]
            indices_2 = [channel_index[name] for name in REGIONS[region_2]]
            block = band_values[..., indices_1, :][..., indices_2]
            if region_1 == region_2:
                mask = np.triu(
                    np.ones(block.shape[-2:], dtype=bool), k=1
                )
                value = block[..., mask].mean(axis=-1)
            else:
                value = block.mean(axis=(-2, -1))
            values.append(value)
            metadata.append({
                "band": band,
                "region_1": region_1,
                "region_2": region_2,
            })
    return np.stack(values, axis=-1), metadata


def channel_values(emotion_z, channels):
    row_indices, column_indices = np.triu_indices(len(channels), k=1)
    values = []
    metadata = []
    channel_regions = {
        channel: region
        for region, names in REGIONS.items()
        for channel in names
    }
    for band_index, band in enumerate(BANDS):
        values.append(
            emotion_z[:, :, band_index, row_indices, column_indices]
        )
        metadata.extend({
            "band": band,
            "channel_1": channels[row],
            "channel_2": channels[column],
            "region_1": channel_regions[channels[row]],
            "region_2": channel_regions[channels[column]],
        } for row, column in zip(row_indices, column_indices))
    return np.concatenate(values, axis=-1), metadata


def omnibus_table(values, metadata, n_permutations, random_seed):
    results = max_f_permutation(values, n_permutations, random_seed)
    frame = pd.DataFrame(metadata)
    for column, result_values in results.items():
        frame[column] = result_values
    frame["n_subjects"] = values.shape[0]
    frame["n_emotions"] = values.shape[1]
    frame["df_emotion"] = values.shape[1] - 1
    frame["df_error"] = (values.shape[0] - 1) * (values.shape[1] - 1)
    return correction_columns(frame, "permutation_p")


def posthoc_table(
    values,
    metadata,
    omnibus,
    n_permutations,
    random_seed,
):
    results = max_t_posthoc(values, n_permutations, random_seed)
    rows = []
    for pair_index, (first, second) in enumerate(results["emotion_pairs"]):
        for outcome_index, outcome in enumerate(metadata):
            row = dict(outcome)
            row.update({
                "emotion_1": EMOTIONS[first],
                "emotion_2": EMOTIONS[second],
                "contrast": f"{EMOTIONS[first]}_minus_{EMOTIONS[second]}",
                "n_subjects": values.shape[0],
            })
            for column, result_values in results.items():
                if column != "emotion_pairs":
                    row[column] = result_values[pair_index, outcome_index]
            row["emotion_1_mean_z"] = values[:, first, outcome_index].mean()
            row["emotion_2_mean_z"] = values[:, second, outcome_index].mean()
            row["omnibus_max_f_fwer_p"] = omnibus.iloc[
                outcome_index
            ]["max_f_fwer_p"]
            row["omnibus_gate_pass"] = (
                row["omnibus_max_f_fwer_p"] < 0.05
            )
            rows.append(row)
    return correction_columns(pd.DataFrame(rows), "permutation_p")


def subject_metric_tables(
    stimulus_z,
    emotion_z,
    selection,
    subjects,
):
    diagonal = np.eye(stimulus_z.shape[-1], dtype=bool)
    stimulus_rows = []
    for stimulus_index, stimulus in enumerate(selection.itertuples(index=False)):
        for subject_index, subject in enumerate(subjects):
            for band_index, band in enumerate(BANDS):
                matrix = stimulus_z[
                    stimulus_index, subject_index, band_index
                ]
                if not np.isfinite(matrix).all():
                    continue
                stimulus_rows.append({
                    "subject_id": subject,
                    "stimulus_id": stimulus.stimulus_id,
                    "emotion": str(stimulus.emotion),
                    "emotion_rank": stimulus.emotion_rank,
                    "band": band,
                    "same_channel_mean_z": matrix[diagonal].mean(),
                    "cross_channel_mean_abs_z": (
                        np.abs(matrix[~diagonal]).mean()
                    ),
                })

    emotion_rows = []
    for subject_index, subject in enumerate(subjects):
        for emotion_index, emotion in enumerate(EMOTIONS):
            for band_index, band in enumerate(BANDS):
                matrix = emotion_z[subject_index, emotion_index, band_index]
                emotion_rows.append({
                    "subject_id": subject,
                    "emotion": emotion,
                    "band": band,
                    "same_channel_mean_z": matrix[diagonal].mean(),
                    "cross_channel_mean_abs_z": (
                        np.abs(matrix[~diagonal]).mean()
                    ),
                })
    return pd.DataFrame(stimulus_rows), pd.DataFrame(emotion_rows)


def long_regional_table(values, metadata, subjects):
    rows = []
    for outcome_index, outcome in enumerate(metadata):
        for subject_index, subject in enumerate(subjects):
            for emotion_index, emotion in enumerate(EMOTIONS):
                rows.append({
                    "subject_id": subject,
                    "emotion": emotion,
                    **outcome,
                    "mean_fisher_z": values[
                        subject_index, emotion_index, outcome_index
                    ],
                })
    return pd.DataFrame(rows)


def add_channel_ticks(axis, ordered_channels, boundaries, show_y=True):
    positions = np.arange(len(ordered_channels))
    axis.set_xticks(positions)
    axis.set_xticklabels(
        ordered_channels, rotation=90, fontsize=3.5
    )
    axis.set_yticks(positions)
    axis.set_yticklabels(
        ordered_channels if show_y else [], fontsize=3.5
    )
    axis.tick_params(length=0, pad=1)
    for boundary in boundaries:
        axis.axhline(boundary, color="black", linewidth=0.6)
        axis.axvline(boundary, color="black", linewidth=0.6)


def plot_channel_templates(
    output_path,
    templates,
    channels,
    emotions=EMOTIONS,
):
    figure_path = output_path / "figures"
    figure_path.mkdir(parents=True, exist_ok=True)
    ordered_channels, boundaries, _ = region_ordered_channels(channels)
    plot_templates = templates.copy()
    diagonal = np.arange(len(channels))
    plot_templates[..., diagonal, diagonal] = np.nan
    color_map = plt.get_cmap("coolwarm").copy()
    color_map.set_bad("#d9d9d9")

    for band_index, band in enumerate(BANDS):
        matrices = np.asarray([
            reordered_matrix(
                plot_templates[emotion_index, band_index],
                channels,
                ordered_channels,
            )
            for emotion_index in range(len(emotions))
        ])
        limit = np.nanmax(np.abs(matrices))
        n_columns = min(3, len(emotions))
        n_rows = int(np.ceil(len(emotions) / n_columns))
        figure, axes = plt.subplots(
            n_rows,
            n_columns,
            figsize=(14, 4.5 * n_rows),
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
            )
            axes[emotion_index].set_title(emotion)
            add_channel_ticks(
                axes[emotion_index],
                ordered_channels,
                boundaries,
                show_y=emotion_index % n_columns == 0,
            )
        for axis in axes[len(emotions):]:
            axis.axis("off")
        figure.suptitle(
            f"{band} subject-level leave-one-out ISFC templates\n"
            "all channels; diagonal hidden"
        )
        figure.colorbar(
            image,
            ax=axes.tolist(),
            fraction=0.025,
            pad=0.015,
            label="correlation (r)",
        )
        figure.savefig(
            figure_path / f"emotion_templates_{band}_channels.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)


def plot_scalar_profiles(output_path, emotion_metrics, omnibus):
    figure, axes = plt.subplots(2, len(BANDS), figsize=(16, 7), sharex=True)
    metrics = ["same_channel_mean_z", "cross_channel_mean_abs_z"]
    ylabels = ["mean Fisher z", "mean absolute Fisher z"]
    for row_index, (metric, ylabel) in enumerate(zip(metrics, ylabels)):
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            group = emotion_metrics[emotion_metrics["band"] == band]
            summary = group.groupby("emotion", observed=True)[metric].agg(
                ["mean", "sem"]
            ).reindex(EMOTIONS)
            positions = np.arange(len(EMOTIONS))
            axis.errorbar(
                positions,
                summary["mean"],
                yerr=summary["sem"],
                color="#252525",
                linewidth=1,
                capsize=2,
            )
            axis.scatter(
                positions,
                summary["mean"],
                color=[EMOTION_COLORS[emotion] for emotion in EMOTIONS],
                zorder=3,
            )
            p_value = omnibus[
                (omnibus["band"] == band)
                & (omnibus["metric"] == metric)
            ]["max_f_fwer_p"].iloc[0]
            axis.set_title(f"{band}\nmax-F FWER p={p_value:.3g}")
            axis.set_xticks(positions)
            axis.set_xticklabels(EMOTIONS, rotation=45, ha="right")
            if band_index == 0:
                axis.set_ylabel(ylabel)
    figure.suptitle("Top-three reliable stimuli: subject-level emotion profiles")
    figure.tight_layout()
    figure.savefig(
        output_path / "figures/subject_emotion_profiles.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def matrix_from_region_rows(rows, value_column):
    regions = list(REGIONS)
    index = {region: i for i, region in enumerate(regions)}
    matrix = np.full((len(regions), len(regions)), np.nan)
    for row in rows.itertuples(index=False):
        first = index[row.region_1]
        second = index[row.region_2]
        matrix[first, second] = getattr(row, value_column)
        matrix[second, first] = getattr(row, value_column)
    return matrix


def plot_region_omnibus(output_path, omnibus):
    regions = list(REGIONS)
    figure, axes = plt.subplots(1, len(BANDS), figsize=(18, 4.2))
    for band_index, band in enumerate(BANDS):
        rows = omnibus[omnibus["band"] == band]
        matrix = matrix_from_region_rows(rows, "partial_eta_squared")
        image = axes[band_index].imshow(
            matrix, cmap="viridis", vmin=0, vmax=np.nanmax(
                omnibus["partial_eta_squared"]
            )
        )
        axes[band_index].set_title(band)
        axes[band_index].set_xticks(range(len(regions)))
        axes[band_index].set_xticklabels(
            regions, rotation=45, ha="right", fontsize=8
        )
        axes[band_index].set_yticks(range(len(regions)))
        axes[band_index].set_yticklabels(
            regions if band_index == 0 else [], fontsize=8
        )
        for row in rows[rows["max_f_fwer_p"] < 0.05].itertuples(index=False):
            first = regions.index(row.region_1)
            second = regions.index(row.region_2)
            axes[band_index].text(second, first, "*", ha="center", va="center")
            if first != second:
                axes[band_index].text(first, second, "*", ha="center", va="center")
    figure.suptitle(
        "Emotion effect by region pair (partial eta squared)\n"
        "* max-F FWER p < .05 across 75 band-region tests"
    )
    figure.colorbar(image, ax=axes.tolist(), fraction=0.02, pad=0.02)
    figure.savefig(
        output_path / "figures/region_emotion_omnibus.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def channel_matrix(rows, channels, value_column):
    index = {channel: i for i, channel in enumerate(channels)}
    matrix = np.full((len(channels), len(channels)), np.nan)
    for row in rows.itertuples(index=False):
        first = index[row.channel_1]
        second = index[row.channel_2]
        matrix[first, second] = getattr(row, value_column)
        matrix[second, first] = getattr(row, value_column)
    return matrix


def plot_channel_omnibus(output_path, omnibus, channels):
    ordered_channels, boundaries, _ = region_ordered_channels(channels)
    maximum = omnibus["partial_eta_squared"].max()
    for band in BANDS:
        rows = omnibus[omnibus["band"] == band]
        matrix = reordered_matrix(
            channel_matrix(rows, channels, "partial_eta_squared"),
            channels,
            ordered_channels,
        )
        figure, axis = plt.subplots(figsize=(10, 9))
        image = axis.imshow(matrix, cmap="viridis", vmin=0, vmax=maximum)
        add_channel_ticks(axis, ordered_channels, boundaries)
        for row in rows[rows["max_f_fwer_p"] < 0.05].itertuples(index=False):
            first = np.flatnonzero(ordered_channels == row.channel_1)[0]
            second = np.flatnonzero(ordered_channels == row.channel_2)[0]
            axis.text(second, first, "*", ha="center", va="center", fontsize=5)
            axis.text(first, second, "*", ha="center", va="center", fontsize=5)
        axis.set_title(
            f"{band} emotion effect by channel connection\n"
            "* max-F FWER p < .05 across all 9,455 band-channel tests"
        )
        figure.colorbar(image, ax=axis, label="partial eta squared")
        figure.savefig(
            output_path / f"figures/channel_emotion_omnibus_{band}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)


def plot_significant_posthoc(output_path, posthoc, prefix, label_columns):
    significant = posthoc[
        posthoc["omnibus_gate_pass"] & (posthoc["max_t_fwer_p"] < 0.05)
    ].copy()
    significant = significant.sort_values("max_t_fwer_p").head(30)
    figure_height = max(3, 0.28 * len(significant) + 1.5)
    figure, axis = plt.subplots(figsize=(10, figure_height))
    if significant.empty:
        axis.text(
            0.5,
            0.5,
            "No post-hoc contrast passed omnibus gating and global max-|t| FWER < .05",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.axis("off")
    else:
        labels = significant.apply(
            lambda row: " | ".join(
                [str(row[column]) for column in label_columns]
                + [row["contrast"]]
            ),
            axis=1,
        )
        positions = np.arange(len(significant))
        errors = np.vstack([
            significant["mean_difference_z"]
            - significant["ci_95_low_z"],
            significant["ci_95_high_z"]
            - significant["mean_difference_z"],
        ])
        axis.errorbar(
            significant["mean_difference_z"],
            positions,
            xerr=errors,
            fmt="o",
            color="#252525",
            capsize=2,
        )
        axis.axvline(0, color="#969696", linewidth=1)
        axis.set_yticks(positions)
        axis.set_yticklabels(labels, fontsize=8)
        axis.invert_yaxis()
        axis.set_xlabel("paired mean difference (Fisher z) with 95% CI")
    axis.set_title("Significant gated post-hoc emotion contrasts")
    figure.tight_layout()
    figure.savefig(
        output_path / f"figures/{prefix}_significant_posthoc.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_method_note(output_path, args, selection, exclusions):
    selected = ", ".join(
        f"{emotion}: "
        + "/".join(
            selection.loc[
                selection["emotion"].astype(str) == emotion,
                "stimulus_id",
            ].astype(str)
        )
        for emotion in EMOTIONS
    )
    note = f"""# Top-three reliable emotion comparison

This analysis uses the v2 preprocessed SEED-VII epochs and the three clips with
the highest reliable-high-intensity segment fraction for each of the six
non-neutral emotions. Selected stimuli: {selected}.

For every clip and subject, non-overlapping 4 s log-relative PSD time courses
were calculated in delta, theta, alpha, beta, and gamma. Each subject was
correlated with the mean standardized time course of all other retained
subjects (leave-one-subject-out ISFC). The three stimulus matrices per emotion
were Fisher-z transformed and averaged within subject before inference.

Bad-amplitude windows were censored from each target correlation and from the
leave-one-out reference at that time point. Subject-stimulus observations with more than
{MAX_BAD_WINDOW_FRACTION:.0%} bad-amplitude 4 s windows were excluded
({len(exclusions)} observations). A one-factor repeated-measures permutation
ANOVA tested the six emotions. Omnibus p-values use max-F family-wise error
control separately across 10 scalar, 75 regional, and 9,455 channel-connection
outcomes. Paired post-hoc tests for scalar and regional outcomes use a global
max-|t| correction within each family and are interpreted only after the
matching corrected omnibus test passes. This is the repeated-measures analogue
of the requested ANOVA/post-hoc workflow; ordinary Tukey HSD is not appropriate
because the same subjects contribute every emotion.

Neutral is not included because intensity is not defined comparably for a
neutral state. The selected clips are fixed exemplars, so inference generalizes
over participants, not over all possible emotional videos.

Random seed: {args.random_seed}. Permutations: {args.permutations}.
"""
    (output_path / "METHODS.md").write_text(note)


def main():
    args = parse_args()
    args.output_path.mkdir(parents=True, exist_ok=True)
    (args.output_path / "figures").mkdir(exist_ok=True)
    preprocessed_path = (
        ROOT / "derivatives/preprocessed" / args.preprocessed_dataset
    )
    selection = prepare_selection(args.selection_file)
    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, DATASET), dtype=str)

    stimulus_matrices, stimulus_metadata, exclusions = (
        load_subject_stimulus_matrices(
            preprocessed_path,
            selection,
            subjects,
        )
    )
    stimulus_z, emotion_z = average_stimuli_by_emotion(
        stimulus_matrices,
        selection,
    )
    templates = np.tanh(emotion_z.mean(axis=0))

    scalar, scalar_metadata = scalar_values(emotion_z)
    regions, region_metadata = regional_values(emotion_z, channels)
    channel_edges, channel_metadata = channel_values(emotion_z, channels)

    print("Running scalar max-F and max-|t| tests", flush=True)
    scalar_omnibus = omnibus_table(
        scalar, scalar_metadata, args.permutations, args.random_seed
    )
    scalar_posthoc = posthoc_table(
        scalar,
        scalar_metadata,
        scalar_omnibus,
        args.permutations,
        args.random_seed + 1,
    )
    print("Running regional max-F and max-|t| tests", flush=True)
    region_omnibus = omnibus_table(
        regions, region_metadata, args.permutations, args.random_seed + 2
    )
    region_posthoc = posthoc_table(
        regions,
        region_metadata,
        region_omnibus,
        args.permutations,
        args.random_seed + 3,
    )
    print("Running channel-connection max-F tests", flush=True)
    channel_omnibus = omnibus_table(
        channel_edges,
        channel_metadata,
        args.permutations,
        args.random_seed + 4,
    )

    stimulus_metrics, emotion_metrics = subject_metric_tables(
        stimulus_z,
        emotion_z,
        selection,
        subjects,
    )
    regional_subject_values = long_regional_table(
        regions, region_metadata, subjects
    )

    selection.to_csv(args.output_path / "selected_stimuli.csv", index=False)
    stimulus_metadata.to_csv(
        args.output_path / "stimulus_metadata.csv", index=False
    )
    exclusions.to_csv(
        args.output_path / "excluded_subject_stimuli.csv", index=False
    )
    stimulus_metrics.to_csv(
        args.output_path / "subject_stimulus_metrics.csv", index=False
    )
    emotion_metrics.to_csv(
        args.output_path / "subject_emotion_metrics.csv", index=False
    )
    regional_subject_values.to_csv(
        args.output_path / "region_subject_emotion.csv", index=False
    )
    scalar_omnibus.to_csv(
        args.output_path / "omnibus_results.csv", index=False
    )
    scalar_posthoc.to_csv(
        args.output_path / "posthoc_results.csv", index=False
    )
    region_omnibus.to_csv(
        args.output_path / "region_omnibus_results.csv", index=False
    )
    region_posthoc.to_csv(
        args.output_path / "region_posthoc_results.csv", index=False
    )
    channel_omnibus.to_csv(
        args.output_path / "channel_omnibus_results.csv", index=False
    )
    np.savez_compressed(
        args.output_path / "subject_emotion_matrices.npz",
        fisher_z=emotion_z.astype(np.float32),
        subjects=subjects,
        emotions=np.asarray(EMOTIONS),
        bands=np.asarray(list(BANDS)),
        channels=channels,
    )
    np.savez_compressed(
        args.output_path / "emotion_templates.npz",
        correlation=templates.astype(np.float32),
        emotions=np.asarray(EMOTIONS),
        bands=np.asarray(list(BANDS)),
        channels=channels,
    )

    save_emotion_template_figures(
        args.output_path,
        templates,
        EMOTIONS,
        list(BANDS),
        channels,
        hide_diagonal=True,
    )
    plot_channel_templates(args.output_path, templates, channels)
    plot_scalar_profiles(args.output_path, emotion_metrics, scalar_omnibus)
    plot_region_omnibus(args.output_path, region_omnibus)
    plot_channel_omnibus(args.output_path, channel_omnibus, channels)
    plot_significant_posthoc(
        args.output_path,
        scalar_posthoc,
        "scalar",
        ["band", "metric"],
    )
    plot_significant_posthoc(
        args.output_path,
        region_posthoc,
        "region",
        ["band", "region_1", "region_2"],
    )
    write_method_note(args.output_path, args, selection, exclusions)

    print(f"Saved analysis to {args.output_path}", flush=True)
    print(
        "Significant omnibus tests (max-F FWER): "
        f"scalar={(scalar_omnibus['max_f_fwer_p'] < 0.05).sum()}, "
        f"regional={(region_omnibus['max_f_fwer_p'] < 0.05).sum()}, "
        f"channel={(channel_omnibus['max_f_fwer_p'] < 0.05).sum()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
