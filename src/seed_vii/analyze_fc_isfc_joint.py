import argparse
from itertools import combinations
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/seed_vii"))

from analyze_all_video_mixed_effects import (
    PRIMARY_FORMULA,
    PRIMARY_REDUCED_FORMULA,
    fit_family,
    long_outcome_table,
    observation_table,
    plot_posthoc,
    plot_region_omnibus,
    prepare_all_stimuli,
)
from analyze_top3_emotion_differences import (
    BANDS,
    EMOTION_COLORS,
    EMOTIONS,
    REGIONS,
    average_stimuli_by_emotion,
    load_subject_stimulus_matrices,
    regional_values,
)
from plot_inter_subject_log_relative_psd_isc_templates import (
    region_ordered_channels,
    reordered_matrix,
)
from psd_config import DATASET, load_channel_order


DEFAULT_OUTPUT_PATH = (
    ROOT
    / "derivatives/connectivity/SEED_VII"
    / "all_video_mixed_effects_preproc_v2/sensitivities/fc_isfc_joint"
)
RANKING_FILE = (
    ROOT
    / "derivatives/connectivity/SEED_VII/stimulus_selection"
    / "stimulus_reliability.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare within-subject FC with leave-one-subject-out ISFC "
            "across all non-neutral SEED-VII videos."
        )
    )
    parser.add_argument("--preprocessed-dataset", default="SEED_VII_v2")
    parser.add_argument("--ranking-file", type=Path, default=RANKING_FILE)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def cross_channel_absolute_values(matrices_z, metric):
    diagonal = np.eye(matrices_z.shape[-1], dtype=bool)
    values = np.abs(matrices_z[..., ~diagonal]).mean(axis=-1)
    metadata = [{"band": band, "metric": metric} for band in BANDS]
    return values, metadata


def channel_pair_distances(channels):
    montage = mne.channels.read_custom_montage(
        ROOT / "data/SEED_VII/src/channel_62_pos.locs"
    )
    positions = montage.get_positions()["ch_pos"]
    coordinates = np.asarray([positions[channel] for channel in channels])
    rows, columns = np.triu_indices(len(channels), k=1)
    return np.linalg.norm(coordinates[rows] - coordinates[columns], axis=1)


def fc_isfc_magnitude_coupling(fc_z, isfc_z, distances):
    """Fisher-z correlation of absolute FC and ISFC edges beyond distance."""
    rows, columns = np.triu_indices(fc_z.shape[-1], k=1)
    fc_edges = np.abs(fc_z[..., rows, columns])
    isfc_edges = np.abs(isfc_z[..., rows, columns])
    output = np.full(fc_edges.shape[:-1], np.nan, dtype=np.float32)
    valid = np.isfinite(fc_edges).all(axis=-1) & np.isfinite(isfc_edges).all(axis=-1)
    if not valid.any():
        return output

    distance = distances - distances.mean()
    distance_sum_squares = distance @ distance
    first = fc_edges[valid]
    second = isfc_edges[valid]
    first = first - first.mean(axis=-1, keepdims=True)
    second = second - second.mean(axis=-1, keepdims=True)
    first -= (first @ distance / distance_sum_squares)[:, None] * distance
    second -= (second @ distance / distance_sum_squares)[:, None] * distance
    denominator = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    correlation = np.divide(
        (first * second).sum(axis=-1),
        denominator,
        out=np.zeros(len(first)),
        where=denominator > 0,
    )
    output[valid] = np.arctanh(np.clip(correlation, -0.999999, 0.999999))
    return output


def apply_secondary_correction(fc_omnibus, coupling_omnibus):
    families = []
    for analysis, frame in (
        ("within_subject_fc", fc_omnibus),
        ("fc_isfc_coupling", coupling_omnibus),
    ):
        rows = frame[["band", "metric", "likelihood_ratio_p"]].copy()
        rows.insert(0, "analysis", analysis)
        families.append(rows)
    corrected = pd.concat(families, ignore_index=True)
    corrected["secondary_holm_p"] = multipletests(
        corrected["likelihood_ratio_p"], method="holm"
    )[1]
    return corrected


def add_secondary_gate(contrasts, corrected, analysis):
    lookup = corrected[corrected["analysis"] == analysis].set_index("band")[
        "secondary_holm_p"
    ]
    contrasts = contrasts.copy()
    contrasts["secondary_omnibus_holm_p"] = contrasts["band"].map(lookup)
    contrasts["omnibus_gate_pass"] = contrasts["secondary_omnibus_holm_p"] < 0.05
    return contrasts


def subject_consistency(values_by_analysis, stimuli):
    emotion_indices = {
        emotion: np.flatnonzero(stimuli["emotion"].astype(str).to_numpy() == emotion)
        for emotion in EMOTIONS
    }
    rows = []
    for analysis, values in values_by_analysis.items():
        for band_index, band in enumerate(BANDS):
            subject_emotions = {
                emotion: np.nanmean(values[:, indices, band_index], axis=1)
                for emotion, indices in emotion_indices.items()
            }
            band_rows = []
            for emotion_1, emotion_2 in combinations(EMOTIONS, 2):
                difference = subject_emotions[emotion_1] - subject_emotions[emotion_2]
                difference = difference[np.isfinite(difference)]
                nonzero = difference[difference != 0]
                positive = int((nonzero > 0).sum())
                row = {
                    "analysis": analysis,
                    "band": band,
                    "emotion_1": emotion_1,
                    "emotion_2": emotion_2,
                    "contrast": f"{emotion_1}_minus_{emotion_2}",
                    "n_subjects": len(difference),
                    "mean_difference": difference.mean(),
                    "median_difference": np.median(difference),
                    "n_positive": positive,
                    "n_negative": int((nonzero < 0).sum()),
                    "sign_test_p": binomtest(
                        positive,
                        len(nonzero),
                        0.5,
                    ).pvalue,
                }
                band_rows.append(row)
            p_values = [row["sign_test_p"] for row in band_rows]
            corrected = multipletests(p_values, method="holm")[1]
            for row, p_value in zip(band_rows, corrected):
                row["sign_test_holm_p"] = p_value
            rows.extend(band_rows)
    return pd.DataFrame(rows)


def add_channel_ticks(axis, channels, boundaries, show_y):
    positions = np.arange(len(channels))
    axis.set_xticks(positions)
    axis.set_xticklabels(channels, rotation=90, fontsize=3.5)
    axis.set_yticks(positions)
    axis.set_yticklabels(channels if show_y else [], fontsize=3.5)
    axis.tick_params(length=0, pad=1)
    for boundary in boundaries:
        axis.axhline(boundary, color="black", linewidth=0.6)
        axis.axvline(boundary, color="black", linewidth=0.6)


def plot_hybrid_templates(output_path, fc_templates, isfc_templates, channels):
    ordered_channels, boundaries, _ = region_ordered_channels(channels)
    upper = np.triu(np.ones((len(channels), len(channels)), dtype=bool), k=1)
    lower = ~upper
    color_map = plt.get_cmap("coolwarm").copy()
    color_map.set_bad((0, 0, 0, 0))
    for band_index, band in enumerate(BANDS):
        fc = np.asarray([
            reordered_matrix(matrix, channels, ordered_channels)
            for matrix in fc_templates[:, band_index]
        ])
        isfc = np.asarray([
            reordered_matrix(matrix, channels, ordered_channels)
            for matrix in isfc_templates[:, band_index]
        ])
        fc_limit = np.nanmax(np.abs(fc[:, upper]))
        isfc_limit = np.nanmax(np.abs(isfc[:, lower]))
        figure, axes = plt.subplots(2, 3, figsize=(14, 9))
        figure.subplots_adjust(right=0.82)
        for emotion_index, (emotion, axis) in enumerate(zip(EMOTIONS, axes.ravel())):
            fc_image = axis.imshow(
                np.ma.masked_where(~upper, fc[emotion_index]),
                cmap=color_map,
                vmin=-fc_limit,
                vmax=fc_limit,
                interpolation="nearest",
            )
            isfc_image = axis.imshow(
                np.ma.masked_where(~lower, isfc[emotion_index]),
                cmap=color_map,
                vmin=-isfc_limit,
                vmax=isfc_limit,
                interpolation="nearest",
            )
            axis.set_title(emotion)
            add_channel_ticks(
                axis,
                ordered_channels,
                boundaries,
                show_y=emotion_index % 3 == 0,
            )
        figure.suptitle(
            f"{band}: within-subject FC (upper), ISFC (lower), ISC (diagonal)"
        )
        fc_colorbar_axis = figure.add_axes([0.84, 0.2, 0.018, 0.6])
        isfc_colorbar_axis = figure.add_axes([0.91, 0.2, 0.018, 0.6])
        figure.colorbar(
            fc_image,
            cax=fc_colorbar_axis,
            label="within-subject FC (r; upper triangle)",
        )
        figure.colorbar(
            isfc_image,
            cax=isfc_colorbar_axis,
            label="ISFC/ISC (r; lower triangle/diagonal)",
        )
        figure.savefig(
            output_path / f"hybrid_fc_isfc_{band}_channels.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)


def plot_secondary_means(output_path, means, corrected):
    figure, axes = plt.subplots(2, len(BANDS), figsize=(16, 7), sharex=True)
    for row_index, (analysis, ylabel) in enumerate((
        ("within_subject_fc", "adjusted mean |Fisher-z FC|"),
        ("fc_isfc_coupling", "adjusted FC-ISFC coupling (Fisher z)"),
    )):
        analysis_means = means[means["analysis"] == analysis]
        p_lookup = corrected[corrected["analysis"] == analysis].set_index("band")
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            rows = analysis_means[analysis_means["band"] == band].set_index(
                "emotion"
            ).reindex(EMOTIONS)
            positions = np.arange(len(EMOTIONS))
            axis.errorbar(
                positions,
                rows["adjusted_mean_z"],
                yerr=1.96 * rows["standard_error"],
                color="#252525",
                linewidth=1,
                capsize=2,
            )
            axis.scatter(
                positions,
                rows["adjusted_mean_z"],
                color=[EMOTION_COLORS[emotion] for emotion in EMOTIONS],
                zorder=3,
            )
            axis.set_title(
                f"{band}\nsecondary Holm p="
                f"{p_lookup.loc[band, 'secondary_holm_p']:.3g}"
            )
            axis.set_xticks(positions)
            axis.set_xticklabels(EMOTIONS, rotation=45, ha="right")
            if band_index == 0:
                axis.set_ylabel(ylabel)
    figure.suptitle("All-video FC and FC-ISFC coupling")
    figure.tight_layout()
    figure.savefig(
        output_path / "fc_isfc_adjusted_means.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_methods(output_path):
    (output_path / "METHODS.md").write_text(
        """# Within-subject FC and combined FC-ISFC secondary analysis

Within-subject FC used the same v2 epochs, non-overlapping 4 s log-relative-PSD
trajectories, artifact masks, bands, and full-video observation exclusions as
the primary leave-one-subject-out ISFC analysis. For each subject, video, and
band, Pearson correlations were calculated between every pair of channel power
trajectories after standardization across that subject's valid windows. Values
were Fisher-z transformed; the diagonal was excluded from FC outcomes.

The FC outcome was mean absolute off-diagonal Fisher-z FC. FC-ISFC coupling was
the Fisher-z correlation across the 1,891 absolute FC and ISFC edge magnitudes
after linearly removing electrode-distance effects from both edge vectors. Each
of these five-band outcomes used the primary crossed model:

`outcome ~ emotion + session + duration + (1|subject) +`
` (1|subject-session) + (1|video)`.

FC-ISFC coupling is the combined endpoint: it asks whether the topology of a
participant's within-subject FC resembles the topology shared across viewers,
without averaging the two matrices or treating them as independent responses.
Holm FWER correction was applied across all 10 new whole-scalp omnibus tests:
five FC and five FC-ISFC coupling tests. Regional FC models formed a separate
75-test Holm family. The established ISFC tests remained the primary analysis
and were not recorrected with these explicitly secondary tests.

Hybrid figures show within-subject FC in the upper triangle, ISFC in the lower
triangle, and same-channel ISC on the diagonal. The two triangles use separate
color scales and the hybrid matrices are descriptive only.
"""
    )


def main():
    args = parse_args()
    args.output_path.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_path / "figures"
    figure_path.mkdir(exist_ok=True)
    preprocessed_path = ROOT / "derivatives/preprocessed" / args.preprocessed_dataset
    stimuli = prepare_all_stimuli(args.ranking_file)
    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, DATASET), dtype=str)
    cache_path = args.output_path / "extracted_outcomes.npz"
    if cache_path.exists():
        print(f"Loading extracted outcomes from {cache_path}", flush=True)
        with np.load(cache_path) as cache:
            fc_scalar = cache["fc_scalar"]
            isfc_scalar = cache["isfc_scalar"]
            coupling = cache["coupling"]
            fc_regions = cache["fc_regions"]
            fc_emotion_z = cache["fc_emotion_z"]
            isfc_emotion_z = cache["isfc_emotion_z"]
        stimulus_metadata = pd.read_csv(args.output_path / "stimulus_metadata.csv")
        exclusions = pd.read_csv(args.output_path / "excluded_subject_stimuli.csv")
    else:
        print("Extracting matched within-subject FC and leave-one-out ISFC", flush=True)
        isfc, stimulus_metadata, exclusions, fc = load_subject_stimulus_matrices(
            preprocessed_path,
            stimuli,
            subjects,
            include_within_subject=True,
        )
        fc_z = np.arctanh(np.clip(np.moveaxis(fc, 1, 0), -0.999999, 0.999999))
        isfc_z = np.arctanh(
            np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999)
        )
        fc_scalar, _ = cross_channel_absolute_values(
            fc_z,
            "within_subject_mean_abs_z",
        )
        isfc_scalar, _ = cross_channel_absolute_values(
            isfc_z,
            "cross_channel_mean_abs_z",
        )
        coupling = fc_isfc_magnitude_coupling(
            fc_z,
            isfc_z,
            channel_pair_distances(channels),
        )
        fc_regions, _ = regional_values(fc_z, channels)
        _, fc_emotion_z = average_stimuli_by_emotion(fc, stimuli)
        _, isfc_emotion_z = average_stimuli_by_emotion(isfc, stimuli)
        stimulus_metadata.to_csv(
            args.output_path / "stimulus_metadata.csv", index=False
        )
        exclusions.to_csv(
            args.output_path / "excluded_subject_stimuli.csv", index=False
        )
        np.savez_compressed(
            cache_path,
            fc_scalar=fc_scalar,
            isfc_scalar=isfc_scalar,
            coupling=coupling,
            fc_regions=fc_regions,
            fc_emotion_z=fc_emotion_z,
            isfc_emotion_z=isfc_emotion_z,
        )
        del fc, isfc, fc_z, isfc_z
        print(f"Cached extracted outcomes in {cache_path}", flush=True)
    fc_metadata = [
        {"band": band, "metric": "within_subject_mean_abs_z"}
        for band in BANDS
    ]
    coupling_metadata = [
        {"band": band, "metric": "fc_isfc_magnitude_coupling_z"}
        for band in BANDS
    ]
    region_metadata = []
    for band in BANDS:
        for first_index, first in enumerate(REGIONS):
            for second in list(REGIONS)[first_index:]:
                region_metadata.append({
                    "band": band,
                    "region_1": first,
                    "region_2": second,
                })
    base_table = observation_table(subjects, stimuli, stimulus_metadata)

    fc_omnibus, fc_means, fc_posthoc = fit_family(
        base_table,
        fc_scalar,
        fc_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "within-subject FC",
    )
    coupling_omnibus, coupling_means, coupling_posthoc = fit_family(
        base_table,
        coupling,
        coupling_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "FC-ISFC coupling",
    )
    corrected = apply_secondary_correction(
        fc_omnibus,
        coupling_omnibus,
    )
    fc_posthoc = add_secondary_gate(
        fc_posthoc,
        corrected,
        "within_subject_fc",
    )
    coupling_posthoc = add_secondary_gate(
        coupling_posthoc,
        corrected,
        "fc_isfc_coupling",
    )
    fc_region_omnibus, fc_region_means, fc_region_posthoc = fit_family(
        base_table,
        fc_regions,
        region_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "within-subject FC regions",
    )

    for frame, analysis in (
        (fc_means, "within_subject_fc"),
        (coupling_means, "fc_isfc_coupling"),
    ):
        frame.insert(0, "analysis", analysis)
    consistency = subject_consistency(
        {
            "within_subject_fc": fc_scalar,
            "isfc": isfc_scalar,
            "fc_isfc_coupling": coupling,
        },
        stimuli,
    )

    long_outcome_table(base_table, fc_scalar, fc_metadata).to_csv(
        args.output_path / "subject_stimulus_fc_scalar.csv", index=False
    )
    long_outcome_table(base_table, coupling, coupling_metadata).to_csv(
        args.output_path / "subject_stimulus_fc_isfc_coupling.csv", index=False
    )
    long_outcome_table(base_table, fc_regions, region_metadata).to_csv(
        args.output_path / "subject_stimulus_fc_regions.csv", index=False
    )
    fc_omnibus.to_csv(args.output_path / "fc_scalar_omnibus.csv", index=False)
    fc_means.to_csv(args.output_path / "fc_scalar_adjusted_means.csv", index=False)
    fc_posthoc.to_csv(args.output_path / "fc_scalar_posthoc.csv", index=False)
    coupling_omnibus.to_csv(
        args.output_path / "fc_isfc_coupling_omnibus.csv", index=False
    )
    coupling_means.to_csv(
        args.output_path / "fc_isfc_coupling_adjusted_means.csv", index=False
    )
    coupling_posthoc.to_csv(
        args.output_path / "fc_isfc_coupling_posthoc.csv", index=False
    )
    corrected.to_csv(args.output_path / "secondary_omnibus_correction.csv", index=False)
    fc_region_omnibus.to_csv(args.output_path / "fc_region_omnibus.csv", index=False)
    fc_region_means.to_csv(args.output_path / "fc_region_adjusted_means.csv", index=False)
    fc_region_posthoc.to_csv(args.output_path / "fc_region_posthoc.csv", index=False)
    consistency.to_csv(args.output_path / "subject_contrast_consistency.csv", index=False)

    fc_templates = np.tanh(fc_emotion_z.mean(axis=0))
    isfc_templates = np.tanh(isfc_emotion_z.mean(axis=0))
    plot_hybrid_templates(
        figure_path,
        fc_templates,
        isfc_templates,
        channels,
    )
    plot_secondary_means(
        figure_path,
        pd.concat([fc_means, coupling_means], ignore_index=True),
        corrected,
    )
    plot_region_omnibus(
        figure_path,
        fc_region_omnibus,
        filename="fc_region_omnibus.png",
        title="Within-subject FC regional emotion tests",
    )
    plot_posthoc(figure_path, fc_posthoc, "fc_scalar", ["band", "metric"])
    plot_posthoc(
        figure_path,
        coupling_posthoc,
        "fc_isfc_coupling",
        ["band", "metric"],
    )
    write_methods(args.output_path)
    print(f"Saved FC+ISFC analysis to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
