import argparse
import os
from pathlib import Path
import sys
import warnings


os.environ["DATASET"] = "SEED_IV"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order
from seed_iv.analyze_replication import (
    EMOTIONS,
    FORMULA,
    REDUCED_FORMULA,
    observation_table,
    stimulus_table,
)
from seed_vii.analyze_all_video_mixed_effects import fit_family
from seed_vii.analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
)


ROI_CHANNELS = ["FC1", "FCZ", "FC2", "C1", "CZ", "C2"]
EQUAL_DURATION_WINDOWS = 13
EQUAL_DURATION_FORMULA = (
    "value ~ C(emotion, Treatment(reference='sad')) + C(session_id)"
)
EQUAL_DURATION_REDUCED_FORMULA = "value ~ C(session_id)"
DEFAULT_PREPROCESSED_PATH = ROOT / "derivatives/preprocessed/SEED_IV_v2"
DEFAULT_OUTPUT_PATH = (
    ROOT
    / "derivatives/connectivity/SEED_IV"
    / "central_roi_replication_preproc_v2"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test the SEED-VII central beta |ISFC| ROI in SEED-IV."
    )
    parser.add_argument(
        "--preprocessed-path",
        type=Path,
        default=DEFAULT_PREPROCESSED_PATH,
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def roi_values(matrices, channels):
    z = np.moveaxis(
        np.arctanh(np.clip(matrices, -0.999999, 0.999999)),
        1,
        0,
    )
    beta = np.abs(z[:, :, list(BANDS).index("beta")]).copy()
    diagonal = np.arange(len(channels))
    beta[..., diagonal, diagonal] = np.nan
    roi_indices = [list(channels).index(channel) for channel in ROI_CHANNELS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(
            np.nanmean(beta[..., roi_indices, :], axis=-1),
            axis=-1,
        )[..., None]


def self_check():
    matrices = np.zeros((1, 1, len(BANDS), 6, 6), dtype=np.float32)
    matrices[:, :, list(BANDS).index("beta")] = np.tanh(0.2)
    np.testing.assert_allclose(
        roi_values(matrices, np.asarray(ROI_CHANNELS))[0, 0, 0],
        0.2,
        atol=1e-6,
    )


def extract_variant(
    preprocessed_path,
    stimuli,
    subjects,
    channels,
    n_windows=None,
    require_clean_roi=False,
):
    matrices, metadata, exclusions = load_subject_stimulus_matrices(
        preprocessed_path,
        stimuli,
        subjects,
        n_windows=n_windows,
        required_clean_channels=ROI_CHANNELS if require_clean_roi else None,
    )
    return roi_values(matrices, channels), metadata, exclusions


def fear_minus_sad(posthoc):
    row = posthoc[
        (posthoc["emotion_1"] == "sad")
        & (posthoc["emotion_2"] == "fear")
    ].iloc[0]
    return {
        "estimate_z": -row["estimate_z"],
        "standard_error": row["standard_error"],
        "ci_95_low_z": -row["ci_95_high_z"],
        "ci_95_high_z": -row["ci_95_low_z"],
        "z_value": -row["z_value"],
        "targeted_p": row["p_value"],
        "three_contrast_holm_p": row["holm_p"],
    }


def fit_variant(name, values, metadata, subjects, stimuli, equal_duration):
    base = observation_table(subjects, stimuli, metadata)
    formula = EQUAL_DURATION_FORMULA if equal_duration else FORMULA
    reduced = (
        EQUAL_DURATION_REDUCED_FORMULA
        if equal_duration
        else REDUCED_FORMULA
    )
    omnibus, means, posthoc = fit_family(
        base,
        values,
        [{"band": "beta", "metric": "locked_central_roi_mean_abs_z"}],
        formula,
        reduced,
        name,
        EMOTIONS,
    )
    result = {
        "variant": name,
        "n_observations": omnibus.iloc[0]["n_observations"],
        "n_subjects": omnibus.iloc[0]["n_subjects"],
        "n_stimuli": omnibus.iloc[0]["n_stimuli"],
        "omnibus_likelihood_ratio_chi2": omnibus.iloc[0][
            "likelihood_ratio_chi2"
        ],
        "omnibus_p": omnibus.iloc[0]["likelihood_ratio_p"],
        "converged": omnibus.iloc[0]["converged"],
        "reduced_converged": omnibus.iloc[0]["reduced_converged"],
        **fear_minus_sad(posthoc),
    }
    means.insert(0, "variant", name)
    posthoc.insert(0, "variant", name)
    return result, means, posthoc


def plot_results(output_path, summary):
    labels = {
        "full_clips": "Full clips",
        "full_matched_to_center_52s": (
            "Full clips\n50 videos + common observations"
        ),
        "center_52s": "Centered 52 s\n50 eligible videos",
        "roi_clean_full_clips": "Full clips\nROI-clean references",
        "roi_clean_full_matched_to_center_52s": (
            "Full clips\nROI-clean + common observations"
        ),
        "roi_clean_center_52s": (
            "Centered 52 s\nROI-clean + 50 eligible videos"
        ),
    }
    rows = summary.set_index("variant").loc[list(labels)]
    positions = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.errorbar(
        rows["estimate_z"],
        positions,
        xerr=np.vstack([
            rows["estimate_z"] - rows["ci_95_low_z"],
            rows["ci_95_high_z"] - rows["estimate_z"],
        ]),
        fmt="o",
        color="#4575b4",
        capsize=3,
    )
    axis.axvline(0, color="#969696", linewidth=1)
    axis.set_yticks(positions)
    axis.set_yticklabels([labels[name] for name in rows.index])
    axis.invert_yaxis()
    axis.set_xlabel(
        "fear − sadness: adjusted beta mean |Fisher-z ISFC|, 95% CI"
    )
    axis.set_title(
        "SEED-IV test of the SEED-VII central ROI\n"
        "FC1, FCz, FC2, C1, Cz, C2; targeted p / three-pair Holm p"
    )
    for position, row in zip(positions, rows.itertuples()):
        axis.text(
            0.99,
            position,
            f"p={row.targeted_p:.3g} / "
            f"{row.three_contrast_holm_p:.3g}; "
            f"n={int(row.n_observations)}",
            ha="right",
            va="bottom",
            fontsize=8,
            transform=axis.get_yaxis_transform(),
        )
    figure.tight_layout()
    figure.savefig(
        output_path / "central_roi_fear_vs_sad_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_report(output_path, summary, clean_exclusions, short_videos):
    rows = summary.set_index("variant")
    full = rows.loc["full_clips"]
    center = rows.loc["center_52s"]
    clean = rows.loc["roi_clean_full_clips"]
    clean_common = rows.loc[
        "roi_clean_full_matched_to_center_52s"
    ]
    clean_center = rows.loc["roi_clean_center_52s"]
    n_clean_sessions = clean_exclusions[
        clean_exclusions["reason"] == "required_roi_channel_interpolated"
    ][["subject_id", "source_cnt"]].drop_duplicates().shape[0]
    text = f"""# SEED-IV central-ROI replication diagnostic

## Method

The region of interest was locked from the independent SEED-VII descriptive
fear-minus-sadness beta-|ISFC| topography before testing SEED-IV. It comprised
FC1, FCz, FC2, C1, Cz, and C2. For each participant-video observation, absolute
Fisher-z beta ISFC was averaged across the 61 off-diagonal connections incident
on each ROI electrode and then across the six electrodes. This is the same node
strength quantity displayed in the topographic figure.

Full-clip models used `ROI ~ emotion + session + video duration + (1|participant)
+ (1|participant-session) + (1|video)`. Centered-52-second models used 13
non-overlapping four-second windows and omitted duration because it was fixed.
Four videos with fewer than 13 complete windows were ineligible, leaving
{54 - len(short_videos)} videos. Their common-observation full-clip models used
the same videos and only participant-video observations available in both the
full-clip and 52-second calculations.
The targeted test was fear minus sadness within the three-emotion model.

For the interpolation-aware sensitivity, any participant-session with at least
one interpolated ROI electrode was removed before leave-one-out ISFC was
recomputed. Therefore, excluded participants contributed neither a target nor
part of another participant's reference signal. This removed
{n_clean_sessions} participant-sessions.

## Results

The standard full-clip ROI estimate was {full.estimate_z:.4f} Fisher-z units
(95% CI [{full.ci_95_low_z:.4f}, {full.ci_95_high_z:.4f}], targeted
p={full.targeted_p:.4g}; n={int(full.n_observations)} observations).

The centered-52-second estimate was {center.estimate_z:.4f}
(95% CI [{center.ci_95_low_z:.4f}, {center.ci_95_high_z:.4f}],
p={center.targeted_p:.4g}; n={int(center.n_observations)}). After excluding
participant-sessions with reconstructed ROI electrodes, the full-clip estimate
was {clean.estimate_z:.4f} (95% CI [{clean.ci_95_low_z:.4f},
{clean.ci_95_high_z:.4f}], p={clean.targeted_p:.4g};
n={int(clean.n_observations)} observations from {int(clean.n_subjects)}
participants), and the centered-52-second estimate was
{clean_center.estimate_z:.4f} (95% CI [{clean_center.ci_95_low_z:.4f},
{clean_center.ci_95_high_z:.4f}], p={clean_center.targeted_p:.4g};
n={int(clean_center.n_observations)}).

The interpolation-clean full-clip result passed the three-emotion omnibus
test (p={clean.omnibus_p:.4g}) and Holm correction across the three emotion
pairs (p={clean.three_contrast_holm_p:.4g}). Its common-observation version
was similar (estimate={clean_common.estimate_z:.4f}, targeted
p={clean_common.targeted_p:.4g}, three-pair Holm
p={clean_common.three_contrast_holm_p:.4g}). Neither survived the deliberately
conservative Holm correction across all six overlapping sensitivity variants
(p={clean.six_variant_holm_p:.4g} and
{clean_common.six_variant_holm_p:.4g}, respectively).

Therefore, interpolation appears to explain part of the visual central deficit,
but the centered-52-second result does not support a robust spatial replication.

The ROI was selected independently in SEED-VII, but this diagnostic was not
preregistered. The targeted p-value addresses the locked fear-sadness contrast;
the table also reports Holm correction across all three emotion contrasts and
a conservative Holm correction across the six overlapping sensitivity models.
"""
    (output_path / "RESULTS.md").write_text(text)


def main():
    args = parse_args()
    self_check()
    args.output_path.mkdir(parents=True, exist_ok=True)
    stimuli = stimulus_table()
    source_metadata = pd.read_csv(args.preprocessed_path / "metadata.csv")
    subjects = np.sort(source_metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, "SEED_IV"), dtype=str)
    assert set(ROI_CHANNELS) <= set(channels)
    minimum_windows = source_metadata.groupby("stimulus_id")[
        "n_artifact_windows"
    ].min()
    eligible_ids = minimum_windows[
        minimum_windows >= EQUAL_DURATION_WINDOWS
    ].index
    center_stimuli = stimuli[
        stimuli["stimulus_id"].isin(eligible_ids)
    ].copy()
    short_videos = stimuli[
        ~stimuli["stimulus_id"].isin(eligible_ids)
    ].copy()
    short_videos["complete_4s_windows"] = short_videos["stimulus_id"].map(
        minimum_windows
    )
    assert len(center_stimuli) == 50 and len(short_videos) == 4

    variants = {}
    exclusions = []
    for clean in (False, True):
        prefix = "roi_clean_" if clean else ""
        full, full_metadata, full_exclusions = extract_variant(
            args.preprocessed_path,
            stimuli,
            subjects,
            channels,
            require_clean_roi=clean,
        )
        center, center_metadata, center_exclusions = extract_variant(
            args.preprocessed_path,
            center_stimuli,
            subjects,
            channels,
            n_windows=EQUAL_DURATION_WINDOWS,
            require_clean_roi=clean,
        )
        retained = np.isfinite(center[..., 0])
        full_indices = np.flatnonzero(
            stimuli["stimulus_id"].isin(center_stimuli["stimulus_id"])
        )
        variants[prefix + "full_clips"] = (
            full,
            full_metadata,
            stimuli,
            False,
        )
        variants[prefix + "full_matched_to_center_52s"] = (
            np.where(retained[..., None], full[:, full_indices], np.nan),
            full_metadata,
            center_stimuli,
            False,
        )
        variants[prefix + "center_52s"] = (
            center,
            center_metadata,
            center_stimuli,
            True,
        )
        for frame, segment in (
            (full_exclusions, "full_clips"),
            (center_exclusions, "center_52s"),
        ):
            frame = frame.copy()
            frame.insert(
                0,
                "interpolation_policy",
                "roi_clean" if clean else "standard",
            )
            frame.insert(1, "segment", segment)
            exclusions.append(frame)

    results = []
    means = []
    posthoc = []
    for name, (
        values,
        metadata,
        variant_stimuli,
        equal_duration,
    ) in variants.items():
        result, variant_means, variant_posthoc = fit_variant(
            name,
            values,
            metadata,
            subjects,
            variant_stimuli,
            equal_duration,
        )
        results.append(result)
        means.append(variant_means)
        posthoc.append(variant_posthoc)

    summary = pd.DataFrame(results)
    summary["six_variant_holm_p"] = multipletests(
        summary["targeted_p"], method="holm"
    )[1]
    all_exclusions = pd.concat(exclusions, ignore_index=True)
    summary.to_csv(
        args.output_path / "central_roi_model_summary.csv", index=False
    )
    pd.concat(means, ignore_index=True).to_csv(
        args.output_path / "central_roi_adjusted_means.csv", index=False
    )
    pd.concat(posthoc, ignore_index=True).to_csv(
        args.output_path / "central_roi_posthoc.csv", index=False
    )
    all_exclusions.to_csv(
        args.output_path / "central_roi_exclusions.csv", index=False
    )
    short_videos.to_csv(
        args.output_path / "videos_shorter_than_52s.csv", index=False
    )
    plot_results(args.output_path, summary)
    write_report(
        args.output_path,
        summary,
        all_exclusions,
        short_videos,
    )


if __name__ == "__main__":
    main()
