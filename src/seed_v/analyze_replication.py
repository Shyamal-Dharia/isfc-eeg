import argparse
import os
from pathlib import Path
import sys


os.environ["DATASET"] = "SEED-V"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order
from seed_vii.analyze_all_video_mixed_effects import fit_family, long_outcome_table, plot_posthoc
from seed_vii.analyze_fc_isfc_joint import (
    add_secondary_gate,
    apply_secondary_correction,
    channel_pair_distances,
    cross_channel_absolute_values,
    fc_isfc_magnitude_coupling,
)
from seed_vii.analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
    max_f_permutation,
    plot_channel_templates,
    scalar_values,
)


EMOTIONS = ["disgust", "fear", "sad", "happy"]
NEUTRAL_INCLUSIVE_EMOTIONS = EMOTIONS + ["neutral"]
COLORS = {
    "disgust": "#762a83",
    "fear": "#4575b4",
    "sad": "#636363",
    "happy": "#1a9850",
    "neutral": "#fdae61",
}
LABELS = {
    1: [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
    2: [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
    3: [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
}
LABEL_TO_EMOTION = {0: "disgust", 1: "fear", 2: "sad", 3: "neutral", 4: "happy"}
FULL_FORMULA = (
    "value ~ C(emotion, Treatment(reference='disgust'))"
    " + C(session_id) + duration_z"
)
FULL_REDUCED_FORMULA = "value ~ C(session_id) + duration_z"
EQUAL_DURATION_FORMULA = (
    "value ~ C(emotion, Treatment(reference='disgust')) + C(session_id)"
)
EQUAL_DURATION_REDUCED_FORMULA = "value ~ C(session_id)"
DEFAULT_PREPROCESSED_PATH = Path(
    "/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed/SEED_V_v2"
)
DEFAULT_OUTPUT_PATH = (
    Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity")
    / "SEED_V/all_video_replication_preproc_v2"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Locked SEED-V fear-versus-disgust connectivity replication."
    )
    parser.add_argument("--preprocessed-path", type=Path, default=DEFAULT_PREPROCESSED_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--permutations", type=int, default=10000)
    return parser.parse_args()


def stimulus_table(include_neutral=False):
    emotions = NEUTRAL_INCLUSIVE_EMOTIONS if include_neutral else EMOTIONS
    rows = []
    ranks = {emotion: 0 for emotion in emotions}
    for session_id, labels in LABELS.items():
        for trial_order, label in enumerate(labels, start=1):
            emotion = LABEL_TO_EMOTION[label]
            if emotion not in emotions:
                continue
            ranks[emotion] += 1
            rows.append({
                "stimulus_id": (session_id - 1) * 15 + trial_order,
                "session_id": session_id,
                "trial_order": trial_order,
                "emotion": emotion,
                "emotion_rank": ranks[emotion],
                "reliable_high_segment_fraction": np.nan,
            })
    table = pd.DataFrame(rows)
    assert table["emotion"].value_counts().to_dict() == {
        emotion: 9 for emotion in emotions
    }
    return table


def observation_table(subjects, stimuli, stimulus_metadata):
    stimulus = stimuli.merge(
        stimulus_metadata[["stimulus_id", "n_subjects", "n_4s_windows"]],
        on="stimulus_id",
        validate="one_to_one",
    )
    n_stimuli = len(stimulus)
    table = pd.DataFrame({
        "subject_id": np.repeat(subjects, n_stimuli),
        "stimulus_id": np.tile(stimulus["stimulus_id"], len(subjects)),
        "session_id": np.tile(stimulus["session_id"], len(subjects)),
        "emotion": np.tile(stimulus["emotion"], len(subjects)),
        "n_4s_windows": np.tile(stimulus["n_4s_windows"], len(subjects)),
    })
    table["subject_session"] = (
        table["subject_id"].astype(str) + "_" + table["session_id"].astype(str)
    )
    standard_deviation = table["n_4s_windows"].std()
    table["duration_z"] = (
        (table["n_4s_windows"] - table["n_4s_windows"].mean()) / standard_deviation
        if standard_deviation > 0
        else 0.0
    )
    table["all_observations"] = 1
    return table


def average_by_emotion(stimulus_z, stimuli):
    return np.moveaxis(
        np.asarray([
            np.nanmean(
                stimulus_z[stimuli["emotion"].to_numpy() == emotion],
                axis=0,
            )
            for emotion in EMOTIONS
        ]),
        1,
        0,
    )


def scalar_metadata():
    return [
        {"band": band, "metric": metric}
        for band in BANDS
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z")
    ]


def extract_full(preprocessed_path, stimuli, subjects, channels, output_path):
    cache_path = output_path / "full_extracted_outcomes.npz"
    metadata_path = output_path / "full_stimulus_metadata.csv"
    exclusions_path = output_path / "full_excluded_subject_stimuli.csv"
    if cache_path.exists():
        with np.load(cache_path) as cache:
            return (
                cache["isfc_scalar"],
                cache["fc_scalar"],
                cache["coupling"],
                cache["emotion_z"],
                pd.read_csv(metadata_path),
                pd.DataFrame(),
            )

    isfc, stimulus_metadata, exclusions, fc = load_subject_stimulus_matrices(
        preprocessed_path,
        stimuli,
        subjects,
        include_within_subject=True,
    )
    isfc_z = np.arctanh(np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999))
    fc_z = np.arctanh(np.clip(np.moveaxis(fc, 1, 0), -0.999999, 0.999999))
    isfc_scalar, _ = scalar_values(isfc_z)
    fc_scalar, _ = cross_channel_absolute_values(fc_z, "within_subject_mean_abs_z")
    coupling = fc_isfc_magnitude_coupling(
        fc_z,
        isfc_z,
        channel_pair_distances(channels),
    )
    emotion_z = average_by_emotion(np.moveaxis(isfc_z, 0, 1), stimuli)
    stimulus_metadata.to_csv(metadata_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    np.savez_compressed(
        cache_path,
        isfc_scalar=isfc_scalar,
        fc_scalar=fc_scalar,
        coupling=coupling,
        emotion_z=emotion_z,
    )
    return isfc_scalar, fc_scalar, coupling, emotion_z, stimulus_metadata, exclusions


def extract_centered52(preprocessed_path, stimuli, subjects, output_path):
    cache_path = output_path / "centered52_extracted_outcomes.npz"
    metadata_path = output_path / "centered52_stimulus_metadata.csv"
    exclusions_path = output_path / "centered52_excluded_subject_stimuli.csv"
    if cache_path.exists():
        with np.load(cache_path) as cache:
            return (
                cache["isfc_scalar"],
                pd.read_csv(metadata_path),
                pd.DataFrame(),
            )

    isfc, stimulus_metadata, exclusions = load_subject_stimulus_matrices(
        preprocessed_path,
        stimuli,
        subjects,
        n_windows=13,
    )
    isfc_z = np.arctanh(np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999))
    isfc_scalar, _ = scalar_values(isfc_z)
    stimulus_metadata.to_csv(metadata_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    np.savez_compressed(cache_path, isfc_scalar=isfc_scalar)
    return isfc_scalar, stimulus_metadata, exclusions


def extract_neutral_inclusive(preprocessed_path, stimuli, subjects, output_path):
    cache_path = output_path / "neutral_inclusive_extracted_outcomes.npz"
    metadata_path = output_path / "neutral_inclusive_stimulus_metadata.csv"
    exclusions_path = output_path / "neutral_inclusive_excluded_subject_stimuli.csv"
    if cache_path.exists():
        with np.load(cache_path) as cache:
            return cache["isfc_scalar"], pd.read_csv(metadata_path), pd.DataFrame()

    isfc, stimulus_metadata, exclusions = load_subject_stimulus_matrices(
        preprocessed_path,
        stimuli,
        subjects,
    )
    isfc_z = np.arctanh(np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999))
    isfc_scalar, _ = scalar_values(isfc_z)
    stimulus_metadata.to_csv(metadata_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    np.savez_compressed(cache_path, isfc_scalar=isfc_scalar)
    return isfc_scalar, stimulus_metadata, exclusions


def fear_disgust_contrast(posthoc, analysis, n_observations, pairwise_family_size):
    row = posthoc[
        (posthoc["band"] == "beta")
        & (posthoc["metric"] == "cross_channel_mean_abs_z")
        & (posthoc["emotion_1"] == "disgust")
        & (posthoc["emotion_2"] == "fear")
    ].iloc[0]
    return {
        "analysis": analysis,
        "n_observations": n_observations,
        "contrast": "fear_minus_disgust",
        "band": "beta",
        "metric": "cross_channel_mean_abs_z",
        "estimate_z": -row["estimate_z"],
        "standard_error": row["standard_error"],
        "ci_95_low_z": -row["ci_95_high_z"],
        "ci_95_high_z": -row["ci_95_low_z"],
        "z_value": -row["z_value"],
        "targeted_two_sided_p": row["p_value"],
        "pairwise_family_size": pairwise_family_size,
        "pairwise_holm_p": row["holm_p"],
        "ten_outcome_omnibus_holm_p": row["omnibus_holm_p"],
    }


def fit_isfc_analysis(
    base,
    values,
    formula,
    reduced_formula,
    label,
    emotions=EMOTIONS,
):
    omnibus, means, posthoc = fit_family(
        base,
        values,
        scalar_metadata(),
        formula,
        reduced_formula,
        label,
        emotions,
    )
    beta = omnibus[
        (omnibus["band"] == "beta")
        & (omnibus["metric"] == "cross_channel_mean_abs_z")
    ].iloc[0]
    pairwise_family_size = len(emotions) * (len(emotions) - 1) // 2
    contrast = fear_disgust_contrast(
        posthoc,
        label,
        int(beta["n_observations"]),
        pairwise_family_size,
    )
    return omnibus, means, posthoc, contrast


def mask_recordings(values, subjects, stimuli, recordings):
    masked = values.copy()
    subject_index = {subject: index for index, subject in enumerate(subjects)}
    for subject_id, session_id in recordings:
        stimulus_mask = stimuli["session_id"].to_numpy() == session_id
        masked[subject_index[subject_id], stimulus_mask] = np.nan
    return masked


def fit_recording_qc_sensitivities(
    metadata,
    subjects,
    stimuli,
    base,
    full_isfc,
):
    recordings = metadata.groupby(["subject_id", "session_id"]).first()
    high_interpolation = set(
        recordings[recordings["n_bad_channels_interpolated"] > 6].index
    )
    adaptive_ica = set(
        recordings[recordings["ica_variance_threshold"] > 0.99].index
    )
    definitions = [
        (
            "exclude recordings with >6/62 interpolated channels",
            high_interpolation,
        ),
        (
            "exclude >6/62 interpolated or adaptive-ICA recordings",
            high_interpolation | adaptive_ica,
        ),
    ]
    results = []
    for label, excluded in definitions:
        fitted = fit_isfc_analysis(
            base,
            mask_recordings(full_isfc, subjects, stimuli, excluded),
            FULL_FORMULA,
            FULL_REDUCED_FORMULA,
            label,
        )
        results.append((label, excluded, fitted))
    return results


def plot_isfc_means(output_path, means, omnibus, emotions, title, filename):
    figure, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    metrics = ["same_channel_mean_z", "cross_channel_mean_abs_z"]
    ylabels = ["adjusted mean Fisher z", "adjusted mean |Fisher z|"]
    for row_index, (metric, ylabel) in enumerate(zip(metrics, ylabels)):
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            rows = means[(means["band"] == band) & (means["metric"] == metric)].set_index("emotion").reindex(emotions)
            p_value = omnibus[(omnibus["band"] == band) & (omnibus["metric"] == metric)]["holm_p"].iloc[0]
            positions = np.arange(len(emotions))
            axis.errorbar(positions, rows["adjusted_mean_z"], yerr=1.96 * rows["standard_error"], color="#303030", capsize=2)
            axis.scatter(positions, rows["adjusted_mean_z"], color=[COLORS[emotion] for emotion in emotions], zorder=3)
            axis.set_title(f"{band}\nHolm p={p_value:.3g}")
            axis.set_xticks(positions)
            axis.set_xticklabels(emotions, rotation=35, ha="right")
            if band_index == 0:
                axis.set_ylabel(ylabel)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path / f"figures/{filename}", dpi=300)
    plt.close(figure)


def plot_locked_contrast(output_path, contrasts):
    rows = contrasts.set_index("analysis").loc[
        ["full clips", "full clips; full-QC intersect 52s-QC", "centered 52 s"]
    ]
    figure, axis = plt.subplots(figsize=(9, 3.4))
    positions = np.arange(len(rows))[::-1]
    axis.errorbar(
        rows["estimate_z"],
        positions,
        xerr=np.vstack((rows["estimate_z"] - rows["ci_95_low_z"], rows["ci_95_high_z"] - rows["estimate_z"])),
        fmt="o",
        color=COLORS["fear"],
        capsize=4,
    )
    axis.axvline(0, color="#969696", linewidth=1)
    axis.set_yticks(positions)
    axis.set_yticklabels([
        f"{name} (n={int(n)})"
        for name, n in zip(rows.index, rows["n_observations"])
    ])
    axis.set_xlabel("adjusted fear − disgust beta mean |Fisher-z ISFC|, 95% CI")
    labels = [f"p={p:.3g}" for p in rows["targeted_two_sided_p"]]
    for x, y, label in zip(rows["ci_95_high_z"], positions, labels):
        axis.text(x, y, f"  {label}", va="center")
    axis.set_title("SEED-V locked contrast and duration/exclusion robustness")
    figure.tight_layout()
    figure.savefig(output_path / "figures/locked_beta_fear_vs_disgust_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_beta_topomaps(output_path, emotion_z, channels, contrast):
    beta_index = list(BANDS).index("beta")
    beta = np.abs(emotion_z[:, :, beta_index]).copy()
    diagonal = np.arange(len(channels))
    beta[..., diagonal, diagonal] = np.nan
    strength = np.nanmean(beta, axis=-1)
    disgust = strength[:, EMOTIONS.index("disgust")].mean(axis=0)
    fear = strength[:, EMOTIONS.index("fear")].mean(axis=0)
    difference = fear - disgust
    info = mne.create_info(list(channels), 1.0, "eeg")
    info.set_montage(mne.channels.read_custom_montage(ROOT / "data/SEED_VII/src/channel_62_pos.locs"))
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    limits = (min(disgust.min(), fear.min()), max(disgust.max(), fear.max()))
    for axis, values, title in zip(axes[:2], [fear, disgust], ["Fear", "Disgust"]):
        mean_image, _ = mne.viz.plot_topomap(values, info, axes=axis, show=False, cmap="magma", vlim=limits, contours=6, sensors="k.")
        axis.set_title(title)
    limit = np.max(np.abs(difference))
    difference_image, _ = mne.viz.plot_topomap(difference, info, axes=axes[2], show=False, cmap="RdBu_r", vlim=(-limit, limit), contours=6, sensors="k.")
    axes[2].set_title("Fear − disgust")
    figure.colorbar(mean_image, ax=axes[:2], label="mean |Fisher z|", shrink=0.8)
    figure.colorbar(difference_image, ax=axes[2], label="difference", shrink=0.8)
    figure.suptitle(
        "SEED-V beta |ISFC| node strength "
        f"(descriptive; whole-scalp fear−disgust p={contrast['targeted_two_sided_p']:.3g})"
    )
    figure.text(0.5, 0.01, "No electrode-wise inference", ha="center")
    figure.savefig(output_path / "figures/beta_isfc_node_strength_topomaps.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_gamma_topomaps(output_path, emotion_z, channels, omnibus_holm_p):
    gamma_index = list(BANDS).index("gamma")
    gamma = np.abs(emotion_z[:, :, gamma_index]).copy()
    diagonal = np.arange(len(channels))
    gamma[..., diagonal, diagonal] = np.nan
    strength = np.nanmean(gamma, axis=-1).mean(axis=0)
    info = mne.create_info(list(channels), 1.0, "eeg")
    info.set_montage(
        mne.channels.read_custom_montage(
            ROOT / "data/SEED_VII/src/channel_62_pos.locs"
        )
    )
    figure, axes = plt.subplots(1, len(EMOTIONS), figsize=(13, 3.5))
    limits = (strength.min(), strength.max())
    for axis, values, emotion in zip(axes, strength, EMOTIONS):
        image, _ = mne.viz.plot_topomap(
            values,
            info,
            axes=axis,
            show=False,
            cmap="magma",
            vlim=limits,
            contours=6,
            sensors="k.",
        )
        axis.set_title(emotion.capitalize())
    figure.colorbar(
        image,
        ax=axes,
        label="mean |Fisher z|",
        shrink=0.8,
    )
    figure.suptitle(
        "SEED-V full-clip gamma |ISFC| node strength "
        f"(descriptive; whole-scalp omnibus Holm p={omnibus_holm_p:.3g})"
    )
    figure.text(0.5, 0.01, "No electrode-wise inference", ha="center")
    figure.savefig(
        output_path / "figures/gamma_isfc_node_strength_topomaps.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_fixed_all9(output_path, omnibus):
    metric_labels = {"same_channel_mean_z": "ISC", "cross_channel_mean_abs_z": "|ISFC|"}
    rows = omnibus.set_index(["band", "metric"])
    outcomes = [(band, metric) for band in BANDS for metric in metric_labels]
    values = np.asarray([rows.loc[outcome, "partial_eta_squared"] for outcome in outcomes])[None]
    corrected = np.asarray([rows.loc[outcome, "max_f_fwer_p"] for outcome in outcomes])
    figure, axis = plt.subplots(figsize=(14, 2.8))
    image = axis.imshow(values, cmap="viridis", vmin=0, vmax=values.max())
    axis.set_xticks(range(len(outcomes)))
    axis.set_xticklabels([f"{band}\n{metric_labels[metric]}" for band, metric in outcomes])
    axis.set_yticks([0])
    axis.set_yticklabels(["all 9 per emotion\n(observed clips)"])
    for index, p_value in enumerate(corrected):
        if p_value < 0.05:
            axis.text(index, 0, "*", ha="center", va="center")
    axis.set_title(
        "SEED-V fixed-stimulus sensitivity: clips averaged within participant and emotion\n"
        "* max-F FWER p < .05 across 10 outcomes; clip-to-clip variance is not modeled"
    )
    figure.colorbar(image, ax=axis, label="partial eta squared", shrink=0.8)
    figure.tight_layout()
    figure.savefig(output_path / "figures/stimulus_set_scalar_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_secondary_means(output_path, fc_means, coupling_means, corrected):
    figure, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    for row_index, (analysis, means, ylabel) in enumerate((
        ("within_subject_fc", fc_means, "adjusted mean |Fisher-z FC|"),
        ("fc_isfc_coupling", coupling_means, "adjusted FC–ISFC edge-pattern coupling z"),
    )):
        p_values = corrected[corrected["analysis"] == analysis].set_index("band")
        for band_index, band in enumerate(BANDS):
            axis = axes[row_index, band_index]
            rows = means[means["band"] == band].set_index("emotion").reindex(EMOTIONS)
            positions = np.arange(len(EMOTIONS))
            axis.errorbar(positions, rows["adjusted_mean_z"], yerr=1.96 * rows["standard_error"], color="#303030", capsize=2)
            axis.scatter(positions, rows["adjusted_mean_z"], color=[COLORS[emotion] for emotion in EMOTIONS], zorder=3)
            axis.set_title(f"{band}\nsecondary Holm p={p_values.loc[band, 'secondary_holm_p']:.3g}")
            axis.set_xticks(positions)
            axis.set_xticklabels(EMOTIONS, rotation=35, ha="right")
            if band_index == 0:
                axis.set_ylabel(ylabel)
    figure.suptitle("SEED-V secondary within-subject FC and FC–ISFC edge-pattern coupling")
    figure.tight_layout()
    figure.savefig(output_path / "figures/fc_isfc_adjusted_means.png", dpi=300)
    plt.close(figure)


def write_report(
    output_path,
    contrasts,
    full_omnibus,
    full_posthoc,
    centered_omnibus,
    neutral_results,
    fixed_omnibus,
    qc_summary,
    consistency,
    secondary,
):
    full = contrasts[contrasts["analysis"] == "full clips"].iloc[0]
    matched = contrasts[
        contrasts["analysis"] == "full clips; full-QC intersect 52s-QC"
    ].iloc[0]
    centered = contrasts[contrasts["analysis"] == "centered 52 s"].iloc[0]
    beta = full_omnibus[(full_omnibus["band"] == "beta") & (full_omnibus["metric"] == "cross_channel_mean_abs_z")].iloc[0]
    gamma_isc = full_omnibus[(full_omnibus["band"] == "gamma") & (full_omnibus["metric"] == "same_channel_mean_z")].iloc[0]
    gamma_isfc = full_omnibus[(full_omnibus["band"] == "gamma") & (full_omnibus["metric"] == "cross_channel_mean_abs_z")].iloc[0]
    centered_gamma_isfc = centered_omnibus[(centered_omnibus["band"] == "gamma") & (centered_omnibus["metric"] == "cross_channel_mean_abs_z")].iloc[0]
    gamma_contrasts = full_posthoc[
        (full_posthoc["band"] == "gamma")
        & (full_posthoc["metric"] == "cross_channel_mean_abs_z")
        & full_posthoc["omnibus_gate_pass"]
        & (full_posthoc["holm_p"] < 0.05)
    ]
    gamma_text = ", ".join(
        f"{row.contrast.replace('_', ' ')} (estimate={row.estimate_z:.4f}, Holm p={row.holm_p:.4g})"
        for row in gamma_contrasts.itertuples()
    )
    neutral_contrast = neutral_results[3]
    fixed_beta_isfc = fixed_omnibus[
        (fixed_omnibus["band"] == "beta")
        & (fixed_omnibus["metric"] == "cross_channel_mean_abs_z")
    ].iloc[0]
    qc_text = "; ".join(
        f"{row.sensitivity}: beta fear−disgust={row.estimate_z:.4f} "
        f"(targeted p={row.targeted_two_sided_p:.4g}), gamma |ISFC| "
        f"10-outcome Holm p={row.gamma_isfc_omnibus_holm_p:.4g}"
        for row in qc_summary.itertuples()
    )
    significant_secondary = secondary[secondary["secondary_holm_p"] < 0.05]
    secondary_text = (
        ", ".join(f"{row.analysis} {row.band} (Holm p={row.secondary_holm_p:.4g})" for row in significant_secondary.itertuples())
        or "none"
    )
    text = f"""# SEED-V locked replication results

## Method

SEED-V was analyzed as an outcome-blind replication of the SEED-VII finding.
The locked endpoint was beta-band cross-channel mean absolute leave-one-subject-
out ISFC for fear versus disgust. Preprocessing used the same sequential v2
pipeline: 256-Hz resampling, 50-Hz notch, zero-phase 1–50-Hz FIR filtering,
bad-channel detection, spherical interpolation, average reference, ICA, and
4-s amplitude-window censoring. Channel QC used 300 s sampled uniformly across
each recording: a channel was interpolated if its standard deviation exceeded
8 times the channel median or was below one-eighth of that median. FastICA was
fit to the same 300 s (10 uniform chunks, decimation 5, fixed random seed), with
99% explained variance retained. EOG-correlated components (threshold 0.8) and
MNE muscle components (threshold 0.8) were removed. One recording for which
99% retained only one PCA component used MNE's deterministic 99.9% fallback;
the remaining 47 used 99%. A 4-s window was marked bad if any channel's
peak-to-peak amplitude was above 500 microvolts or below 0.5 microvolts, and a
participant–clip was excluded when more than 20% of its windows were marked.

Log relative power was calculated as band power divided by total 1–50-Hz power
and log transformed in nonoverlapping 4-s Hann windows. For each participant
and clip, every channel's standardized time course was correlated with every
channel in the average of the other participants; correlations were symmetrized,
Fisher transformed, and absolute off-diagonal values were averaged into one
whole-scalp |ISFC| endpoint per band.

The primary crossed mixed model retained every eligible participant–clip
observation from the 36 non-neutral session-specific clips (9 per emotion):
`connectivity ~ emotion + session + clip duration + (1|participant) +
(1|participant-session) + (1|clip)`. The targeted fear–disgust contrast was
prespecified. Pairwise contrasts were Holm corrected across the six emotion
pairs within an endpoint, and omnibus tests were Holm corrected across the 10
ISC/|ISFC| endpoints. Full-clip results were repeated on the intersection of
the full-clip and centered-52-s QC sets and using the centered 52-s signals
themselves. A secondary neutral-inclusive model added all 9 neutral clips.
The full-clip primary model retained 565 of 576 possible participant–clip rows;
the centered-52-s model retained 566, and the neutral-inclusive model retained
707 of 720.

## Locked beta |ISFC| result

For full clips, fear minus disgust was {full.estimate_z:.4f} Fisher-z units
(95% CI [{full.ci_95_low_z:.4f}, {full.ci_95_high_z:.4f}]), targeted two-sided
p={full.targeted_two_sided_p:.4g}, six-pair Holm p={full.pairwise_holm_p:.4g}.
The four-emotion beta |ISFC| omnibus likelihood-ratio test had chi-square(3)=
{beta.likelihood_ratio_chi2:.2f}, raw p={beta.likelihood_ratio_p:.4g}, and
10-outcome Holm p={beta.holm_p:.4g}.

The full/52-s QC-intersection estimate was {matched.estimate_z:.4f}
(n={int(matched.n_observations)}, p={matched.targeted_two_sided_p:.4g}); the
centered 52-s estimate was
{centered.estimate_z:.4f} (p={centered.targeted_two_sided_p:.4g}). The direction
was fear greater than disgust in only {int(consistency.n_positive.iloc[0])}/
{int(consistency.n_subjects.iloc[0])} participants (two-sided sign-test
p={consistency.sign_test_p.iloc[0]:.4g}).

The neutral-inclusive model likewise did not support the locked contrast:
fear minus disgust={neutral_contrast['estimate_z']:.4f}, targeted p=
{neutral_contrast['targeted_two_sided_p']:.4g}, 10-pair Holm p=
{neutral_contrast['pairwise_holm_p']:.4g}, and 10-outcome omnibus Holm p=
{neutral_contrast['ten_outcome_omnibus_holm_p']:.4g}.

## Other primary-family outcomes

The full-clip four-emotion model showed corrected emotion effects for gamma ISC
(10-outcome Holm p={gamma_isc.holm_p:.4g}) and gamma |ISFC| (Holm p=
{gamma_isfc.holm_p:.4g}). Corrected gamma |ISFC| contrasts were: {gamma_text}.
This was not duration-robust: centered-52-s gamma |ISFC| had Holm p=
{centered_gamma_isfc.holm_p:.4g}. It is therefore an exploratory SEED-V result,
not evidence that the locked beta effect replicated.

The fixed-stimulus sensitivity, which first averaged the 9 clips within each
participant and emotion and therefore did not model clip-to-clip variance,
flagged beta |ISFC| (max-F FWER p={fixed_beta_isfc.max_f_fwer_p:.4g}). This
four-emotion omnibus result does not establish fear greater than disgust and
does not replace the crossed mixed model.

Two post-hoc recording-QC sensitivities tested whether the one recording with
more than 10% interpolated channels or the one adaptive-ICA recording drove the
results. {qc_text}. These checks did not alter the locked beta conclusion; they
are sensitivities, not redefinitions of the primary sample.

## Secondary FC and FC–ISFC results

Within-subject FC and FC–ISFC edge-pattern coupling were secondary analyses.
Across their joint 10-outcome Holm family, corrected significant omnibus tests
were: {secondary_text}. These results do not change the locked ISFC inference.

## Scope

SEED-V has no intensity-ranking variable comparable to SEED-VII, so no top-1,
top-3, or top-5 analysis was performed. The topographic maps show descriptive
node strength only and make no electrode-wise significance claim.
"""
    (output_path / "RESULTS.md").write_text(text)


def main():
    args = parse_args()
    args.output_path.mkdir(parents=True, exist_ok=True)
    (args.output_path / "figures").mkdir(parents=True, exist_ok=True)
    stimuli = stimulus_table()
    metadata = pd.read_csv(args.preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, "SEED-V"), dtype=str)
    assert len(subjects) == 16 and len(channels) == 62

    full_isfc, fc_scalar, coupling, emotion_z, full_stimulus_metadata, _ = extract_full(
        args.preprocessed_path, stimuli, subjects, channels, args.output_path
    )
    centered_isfc, centered_stimulus_metadata, _ = extract_centered52(
        args.preprocessed_path, stimuli, subjects, args.output_path
    )
    full_base = observation_table(subjects, stimuli, full_stimulus_metadata)
    centered_base = observation_table(subjects, stimuli, centered_stimulus_metadata)

    full_results = fit_isfc_analysis(
        full_base, full_isfc, FULL_FORMULA, FULL_REDUCED_FORMULA, "full clips"
    )
    centered_results = fit_isfc_analysis(
        centered_base,
        centered_isfc,
        EQUAL_DURATION_FORMULA,
        EQUAL_DURATION_REDUCED_FORMULA,
        "centered 52 s",
    )
    matched_isfc = full_isfc.copy()
    matched_isfc[~np.isfinite(centered_isfc[..., 0])] = np.nan
    matched_results = fit_isfc_analysis(
        full_base,
        matched_isfc,
        FULL_FORMULA,
        FULL_REDUCED_FORMULA,
        "full clips; full-QC intersect 52s-QC",
    )
    contrasts = pd.DataFrame([full_results[3], matched_results[3], centered_results[3]])

    neutral_stimuli = stimulus_table(include_neutral=True)
    neutral_isfc, neutral_stimulus_metadata, _ = extract_neutral_inclusive(
        args.preprocessed_path,
        neutral_stimuli,
        subjects,
        args.output_path,
    )
    neutral_base = observation_table(
        subjects,
        neutral_stimuli,
        neutral_stimulus_metadata,
    )
    neutral_results = fit_isfc_analysis(
        neutral_base,
        neutral_isfc,
        FULL_FORMULA,
        FULL_REDUCED_FORMULA,
        "neutral-inclusive full clips",
        NEUTRAL_INCLUSIVE_EMOTIONS,
    )
    qc_results = fit_recording_qc_sensitivities(
        metadata,
        subjects,
        stimuli,
        full_base,
        full_isfc,
    )
    qc_rows = []
    qc_prefixes = ("exclude_gt6_interpolated", "exclude_gt6_or_adaptive_ica")
    for prefix, (label, excluded, fitted) in zip(qc_prefixes, qc_results):
        fitted[0].to_csv(
            args.output_path / f"qc_{prefix}_isfc_scalar_omnibus.csv",
            index=False,
        )
        fitted[2].to_csv(
            args.output_path / f"qc_{prefix}_isfc_scalar_posthoc.csv",
            index=False,
        )
        gamma = fitted[0][
            (fitted[0]["band"] == "gamma")
            & (fitted[0]["metric"] == "cross_channel_mean_abs_z")
        ].iloc[0]
        row = dict(fitted[3])
        row.update({
            "sensitivity": label,
            "n_recordings_excluded": len(excluded),
            "excluded_recordings": ";".join(
                f"sub-{subject:02d}_ses-{session:02d}"
                for subject, session in sorted(excluded)
            ),
            "gamma_isfc_omnibus_holm_p": gamma["holm_p"],
        })
        qc_rows.append(row)
    qc_summary = pd.DataFrame(qc_rows)

    fc_metadata = [{"band": band, "metric": "within_subject_mean_abs_z"} for band in BANDS]
    coupling_metadata = [{"band": band, "metric": "fc_isfc_magnitude_coupling_z"} for band in BANDS]
    fc_omnibus, fc_means, fc_posthoc = fit_family(
        full_base, fc_scalar, fc_metadata, FULL_FORMULA, FULL_REDUCED_FORMULA, "SEED-V FC", EMOTIONS
    )
    coupling_omnibus, coupling_means, coupling_posthoc = fit_family(
        full_base, coupling, coupling_metadata, FULL_FORMULA, FULL_REDUCED_FORMULA, "SEED-V FC-ISFC coupling", EMOTIONS
    )
    secondary = apply_secondary_correction(fc_omnibus, coupling_omnibus)
    fc_posthoc = add_secondary_gate(fc_posthoc, secondary, "within_subject_fc")
    coupling_posthoc = add_secondary_gate(coupling_posthoc, secondary, "fc_isfc_coupling")

    beta_index = next(
        index for index, outcome in enumerate(scalar_metadata())
        if outcome == {"band": "beta", "metric": "cross_channel_mean_abs_z"}
    )
    fear = np.nanmean(full_isfc[:, stimuli["emotion"].to_numpy() == "fear", beta_index], axis=1)
    disgust = np.nanmean(full_isfc[:, stimuli["emotion"].to_numpy() == "disgust", beta_index], axis=1)
    difference = fear - disgust
    difference = difference[np.isfinite(difference)]
    consistency = pd.DataFrame([{
        "contrast": "fear_minus_disgust",
        "n_subjects": len(difference),
        "n_positive": int((difference > 0).sum()),
        "n_negative": int((difference < 0).sum()),
        "mean_difference_z": difference.mean(),
        "sign_test_p": binomtest(int((difference > 0).sum()), len(difference)).pvalue,
    }])

    fixed = max_f_permutation(scalar_values(emotion_z)[0], args.permutations)
    fixed_omnibus = pd.DataFrame(scalar_metadata())
    for column, values in fixed.items():
        fixed_omnibus[column] = values

    stimuli.to_csv(args.output_path / "all_nonneutral_stimuli.csv", index=False)
    long_outcome_table(full_base, full_isfc, scalar_metadata()).to_csv(args.output_path / "subject_stimulus_isfc_scalar.csv", index=False)
    for prefix, results in (("full", full_results), ("matched_full", matched_results), ("centered52", centered_results)):
        results[0].to_csv(args.output_path / f"{prefix}_isfc_scalar_omnibus.csv", index=False)
        results[1].to_csv(args.output_path / f"{prefix}_isfc_scalar_adjusted_means.csv", index=False)
        results[2].to_csv(args.output_path / f"{prefix}_isfc_scalar_posthoc.csv", index=False)
    contrasts.to_csv(args.output_path / "locked_beta_fear_vs_disgust.csv", index=False)
    neutral_stimuli.to_csv(args.output_path / "all_neutral_inclusive_stimuli.csv", index=False)
    neutral_results[0].to_csv(args.output_path / "neutral_inclusive_isfc_scalar_omnibus.csv", index=False)
    neutral_results[1].to_csv(args.output_path / "neutral_inclusive_isfc_scalar_adjusted_means.csv", index=False)
    neutral_results[2].to_csv(args.output_path / "neutral_inclusive_isfc_scalar_posthoc.csv", index=False)
    pd.DataFrame([neutral_results[3]]).to_csv(
        args.output_path / "neutral_inclusive_beta_fear_vs_disgust.csv",
        index=False,
    )
    consistency.to_csv(args.output_path / "participant_direction_consistency.csv", index=False)
    fixed_omnibus.to_csv(args.output_path / "fixed_all9_scalar_omnibus.csv", index=False)
    fc_omnibus.to_csv(args.output_path / "fc_scalar_omnibus.csv", index=False)
    fc_means.to_csv(args.output_path / "fc_scalar_adjusted_means.csv", index=False)
    fc_posthoc.to_csv(args.output_path / "fc_scalar_posthoc.csv", index=False)
    coupling_omnibus.to_csv(args.output_path / "fc_isfc_coupling_omnibus.csv", index=False)
    coupling_means.to_csv(args.output_path / "fc_isfc_coupling_adjusted_means.csv", index=False)
    coupling_posthoc.to_csv(args.output_path / "fc_isfc_coupling_posthoc.csv", index=False)
    secondary.to_csv(args.output_path / "secondary_omnibus_correction.csv", index=False)
    qc_summary.to_csv(
        args.output_path / "recording_qc_sensitivity_summary.csv",
        index=False,
    )

    plot_isfc_means(
        args.output_path,
        full_results[1],
        full_results[0],
        EMOTIONS,
        "SEED-V all 36 non-neutral clips: session- and duration-adjusted mixed effects",
        "all_video_adjusted_scalar_means.png",
    )
    plot_isfc_means(
        args.output_path,
        neutral_results[1],
        neutral_results[0],
        NEUTRAL_INCLUSIVE_EMOTIONS,
        "SEED-V all 45 clips including neutral: secondary mixed effects",
        "neutral_inclusive_adjusted_scalar_means.png",
    )
    plot_locked_contrast(args.output_path, contrasts)
    plot_beta_topomaps(args.output_path, emotion_z, channels, contrasts.iloc[0])
    gamma_isfc_holm = full_results[0][
        (full_results[0]["band"] == "gamma")
        & (full_results[0]["metric"] == "cross_channel_mean_abs_z")
    ]["holm_p"].iloc[0]
    plot_gamma_topomaps(
        args.output_path,
        emotion_z,
        channels,
        gamma_isfc_holm,
    )
    plot_fixed_all9(args.output_path, fixed_omnibus)
    plot_secondary_means(args.output_path, fc_means, coupling_means, secondary)
    plot_channel_templates(args.output_path, np.tanh(emotion_z.mean(axis=0)), channels, EMOTIONS)
    plot_posthoc(args.output_path / "figures", full_results[2], "scalar", ["band", "metric"])
    plot_posthoc(args.output_path / "figures", fc_posthoc, "fc_scalar", ["band", "metric"])
    plot_posthoc(args.output_path / "figures", coupling_posthoc, "fc_isfc_coupling", ["band", "metric"])
    write_report(
        args.output_path,
        contrasts,
        full_results[0],
        full_results[2],
        centered_results[0],
        neutral_results,
        fixed_omnibus,
        qc_summary,
        consistency,
        secondary,
    )


if __name__ == "__main__":
    main()
