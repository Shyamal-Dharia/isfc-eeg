"""Neutral-inclusive whole-scalp ISC/ISFC models, one code path for every dataset.

The locked analyses each live in a dataset-specific script. Comparing two
preprocessing variants through those scripts would confound the preprocessing
difference with the script difference, so this runner fits the same ten scalar
outcomes for any dataset and any preprocessed directory. Point it at a `_v2` and
a `_v3_iclabel` tree and the only thing that differs is the preprocessing.

The stimulus table is derived from the preprocessed metadata, so it adapts to
each dataset's emotion set automatically. Where a dataset repeats clips across
sessions (the SEED family) the clip variance component keys on `clip_id`;
elsewhere it keys on the stimulus itself.
"""

import argparse
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--preprocessed-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


args = parse_args()
# data/ uses SEED-V but the derivative trees use SEED_V.
DATASET_ENV = {"SEED_V": "SEED-V"}
os.environ["DATASET"] = DATASET_ENV.get(args.dataset, args.dataset)

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order
from seed_vii.analyze_all_video_mixed_effects import fit_family, long_outcome_table
from seed_vii.analyze_common_hubness import hubness_scores
from seed_vii.analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
)

REDUCED_FORMULA = "value ~ C(session_id) + duration_z"


def stimulus_table(metadata):
    columns = ["stimulus_id", "session_id", "emotion"]
    if "clip_id" in metadata:
        columns.append("clip_id")
    table = (
        metadata[columns]
        .drop_duplicates("stimulus_id")
        .sort_values("stimulus_id")
        .reset_index(drop=True)
    )
    if "clip_id" not in table:
        table["clip_id"] = table["stimulus_id"]
    table["emotion_rank"] = table.groupby("emotion").cumcount() + 1
    table["reliable_high_segment_fraction"] = np.nan
    return table


def observation_table(subjects, stimuli, stimulus_metadata):
    stimulus = stimuli.merge(
        stimulus_metadata[["stimulus_id", "n_subjects", "n_4s_windows"]],
        on="stimulus_id",
        validate="one_to_one",
    )
    assert stimulus["stimulus_id"].tolist() == stimuli["stimulus_id"].tolist()
    n = len(stimulus)
    table = pd.DataFrame({
        "subject_id": np.repeat(subjects, n),
        # The clip variance component keys on the film, not the session cell.
        "stimulus_id": np.tile(stimulus["clip_id"], len(subjects)),
        "cell_id": np.tile(stimulus["stimulus_id"], len(subjects)),
        "session_id": np.tile(stimulus["session_id"], len(subjects)),
        "emotion": np.tile(stimulus["emotion"], len(subjects)),
        "n_4s_windows": np.tile(stimulus["n_4s_windows"], len(subjects)),
    })
    table["subject_session"] = (
        table["subject_id"].astype(str) + "_" + table["session_id"].astype(str)
    )
    table["duration_z"] = (
        table["n_4s_windows"] - table["n_4s_windows"].mean()
    ) / table["n_4s_windows"].std()
    table["all_observations"] = 1
    return table


def scalar_metadata():
    return [
        {"band": band, "metric": metric}
        for band in BANDS
        for metric in ("same_channel_mean_z", "cross_channel_mean_z")
    ]


def cross_channel_mean(matrices_z):
    """Signed mean of the off-diagonal Fisher-z entries.

    Not the mean absolute value. |z| is a folded normal, so its expectation
    rises with the sampling noise of the edge estimates even when the true
    coupling is unchanged: clips with fewer surviving windows score higher for
    that reason alone. Since the off-diagonal entries are overwhelmingly
    positive here, rectifying buys no protection against cancellation and only
    adds that bias.
    """
    off = ~np.eye(matrices_z.shape[-1], dtype=bool)
    return matrices_z[..., off].mean(axis=-1)


def scalar_values(matrices_z):
    """One ISC and one cross-channel scalar per band, metric fastest."""
    diagonal = np.eye(matrices_z.shape[-1], dtype=bool)
    values, metadata = [], []
    for band_index, band in enumerate(BANDS):
        band_values = matrices_z[:, :, band_index]
        values.append(band_values[..., diagonal].mean(axis=-1))
        metadata.append({"band": band, "metric": "same_channel_mean_z"})
        values.append(cross_channel_mean(band_values))
        metadata.append({"band": band, "metric": "cross_channel_mean_z"})
    return np.stack(values, axis=-1), metadata


def _average_by_emotion(values, stimuli, emotions):
    labels = stimuli["emotion"].to_numpy()
    return np.stack(
        [np.nanmean(np.nanmean(values[:, labels == e], axis=1), axis=0)
         for e in emotions]
    )                                                # (emotion, band, chan)


def emotion_channel_templates(isfc_z, stimuli, emotions):
    """Subject-averaged per-channel ISC (the ISFC diagonal) per emotion."""
    return _average_by_emotion(
        np.einsum("...ii->...i", isfc_z), stimuli, emotions
    )


HUB_THRESHOLD_SDS = (1.0, 2.0)


def hubness_arrays(matrices, threshold_sd):
    """Per-channel hub ratio for every subject-stimulus-band matrix.

    Uses the repository's existing definition: threshold each matrix at
    mean + k*SD of its own off-diagonal Fisher-z edges, binarize, then divide
    each channel's degree by the number of other channels.
    """
    n_subj, n_stim, n_band = matrices.shape[:3]
    n_chan = matrices.shape[-1]
    hub = np.full((n_subj, n_stim, n_band, n_chan), np.nan, dtype=np.float32)
    dens = np.full((n_subj, n_stim, n_band), np.nan, dtype=np.float32)
    for i in range(n_subj):
        for j in range(n_stim):
            for k in range(n_band):
                m = matrices[i, j, k]
                if not np.isfinite(m).all():
                    continue
                h, d, _ = hubness_scores(m, threshold_sd)
                hub[i, j, k] = h
                dens[i, j, k] = d
    return hub, dens


def subject_emotion_matrices(matrices_z, stimuli, emotions):
    """Per-subject connectivity matrix averaged within emotion.

    Kept for edge-level analyses such as the network-based statistic, which
    need subject-level matrices rather than the scalar summaries.
    """
    labels = stimuli["emotion"].to_numpy()
    return np.stack(
        [np.nanmean(matrices_z[:, labels == e], axis=1) for e in emotions],
        axis=1,
    ).astype(np.float32)                    # (subject, emotion, band, ch, ch)


def node_strength_templates(matrices_z, stimuli, emotions):
    """Per-channel node strength: signed mean z over that channel's connections.

    Signed for the same reason the scalar summaries are (see cross_channel_mean):
    |z| is a folded normal, so rectifying makes the statistic climb with the
    sampling noise of the edge estimates rather than with coupling.
    """
    n = matrices_z.shape[-1]
    off = ~np.eye(n, dtype=bool)
    strength = np.where(off, matrices_z, np.nan)
    strength = np.nanmean(strength, axis=-1)         # (subj, stim, band, chan)
    return _average_by_emotion(strength, stimuli, emotions)


def extract(preprocessed_path, stimuli, subjects, output_path, emotions):
    cache = output_path / "extracted_outcomes.npz"
    meta = output_path / "stimulus_metadata.csv"
    if cache.exists():
        with np.load(cache, allow_pickle=True) as z:
            if ("isc_channel" in z.files and "fc_channel" in z.files
                    and "isfc_channel" in z.files):
                return z["isfc_scalar"], z["fc_scalar"], pd.read_csv(meta)
    isfc, stimulus_metadata, exclusions, fc = load_subject_stimulus_matrices(
        preprocessed_path, stimuli, subjects, include_within_subject=True
    )
    isfc_z = np.arctanh(np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999))
    isfc_scalar, _ = scalar_values(isfc_z)
    # Within-subject FC: only the off-diagonal is meaningful, since a channel's
    # correlation with itself is one by construction.
    fc_z = np.arctanh(np.clip(np.moveaxis(fc, 1, 0), -0.999999, 0.999999))
    fc_scalar = np.stack(
        [cross_channel_mean(fc_z[:, :, i]) for i in range(len(BANDS))], axis=-1)
    templates = emotion_channel_templates(isfc_z, stimuli, emotions)
    isfc_strength = node_strength_templates(isfc_z, stimuli, emotions)
    fc_strength = node_strength_templates(fc_z, stimuli, emotions)
    fc_moved = np.moveaxis(fc, 1, 0)
    # Per-channel ISC for every participant-clip: the ISFC diagonal. Needed for
    # channel-wise testing, which for ISC replaces any hub-style summary because
    # the measure is already defined per channel.
    isc_channel = np.einsum("...ii->...i", isfc_z).astype(np.float32)
    # Per-channel FC node strength for every participant-clip. This is the step
    # node_strength_templates() computes and then averages away; keeping it lets
    # channel-wise FC be tested on the same subject x stimulus design as ISC,
    # instead of on emotion-averaged matrices which understate the uncertainty.
    _n = fc_z.shape[-1]
    _off = ~np.eye(_n, dtype=bool)
    fc_channel = np.nanmean(
        np.where(_off, fc_z, np.nan), axis=-1).astype(np.float32)
    # The same quantity for ISFC, so cross-channel between-viewer coupling can
    # be tested per channel too. Without it the ISFC scalp maps can only show
    # level, not which electrodes carry a difference.
    isfc_channel = np.nanmean(
        np.where(_off, isfc_z, np.nan), axis=-1).astype(np.float32)
    subject_fc = subject_emotion_matrices(fc_z, stimuli, emotions)
    subject_isfc = subject_emotion_matrices(isfc_z, stimuli, emotions)
    hub1, dens1 = hubness_arrays(fc_moved, HUB_THRESHOLD_SDS[0])
    hub2, dens2 = hubness_arrays(fc_moved, HUB_THRESHOLD_SDS[1])
    stimulus_metadata.to_csv(meta, index=False)
    exclusions.to_csv(output_path / "excluded_subject_stimuli.csv", index=False)
    np.savez_compressed(
        cache,
        isfc_scalar=isfc_scalar,
        fc_scalar=fc_scalar,
        emotion_channel_z=templates,
        isfc_node_strength_z=isfc_strength,
        fc_node_strength_z=fc_strength,
        isc_channel=isc_channel,
        fc_channel=fc_channel,
        isfc_channel=isfc_channel,
        subject_emotion_fc_z=subject_fc,
        subject_emotion_isfc_z=subject_isfc,
        fc_hubness_1sd=hub1, fc_density_1sd=dens1,
        fc_hubness_2sd=hub2, fc_density_2sd=dens2,
        emotions=np.asarray(emotions, dtype=object),
    )
    return isfc_scalar, fc_scalar, stimulus_metadata


def main():
    args.output_path.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    channels = load_channel_order(ROOT, os.environ["DATASET"])
    assert len(channels) == 62, len(channels)

    stimuli = stimulus_table(metadata)
    # Reference the model on neutral where it exists; the omnibus likelihood
    # ratio test is invariant to this and every pairwise contrast is reported.
    present = list(pd.unique(stimuli["emotion"]))
    emotions = (["neutral"] if "neutral" in present else []) + sorted(
        e for e in present if e != "neutral"
    )
    formula = (
        f"value ~ C(emotion, Treatment(reference='{emotions[0]}'))"
        " + C(session_id) + duration_z"
    )
    print(f"{args.dataset}: {len(subjects)} participants, {len(stimuli)} cells, "
          f"{stimuli['clip_id'].nunique()} films, emotions={emotions}", flush=True)

    isfc_scalar, fc_scalar, stimulus_metadata = extract(
        args.preprocessed_path, stimuli, subjects, args.output_path, emotions
    )
    base = observation_table(subjects, stimuli, stimulus_metadata)
    omnibus, means, posthoc = fit_family(
        base, isfc_scalar, scalar_metadata(), formula, REDUCED_FORMULA,
        f"{args.dataset} neutral-inclusive", emotions,
    )
    fc_metadata = [
        {"band": band, "metric": "within_subject_mean_z"} for band in BANDS
    ]
    fc_omnibus, fc_means, fc_posthoc = fit_family(
        base, fc_scalar, fc_metadata, formula, REDUCED_FORMULA,
        f"{args.dataset} within-subject FC", emotions,
    )
    fc_omnibus.to_csv(args.output_path / "fc_scalar_omnibus.csv", index=False)
    fc_means.to_csv(args.output_path / "fc_scalar_adjusted_means.csv", index=False)
    fc_posthoc.to_csv(args.output_path / "fc_scalar_posthoc.csv", index=False)

    stimuli.to_csv(args.output_path / "all_stimuli.csv", index=False)
    omnibus.to_csv(args.output_path / "isfc_scalar_omnibus.csv", index=False)
    means.to_csv(args.output_path / "isfc_scalar_adjusted_means.csv", index=False)
    posthoc.to_csv(args.output_path / "isfc_scalar_posthoc.csv", index=False)
    long_outcome_table(base, isfc_scalar, scalar_metadata()).to_csv(
        args.output_path / "subject_stimulus_isfc_scalar.csv", index=False
    )
    print(omnibus[["band", "metric", "n_observations", "likelihood_ratio_p",
                   "holm_p"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
