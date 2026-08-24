"""Emotion effects on within-subject FC hub topography.

Each subject-clip-band FC matrix is thresholded at mean + k*SD of its own
off-diagonal Fisher-z edges, binarized, and each channel's degree divided by
the number of other channels, giving a per-channel hub ratio.

Because the threshold is relative to each matrix's own edge distribution, graph
density is near-constant across matrices and the whole-scalp mean hub ratio
carries almost no information by construction. The tests here are therefore
spatial:

* regional hub ratio, five regions by five bands, Holm over the 25 outcomes
* hub concentration, the SD of hub ratio across channels, Holm over five bands
* hub-topography similarity between emotions against a label-permutation null
"""

import argparse
import os
from pathlib import Path
import sys


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--threshold-sd", type=float, default=1.0, choices=[1.0, 2.0])
    p.add_argument("--permutations", type=int, default=10000)
    return p.parse_args()


args = parse_args()
DATASET_ENV = {"SEED_V": "SEED-V"}
os.environ["DATASET"] = DATASET_ENV.get(args.dataset, args.dataset)

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order
from plot_inter_subject_log_relative_psd_isc_templates import REGIONS
from seed_vii.analyze_all_video_mixed_effects import fit_family

COMPARISON = Path(
    "/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/ICLABEL_COMPARISON"
)
REDUCED = "value ~ C(session_id) + duration_z"


def observation_table(subjects, stimuli, stimulus_metadata):
    stimulus = stimuli.merge(
        stimulus_metadata[["stimulus_id", "n_subjects", "n_4s_windows"]],
        on="stimulus_id", validate="one_to_one")
    n = len(stimulus)
    t = pd.DataFrame({
        "subject_id": np.repeat(subjects, n),
        "stimulus_id": np.tile(stimulus["clip_id"], len(subjects)),
        "session_id": np.tile(stimulus["session_id"], len(subjects)),
        "emotion": np.tile(stimulus["emotion"], len(subjects)),
        "n_4s_windows": np.tile(stimulus["n_4s_windows"], len(subjects)),
    })
    t["subject_session"] = (t.subject_id.astype(str) + "_"
                            + t.session_id.astype(str))
    t["duration_z"] = ((t.n_4s_windows - t.n_4s_windows.mean())
                       / t.n_4s_windows.std())
    t["all_observations"] = 1
    return t


def topography_similarity(hub, table, emotions, rng, permutations):
    """Spatial correlation of emotion-average hub maps, versus a null.

    The observed statistic is the mean correlation between the hub maps of
    different emotions. A low value means emotions recruit different hubs.
    """
    labels = table["emotion"].to_numpy().reshape(hub.shape[0], hub.shape[1])[0]
    rows = []
    for band_index, band in enumerate(BANDS):
        # subject-averaged map per stimulus, then averaged within emotion
        per_stimulus = np.nanmean(hub[:, :, band_index], axis=0)   # (stim, chan)

        def mean_between(assignment):
            maps = np.stack([
                np.nanmean(per_stimulus[assignment == e], axis=0)
                for e in emotions
            ])
            maps = maps - maps.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(maps, axis=1, keepdims=True)
            norms[norms == 0] = 1
            unit = maps / norms
            similarity = unit @ unit.T
            off = ~np.eye(len(emotions), dtype=bool)
            return float(similarity[off].mean())

        observed = mean_between(labels)
        null = np.empty(permutations)
        for i in range(permutations):
            null[i] = mean_between(rng.permutation(labels))
        # one-sided: are emotion hub maps LESS alike than chance?
        p_less = (1 + int((null <= observed).sum())) / (permutations + 1)
        rows.append({
            "band": band,
            "mean_between_emotion_similarity": observed,
            "null_mean": float(null.mean()),
            "null_sd": float(null.std()),
            "permutation_p_less_similar": p_less,
            "permutations": permutations,
        })
    frame = pd.DataFrame(rows)
    frame["holm_p"] = multipletests(
        frame["permutation_p_less_similar"], method="holm")[1]
    return frame


def main():
    base = COMPARISON / args.dataset / args.version
    out = base / f"hubness_{args.threshold_sd:.0f}sd"
    out.mkdir(parents=True, exist_ok=True)

    with np.load(base / "extracted_outcomes.npz", allow_pickle=True) as z:
        key = f"fc_hubness_{int(args.threshold_sd)}sd"
        hub = z[key]                       # (subj, stim, band, chan)
        emotions = [str(e) for e in z["emotions"]]
    stimuli = pd.read_csv(base / "all_stimuli.csv")
    stimulus_metadata = pd.read_csv(base / "stimulus_metadata.csv")
    subjects = np.arange(hub.shape[0])
    channels = np.asarray(load_channel_order(ROOT, os.environ["DATASET"]), dtype=str)

    table = observation_table(subjects, stimuli, stimulus_metadata)
    reference = "neutral" if "neutral" in emotions else emotions[0]
    ordered = ([reference] + [e for e in sorted(emotions) if e != reference])
    formula = (f"value ~ C(emotion, Treatment(reference='{reference}'))"
               " + C(session_id) + duration_z")

    # --- regional hub ratio -------------------------------------------------
    region_index = {r: [i for i, c in enumerate(channels) if c in chans]
                    for r, chans in REGIONS.items()}
    region_index = {r: idx for r, idx in region_index.items() if idx}
    values, meta = [], []
    for band_i, band in enumerate(BANDS):
        for region, idx in region_index.items():
            values.append(np.nanmean(hub[:, :, band_i][:, :, idx], axis=-1))
            meta.append({"band": band, "metric": f"hub_ratio_{region}"})
    regional = np.stack(values, axis=-1)
    omnibus, means, posthoc = fit_family(
        table, regional, meta, formula, REDUCED,
        f"{args.dataset} FC hub regions", ordered)
    omnibus.to_csv(out / "hub_region_omnibus.csv", index=False)
    means.to_csv(out / "hub_region_adjusted_means.csv", index=False)
    posthoc.to_csv(out / "hub_region_posthoc.csv", index=False)

    # --- hub concentration --------------------------------------------------
    conc = np.stack([np.nanstd(hub[:, :, i], axis=-1)
                     for i in range(len(BANDS))], axis=-1)
    conc_meta = [{"band": b, "metric": "hub_ratio_sd_across_channels"}
                 for b in BANDS]
    c_omni, c_means, c_post = fit_family(
        table, conc, conc_meta, formula, REDUCED,
        f"{args.dataset} FC hub concentration", ordered)
    c_omni.to_csv(out / "hub_concentration_omnibus.csv", index=False)
    c_means.to_csv(out / "hub_concentration_adjusted_means.csv", index=False)
    c_post.to_csv(out / "hub_concentration_posthoc.csv", index=False)

    # --- hub topography similarity -----------------------------------------
    sim = topography_similarity(
        hub, table, ordered, np.random.default_rng(42), args.permutations)
    sim.to_csv(out / "hub_topography_similarity.csv", index=False)

    # descriptive per-channel maps
    labels = stimuli["emotion"].to_numpy()
    maps = np.stack([
        np.nanmean(np.nanmean(hub[:, labels == e], axis=1), axis=0)
        for e in ordered
    ])
    np.savez_compressed(out / "hub_channel_maps.npz",
                        maps=maps, emotions=np.asarray(ordered, dtype=object),
                        channels=channels)
    print(f"\n{args.dataset} {args.version} hubness at {args.threshold_sd} SD")
    print(omnibus[["band", "metric", "likelihood_ratio_p", "holm_p"]]
          .sort_values("holm_p").head(8).to_string(index=False))
    print("\nconcentration:")
    print(c_omni[["band", "likelihood_ratio_p", "holm_p"]].to_string(index=False))
    print("\ntopography similarity:")
    print(sim[["band", "mean_between_emotion_similarity", "null_mean",
               "permutation_p_less_similar", "holm_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
