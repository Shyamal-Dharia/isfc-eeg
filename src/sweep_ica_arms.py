"""Score one preprocessing arm on one recording, for the v4 ICA comparison.

Reads its settings from the environment, because `seed_vii.preprocessing`
resolves ICA_FIT_SECONDS and ASR_CUTOFF at import time. Run one arm per
process and compare the JSON lines:

    ICA_FIT_SECONDS=300 ASR_CUTOFF=0  python src/sweep_ica_arms.py --recording 1_1
    ICA_FIT_SECONDS=0   ASR_CUTOFF=0  python src/sweep_ica_arms.py --recording 1_1
    ICA_FIT_SECONDS=0   ASR_CUTOFF=20 python src/sweep_ica_arms.py --recording 1_1

The score that matters is the ICLabel brain-component count: more brain
components from the same data means a better decomposition.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="SEED_MYA")
    p.add_argument("--recording", required=True, help="CNT stem, e.g. 1_1")
    p.add_argument("--pipeline", default="v3_iclabel")
    p.add_argument("--label", default=None, help="name for this arm in the output")
    p.add_argument("--save-psd", type=Path, default=None,
                   help="write the cleaned-data PSD here, for the signal-preservation check")
    return p.parse_args()


def main():
    args = parse_args()
    import numpy as np
    from seed_family import preprocessing as fam
    from seed_vii import preprocessing as shared

    path = fam.data_path(args.dataset) / fam.CONFIG[args.dataset]["raw_subdir"] \
        / f"{args.recording}.cnt"
    started = time.time()
    raw = fam.read_cnt(path)
    duration = raw.n_times / raw.info["sfreq"]
    out = shared.preprocess_raw(
        raw, fam.CHANNEL_ORDER, pipeline=args.pipeline,
        montage_path=fam.MONTAGE_PATH,
    )
    labels = list(out["iclabel_labels"])
    probabilities = np.asarray(out["iclabel_probabilities"], dtype=float)
    brain = [i for i, l in enumerate(labels) if l == "brain"]
    fit_seconds = shared.ICA_FIT_SECONDS
    record = {
        "arm": args.label or f"fit{int(fit_seconds)}_asr{shared.ASR_CUTOFF:g}",
        "dataset": args.dataset,
        "recording": args.recording,
        "recording_seconds": round(duration, 1),
        "ica_fit_seconds": fit_seconds if fit_seconds > 0 else round(duration, 1),
        "asr_cutoff": shared.ASR_CUTOFF,
        "ica_method": shared.ICA_METHOD,
        "asr_variance_removed": out.get("asr_variance_removed"),
        "n_components": int(out["ica_n_components"]),
        "n_brain": len(brain),
        "mean_brain_probability": (
            round(float(np.mean(probabilities[brain])), 4) if brain else None),
        "n_removed": len(out["ica_components"]),
        "removed_variance": round(float(out["ica_removed_variance"]), 4),
        "n_bad_channels": len(out["bad_channels"]),
        "label_counts": {l: labels.count(l) for l in sorted(set(labels))},
        "wall_seconds": round(time.time() - started, 1),
    }
    if args.save_psd:
        # Channel-average Welch PSD of the cleaned analysis signal. The point is
        # not the ICA scores but whether real physiology survived: a pipeline
        # that strips artifact should leave the posterior alpha peak standing.
        cleaned = out["raw"]
        spectrum = cleaned.compute_psd(
            method="welch", fmin=1.0, fmax=45.0, n_fft=1024,
            picks="eeg", verbose=False)
        power, freqs = spectrum.get_data(return_freqs=True)
        db = 10 * np.log10(power)
        mean_db = db.mean(axis=0)

        def band(lo, hi):
            m = (freqs >= lo) & (freqs < hi)
            return float(mean_db[m].mean())

        alpha_m = (freqs >= 8) & (freqs <= 13)
        base_m = ((freqs >= 5) & (freqs < 7)) | ((freqs > 15) & (freqs <= 20))
        peak = float(mean_db[alpha_m].max() - mean_db[base_m].mean())
        args.save_psd.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_psd, freqs=freqs, mean_db=mean_db,
                            channel_db=db, arm=record["arm"],
                            recording=args.recording)
        record["alpha_peak_db"] = round(peak, 3)
        record["band_db"] = {n: round(band(lo, hi), 3) for n, (lo, hi) in
                             {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
                              "beta": (13, 30), "gamma": (30, 45)}.items()}
    print("SWEEP " + json.dumps(record))


if __name__ == "__main__":
    main()
