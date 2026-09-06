"""Per-participant-clip band-power features, the standard EEG emotion feature set.

The connectivity analyses need correlations; a classifier needs the underlying
per-channel band power. This extracts the mean log relative band power over
artifact-free 4-second windows, giving one 62-channel by 5-band vector per
participant-clip -- the same quantity differential entropy indexes, computed
from the same windows and censoring as everything else in the project.
"""

import argparse
import os
from pathlib import Path
import sys


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--version", default="v3_iclabel")
    return p.parse_args()


args = parse_args()
os.environ["DATASET"] = {"SEED_V": "SEED-V"}.get(args.dataset, args.dataset)

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS, load_channel_order
from extract_inter_subject_log_relative_psd_isc import windowed_log_relative_psd
from seed_vii.analyze_top3_emotion_differences import MAX_BAD_WINDOW_FRACTION

PRE = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed")
OUT = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/ICLABEL_COMPARISON")


def main():
    source = PRE / f"{args.dataset}_{args.version}"
    out = OUT / args.dataset / args.version
    out.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(source / "metadata.csv")
    channels = np.asarray(load_channel_order(ROOT, os.environ["DATASET"]), dtype=str)

    rows, features = [], []
    for row in metadata.itertuples(index=False):
        mask = np.load(source / row.artifact_mask_file).astype(bool)
        if mask.mean() > MAX_BAD_WINDOW_FRACTION:
            continue
        epoch = np.load(source / row.epoch_file)
        values = windowed_log_relative_psd(epoch, noverlap=0)   # (band, chan, win)
        n = min(values.shape[-1], len(mask))
        values, bad = values[..., :n], mask[:n]
        if (~bad).sum() == 0:
            continue
        features.append(np.nanmean(values[..., ~bad], axis=-1).astype(np.float32))
        rows.append({
            "subject_id": row.subject_id, "session_id": row.session_id,
            "stimulus_id": row.stimulus_id,
            "clip_id": getattr(row, "clip_id", row.stimulus_id),
            "emotion": row.emotion, "n_windows": int((~bad).sum()),
        })
        if len(rows) % 200 == 0:
            print(f"  {len(rows)} participant-clips", flush=True)

    table = pd.DataFrame(rows)
    array = np.stack(features)                                  # (obs, band, chan)
    table.to_csv(out / "bandpower_index.csv", index=False)
    np.savez_compressed(out / "bandpower_features.npz",
                        features=array,
                        bands=np.asarray(list(BANDS), dtype=object),
                        channels=channels)
    print(f"{args.dataset}: {array.shape[0]} participant-clips, "
          f"{array.shape[1]} bands x {array.shape[2]} channels, "
          f"{table.emotion.nunique()} classes")


if __name__ == "__main__":
    main()
