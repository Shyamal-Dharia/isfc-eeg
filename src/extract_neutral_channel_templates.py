"""Per-channel neutral ISFC templates for the cross-dataset beta ISC figure.

The locked runs cached per-channel emotion templates for the non-neutral
emotions only (SEED-IV/SEED-V `emotion_z`, SEED-VII `emotion_templates.npz`).
This script extracts the matching neutral template so beta same-channel ISC can
be shown on the scalp for every emotion, including neutral.

Run once per dataset; `DATASET` must be set before the shared helpers import.
"""

import argparse
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=["SEED_IV", "SEED_V", "SEED_VII"]
    )
    return parser.parse_args()


args = parse_args()
# The derivative directories use SEED_V, but DATASET names data/ where SEED-V is
# hyphenated; the locked analyses set the hyphenated form.
DATASET_ENV = {"SEED_IV": "SEED_IV", "SEED_V": "SEED-V", "SEED_VII": "SEED_VII"}
os.environ["DATASET"] = DATASET_ENV[args.dataset]

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seed_vii.analyze_top3_emotion_differences import load_subject_stimulus_matrices


CONNECTIVITY = ROOT / "derivatives/connectivity"
CONFIG = {
    "SEED_IV": {
        "preprocessed": ROOT / "derivatives/preprocessed/SEED_IV_v2",
        "output": CONNECTIVITY / "SEED_IV/all_video_replication_preproc_v2",
        "stimuli": "all_neutral_inclusive_stimuli.csv",
        "n_neutral": 18,
    },
    "SEED_V": {
        "preprocessed": ROOT / "derivatives/preprocessed/SEED_V_v2",
        "output": CONNECTIVITY / "SEED_V/all_video_replication_preproc_v2",
        "stimuli": "all_neutral_inclusive_stimuli.csv",
        "n_neutral": 9,
    },
    "SEED_VII": {
        "preprocessed": ROOT / "derivatives/preprocessed/SEED_VII_v2",
        "output": (
            CONNECTIVITY
            / "SEED_VII/all_video_mixed_effects_preproc_v2"
            / "sensitivities/neutral_inclusive"
        ),
        "stimuli": "all_80_stimuli.csv",
        "n_neutral": 8,
    },
}


def main():
    config = CONFIG[args.dataset]
    output_path = config["output"]
    cache_path = output_path / "neutral_channel_template.npz"
    if cache_path.exists():
        print(f"{args.dataset}: cached at {cache_path}", flush=True)
        return

    stimuli = pd.read_csv(output_path / config["stimuli"])
    neutral = stimuli[stimuli["emotion"] == "neutral"].reset_index(drop=True)
    assert len(neutral) == config["n_neutral"], len(neutral)

    metadata = pd.read_csv(config["preprocessed"] / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    print(
        f"{args.dataset}: {len(neutral)} neutral clips x {len(subjects)} subjects",
        flush=True,
    )

    matrices, stimulus_metadata, exclusions = load_subject_stimulus_matrices(
        config["preprocessed"], neutral, subjects
    )
    # (stimuli, subjects, ...) -> (subjects, stimuli, ...), then Fisher z.
    isfc_z = np.arctanh(
        np.clip(np.moveaxis(matrices, 1, 0), -0.999999, 0.999999)
    )
    # Average over the neutral clips within subject, as average_by_emotion does.
    neutral_z = np.nanmean(isfc_z, axis=1).astype(np.float32)
    assert neutral_z.shape[0] == len(subjects), neutral_z.shape

    np.savez_compressed(
        cache_path, neutral_z=neutral_z, subjects=subjects
    )
    stimulus_metadata.to_csv(
        output_path / "neutral_channel_template_stimulus_metadata.csv", index=False
    )
    exclusions.to_csv(
        output_path / "neutral_channel_template_exclusions.csv", index=False
    )
    print(
        f"{args.dataset}: wrote {cache_path} shape={neutral_z.shape} "
        f"exclusions={len(exclusions)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
