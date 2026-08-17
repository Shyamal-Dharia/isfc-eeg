"""Secondary neutral-inclusive SEED-IV model.

The locked SEED-IV replication modelled only the 54 non-neutral clips. The 18
neutral clips per emotion-balanced session are present in the v2 preprocessed
derivatives, so this script refits the whole-scalp ISC/|ISFC| scalar family with
neutral included, harmonized with the SEED-V and SEED-VII neutral-inclusive
sensitivities.

Leave-one-subject-out ISFC is computed independently within each stimulus, so
the 54 non-neutral outcomes are reused from the locked run's cache and only the
18 neutral clips are extracted here.
"""

import argparse
import os
from pathlib import Path
import sys


os.environ["DATASET"] = "SEED_IV"

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS
from seed_vii.analyze_all_video_mixed_effects import fit_family, long_outcome_table
from seed_vii.analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
    scalar_values,
)


EMOTIONS = ["sad", "fear", "happy"]
NEUTRAL_INCLUSIVE_EMOTIONS = EMOTIONS + ["neutral"]
LABELS = {
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}
LABEL_TO_EMOTION = {0: "neutral", 1: "sad", 2: "fear", 3: "happy"}
FORMULA = (
    "value ~ C(emotion, Treatment(reference='sad'))"
    " + C(session_id) + duration_z"
)
REDUCED_FORMULA = "value ~ C(session_id) + duration_z"
DEFAULT_PREPROCESSED_PATH = ROOT / "derivatives/preprocessed/SEED_IV_v2"
DEFAULT_OUTPUT_PATH = (
    ROOT / "derivatives/connectivity/SEED_IV/all_video_replication_preproc_v2"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Refit the SEED-IV scalar ISFC family with neutral clips."
    )
    parser.add_argument(
        "--preprocessed-path", type=Path, default=DEFAULT_PREPROCESSED_PATH
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def stimulus_table(emotions):
    """Clips for `emotions`, ordered by session then trial, as the locked run."""
    rows = []
    ranks = {emotion: 0 for emotion in emotions}
    for session_id, labels in LABELS.items():
        for trial_order, label in enumerate(labels, start=1):
            emotion = LABEL_TO_EMOTION[label]
            if emotion not in emotions:
                continue
            ranks[emotion] += 1
            rows.append({
                "stimulus_id": (session_id - 1) * 24 + trial_order,
                "session_id": session_id,
                "trial_order": trial_order,
                "emotion": emotion,
                "emotion_rank": ranks[emotion],
                "reliable_high_segment_fraction": np.nan,
            })
    table = pd.DataFrame(rows)
    assert table["emotion"].value_counts().to_dict() == {
        emotion: 18 for emotion in emotions
    }
    return table


def observation_table(subjects, stimuli, stimulus_metadata):
    stimulus = stimuli.merge(
        stimulus_metadata[["stimulus_id", "n_subjects", "n_4s_windows"]],
        on="stimulus_id",
        validate="one_to_one",
    )
    assert stimulus["stimulus_id"].tolist() == stimuli["stimulus_id"].tolist()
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
    table["duration_z"] = (
        table["n_4s_windows"] - table["n_4s_windows"].mean()
    ) / table["n_4s_windows"].std()
    table["all_observations"] = 1
    return table


def extract_neutral(preprocessed_path, stimuli, subjects, output_path):
    cache_path = output_path / "neutral_only_extracted_outcomes.npz"
    metadata_path = output_path / "neutral_only_stimulus_metadata.csv"
    exclusions_path = output_path / "neutral_only_excluded_subject_stimuli.csv"
    if cache_path.exists():
        with np.load(cache_path) as cache:
            return cache["isfc_scalar"], pd.read_csv(metadata_path)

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
    return isfc_scalar, stimulus_metadata


def scalar_metadata():
    return [
        {"band": band, "metric": metric}
        for band in BANDS
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z")
    ]


def main():
    args = parse_args()
    metadata = pd.read_csv(args.preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())

    nonneutral = stimulus_table(EMOTIONS)
    neutral = stimulus_table(["neutral"])

    with np.load(args.output_path / "extracted_outcomes.npz") as cache:
        nonneutral_scalar = cache["isfc_scalar"]
    nonneutral_metadata = pd.read_csv(
        args.output_path / "stimulus_metadata.csv"
    )
    assert nonneutral_scalar.shape[1] == len(nonneutral), nonneutral_scalar.shape

    neutral_scalar, neutral_metadata = extract_neutral(
        args.preprocessed_path, neutral, subjects, args.output_path
    )

    stimuli = pd.concat([nonneutral, neutral], ignore_index=True)
    isfc_scalar = np.concatenate([nonneutral_scalar, neutral_scalar], axis=1)
    stimulus_metadata = pd.concat(
        [nonneutral_metadata, neutral_metadata], ignore_index=True
    )
    assert isfc_scalar.shape[1] == len(stimuli) == 72, isfc_scalar.shape

    base = observation_table(subjects, stimuli, stimulus_metadata)
    omnibus, means, posthoc = fit_family(
        base,
        isfc_scalar,
        scalar_metadata(),
        FORMULA,
        REDUCED_FORMULA,
        "SEED-IV neutral-inclusive ISFC",
        NEUTRAL_INCLUSIVE_EMOTIONS,
    )

    stimuli.to_csv(
        args.output_path / "all_neutral_inclusive_stimuli.csv", index=False
    )
    omnibus.to_csv(
        args.output_path / "neutral_inclusive_isfc_scalar_omnibus.csv",
        index=False,
    )
    means.to_csv(
        args.output_path / "neutral_inclusive_isfc_scalar_adjusted_means.csv",
        index=False,
    )
    posthoc.to_csv(
        args.output_path / "neutral_inclusive_isfc_scalar_posthoc.csv",
        index=False,
    )
    long_outcome_table(base, isfc_scalar, scalar_metadata()).to_csv(
        args.output_path / "neutral_inclusive_subject_stimulus_isfc_scalar.csv",
        index=False,
    )
    print(
        omnibus[["band", "metric", "n_observations", "likelihood_ratio_p", "holm_p"]]
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
