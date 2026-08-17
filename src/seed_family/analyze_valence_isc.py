"""Valence ISC/ISFC mixed models for SEED, SEED-france and SEED-germany.

Harmonized with the SEED-VII / SEED-V / SEED-IV neutral-inclusive analyses:
nonoverlapping 4-s log-relative-power windows, leave-one-subject-out ISFC,
Fisher transformation, and the same ten whole-scalp scalar outcomes (same-channel
ISC and absolute cross-channel |ISFC| per band), Holm-corrected across the ten.

Two departures are forced by the datasets themselves and are deliberate:

* The categories are valence (negative / neutral / positive), not discrete
  emotions, so this tests emotional-vs-neutral only. It cannot speak to the
  "sadness is lowest" half of the cross-dataset pattern.
* Every film is shown in all three sessions, so the clip variance component is
  keyed on film identity (`clip_id`) rather than the session-specific cell that
  ISC is computed within. Session remains a fixed effect and therefore absorbs
  the average repetition effect.
"""

import argparse
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=["SEED", "SEED-france", "SEED-germany"]
    )
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


args = parse_args()
os.environ["DATASET"] = args.dataset

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order
from seed_vii.analyze_all_video_mixed_effects import fit_family, long_outcome_table
from seed_vii.analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
    scalar_values,
)


# fit_outcome treats the first entry as the model's reference level, so the
# reference must lead this list and the formula is built from it. Neutral is the
# reference because the question these datasets can answer is emotional-vs-neutral.
VALENCE_ORDER = ["neutral", "negative", "positive"]
REFERENCE = VALENCE_ORDER[0]
FORMULA = (
    f"value ~ C(emotion, Treatment(reference='{REFERENCE}'))"
    " + C(session_id) + duration_z"
)
REDUCED_FORMULA = "value ~ C(session_id) + duration_z"


def default_preprocessed(dataset):
    return ROOT / f"derivatives/preprocessed/{dataset}_v2"


def default_output(dataset):
    return ROOT / f"derivatives/connectivity/{dataset}/valence_isc_preproc_v2"


def stimulus_table(metadata):
    """One row per session-specific clip cell, carrying its film identity."""
    columns = ["stimulus_id", "session_id", "trial_order", "clip_id", "valence"]
    table = (
        metadata[columns]
        .drop_duplicates("stimulus_id")
        .sort_values("stimulus_id")
        .reset_index(drop=True)
    )
    table = table.rename(columns={"valence": "emotion"})
    # Required by load_subject_stimulus_matrices; these datasets have no
    # intensity ranking, so rank is just position within the category.
    table["emotion_rank"] = table.groupby("emotion").cumcount() + 1
    table["reliable_high_segment_fraction"] = np.nan
    assert table["emotion"].isin(VALENCE_ORDER).all()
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
        # The clip variance component keys on the film, which repeats across
        # sessions; `cell_id` keeps the session-specific ISC cell for reference.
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
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z")
    ]


def extract(preprocessed_path, stimuli, subjects, output_path):
    cache_path = output_path / "extracted_outcomes.npz"
    metadata_path = output_path / "stimulus_metadata.csv"
    if cache_path.exists():
        with np.load(cache_path) as cache:
            return cache["isfc_scalar"], pd.read_csv(metadata_path)

    isfc, stimulus_metadata, exclusions = load_subject_stimulus_matrices(
        preprocessed_path, stimuli, subjects
    )
    isfc_z = np.arctanh(np.clip(np.moveaxis(isfc, 1, 0), -0.999999, 0.999999))
    isfc_scalar, _ = scalar_values(isfc_z)
    stimulus_metadata.to_csv(metadata_path, index=False)
    exclusions.to_csv(output_path / "excluded_subject_stimuli.csv", index=False)
    np.savez_compressed(cache_path, isfc_scalar=isfc_scalar)
    return isfc_scalar, stimulus_metadata


def main():
    dataset = args.dataset
    preprocessed_path = args.preprocessed_path or default_preprocessed(dataset)
    output_path = args.output_path or default_output(dataset)
    output_path.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(preprocessed_path / "metadata.csv")
    subjects = np.sort(metadata["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, dataset), dtype=str)
    assert len(channels) == 62, len(channels)

    stimuli = stimulus_table(metadata)
    print(
        f"{dataset}: {len(subjects)} participants, {len(stimuli)} session-clip "
        f"cells, {stimuli['clip_id'].nunique()} unique films",
        flush=True,
    )
    print(
        "  clips per valence: "
        f"{stimuli.drop_duplicates('clip_id')['emotion'].value_counts().to_dict()}",
        flush=True,
    )

    isfc_scalar, stimulus_metadata = extract(
        preprocessed_path, stimuli, subjects, output_path
    )
    base = observation_table(subjects, stimuli, stimulus_metadata)

    omnibus, means, posthoc = fit_family(
        base,
        isfc_scalar,
        scalar_metadata(),
        FORMULA,
        REDUCED_FORMULA,
        f"{dataset} valence ISFC",
        VALENCE_ORDER,
    )

    stimuli.to_csv(output_path / "all_stimuli.csv", index=False)
    omnibus.to_csv(output_path / "isfc_scalar_omnibus.csv", index=False)
    means.to_csv(output_path / "isfc_scalar_adjusted_means.csv", index=False)
    posthoc.to_csv(output_path / "isfc_scalar_posthoc.csv", index=False)
    long_outcome_table(base, isfc_scalar, scalar_metadata()).to_csv(
        output_path / "subject_stimulus_isfc_scalar.csv", index=False
    )
    print(
        omnibus[
            ["band", "metric", "n_observations", "likelihood_ratio_p", "holm_p"]
        ].to_string(index=False),
        flush=True,
    )
    print(f"\nWrote results to {output_path}", flush=True)


if __name__ == "__main__":
    main()
