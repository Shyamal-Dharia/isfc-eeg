"""v2 preprocessing for SEED, SEED-france, SEED-germany and SEED-MYA.

These three datasets were previously only available under the v1 pipeline, which
cannot be pooled with the harmonized SEED-VII / SEED-V / SEED-IV models. This
module runs the identical sequential v2 sequence from `seed_vii.preprocessing`
(256 Hz resample, 50 Hz notch, zero-phase 1-50 Hz FIR, robust bad-channel
detection and interpolation, average reference, FastICA with EOG and muscle
component removal, 4-s amplitude-window censoring) over the raw CNT recordings.

Two dataset facts differ from SEED-IV/V/VII and are recorded in the metadata:

* The emotion labels are valence categories, not discrete emotions. The source
  labels are -1/0/+1 = negative/neutral/positive; the historical column names
  sad/neutral/happy are kept for continuity but `valence` states the construct.
* The same film clips are shown in every session, so `clip_id` (film identity)
  and `stimulus_id` (session-specific cell used for ISC extraction) differ.
  Clip-level random effects must key on `clip_id`.

SEED-MYA joins the same v2/v3 sequence but differs from the other three on both
counts above, so it takes its own trial loader:

* Clip boundaries come from the CNT trigger markers rather than a workbook or
  `time.txt`; the dataset ships no information workbook at all.
* Each session shows its own 15 films (45 in total), so `clip_id` is
  session-scoped and equals `stimulus_id` here.
"""

import argparse
import os
from pathlib import Path
import re
import sys
import warnings


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from seed_vii import preprocessing as shared


# The SEED-VII montage carries all 62 channels in the identical order used by
# this family, so the harmonized layout is reused rather than the v1 Neuroscan
# montage that approximated CB1/CB2 from the 10-05 system.
MONTAGE_PATH = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
SOURCE_SFREQ = 1000.0
EMOTION_NAMES = {0: "sad", 1: "neutral", 2: "happy"}
VALENCE_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
CHANNEL_ORDER = [
    "FP1", "FPZ", "FP2", "AF3", "AF4",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    "CB1", "O1", "OZ", "O2", "CB2",
]

CONFIG = {
    "SEED": {
        "raw_subdir": "SEED_RAW_EEG",
        "n_trials": 15,
        "n_recordings": 45,
        "workbook": None,
    },
    "SEED-france": {
        "raw_subdir": "01-EEG-raw",
        "n_trials": 21,
        "n_recordings": 24,
        "workbook": ("French_information .xlsx", "French_exp_info", "French_sub_info"),
    },
    "SEED-germany": {
        "raw_subdir": "01-EEG-raw",
        "n_trials": 18,
        "n_recordings": 20,
        "workbook": ("German_information.xlsx", "German_exp_info", "German_sub_info"),
    },
    "SEED_MYA": {
        "raw_subdir": "Myanmar/01-EEG-raw",
        "n_trials": 15,
        "n_recordings": 60,
        "workbook": None,
    },
}

# SEED-MYA ships no information workbook, so the clip order is taken from the
# released DE features: every one of the 60 recordings carries the identical
# sequence, five each of positive/neutral/negative. Source labels follow the
# SEED -1/0/+1 convention (confirmed by the authors' `label_list ... + 1`), so
# these are already shifted to the 0/1/2 convention used here.
MYA_LABEL_SEQUENCE = [2, 1, 0] * 5


def data_path(dataset):
    return ROOT / "data" / dataset


def sorted_cnt_files(dataset):
    raw_path = data_path(dataset) / CONFIG[dataset]["raw_subdir"]
    return sorted(
        raw_path.glob("*.cnt"),
        key=lambda path: tuple(map(int, path.stem.split("_"))),
    )


def read_table_from_excel(path, sheet_name):
    table = pd.read_excel(path, sheet_name=sheet_name, header=None)
    table = table.dropna(how="all").reset_index(drop=True)
    header_index = table.index[
        table.apply(
            lambda row: (
                row.astype(str).str.strip().str.contains("No.", regex=False).any()
            ),
            axis=1,
        )
    ][0]
    columns = [
        str(value).strip() if pd.notna(value) else ""
        for value in table.iloc[header_index]
    ]
    rows = table.iloc[header_index + 1:].copy()
    rows.columns = columns
    return rows.dropna(how="all").reset_index(drop=True)


def load_seed_trials():
    """SEED clip boundaries come from time.txt, in original 1000 Hz samples."""
    time_text = (data_path("SEED") / "time.txt").read_text()
    start_points = [
        int(value)
        for value in re.search(
            r"start_point_list\s*=\s*\[([^\]]+)\]", time_text
        ).group(1).split(",")
    ]
    end_points = [
        int(value)
        for value in re.search(
            r"end_point_list\s*=\s*\[([^\]]+)\]", time_text
        ).group(1).split(",")
    ]
    stimulation = pd.read_excel(data_path("SEED") / "SEED_stimulation.xlsx")
    labels = (
        stimulation[stimulation["Label"].notna()]
        .head(15)["Label"]
        .astype(int)
        .tolist()
    )
    return [
        {
            "trial": index,
            "trial_order": index,
            "source_trial": index,
            "label": label,
            "source_label": label,
            "start_sec": start / 1000,
            "end_sec": end / 1000,
            "stimulus_name": np.nan,
            "arousal": np.nan,
            "pa": np.nan,
            "na": np.nan,
        }
        for index, (start, end, label) in enumerate(
            zip(start_points, end_points, labels), start=1
        )
    ]


def load_cross_seed_trials(dataset):
    workbook, exp_sheet, _ = CONFIG[dataset]["workbook"]
    exp_info = read_table_from_excel(data_path(dataset) / workbook, exp_sheet)
    numeric = ["No. in stimuli", "label", "Trial Start second", "Trial End second"]
    exp_info = exp_info[
        np.logical_and.reduce(
            [pd.to_numeric(exp_info[column], errors="coerce").notna()
             for column in numeric]
        )
    ].copy()
    exp_info = exp_info[
        ~exp_info.apply(
            lambda row: row.astype(str).str.strip().str.lower().eq("no use").any(),
            axis=1,
        )
    ].reset_index(drop=True)

    rows = []
    for trial_order, (_, row) in enumerate(exp_info.iterrows(), start=1):
        source_label = int(row["label"])
        rows.append({
            "trial": int(row["No. in stimuli"]),
            "trial_order": trial_order,
            "source_trial": int(row["No. in stimuli"]),
            # Source labels are -1/0/+1; shift to the 0/1/2 convention.
            "label": source_label + 1,
            "source_label": source_label,
            "start_sec": float(row["Trial Start second"]),
            "end_sec": float(row["Trial End second"]),
            "stimulus_name": row.get("film name", np.nan),
            "arousal": row.get("arousal", np.nan),
            "pa": row.get("PA", np.nan),
            "na": row.get("NA", np.nan),
        })
    return rows


def load_mya_trials(path):
    """SEED-MYA clip boundaries come from the CNT trigger markers.

    This dataset ships no information workbook, but each recording carries 15
    '1' (clip onset) and 15 '2' (clip offset) markers. Two recordings (5_1 and
    18_2) carry one extra '1' before the first clip, so each offset is paired
    with the nearest preceding onset, which drops the stray marker. The
    resulting durations were checked against the released DE-feature label runs
    for all 60 recordings and agree to under one second, the 1-s windowing floor.

    Unlike the other members of this family the boundaries differ per recording,
    so this is called once per CNT file rather than once per dataset.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Could not parse meas date from the header.*",
            category=RuntimeWarning,
        )
        raw = mne.io.read_raw_cnt(
            path,
            preload=False,
            data_format="int32",
            recompute_n_samples=True,
            verbose=False,
        )
    annotations = raw.annotations
    onsets = np.sort(annotations.onset[annotations.description == "1"])
    offsets = np.sort(annotations.onset[annotations.description == "2"])
    n_trials = CONFIG["SEED_MYA"]["n_trials"]
    assert len(offsets) == n_trials, (path.stem, len(offsets))
    session_id = int(path.stem.split("_")[1])

    rows = []
    for trial_order, (end_sec, label) in enumerate(
        zip(offsets, MYA_LABEL_SEQUENCE), start=1
    ):
        preceding = onsets[onsets < end_sec]
        assert len(preceding), (path.stem, trial_order)
        rows.append({
            # SEED-MYA is the exception in this family: each session shows its
            # own 15 films (45 in total, confirmed by the clip durations
            # differing across sessions but not across subjects within one), so
            # film identity is session-scoped and clip_id equals stimulus_id.
            "trial": (session_id - 1) * n_trials + trial_order,
            "trial_order": trial_order,
            "source_trial": trial_order,
            "label": label,
            "source_label": label - 1,
            "start_sec": float(preceding[-1]),
            "end_sec": float(end_sec),
            "stimulus_name": np.nan,
            "arousal": np.nan,
            "pa": np.nan,
            "na": np.nan,
        })
    return rows


def load_trials(dataset, path=None):
    if dataset == "SEED":
        trials = load_seed_trials()
    elif dataset == "SEED_MYA":
        trials = load_mya_trials(path)
    else:
        trials = load_cross_seed_trials(dataset)
    assert len(trials) == CONFIG[dataset]["n_trials"], (
        dataset, len(trials), CONFIG[dataset]["n_trials"]
    )
    return trials


def load_subject_info(dataset):
    if dataset == "SEED":
        info = {}
        path = data_path("SEED") / "subject-id-gender-seed.txt"
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[int(parts[0])] = {
                    "gender": parts[1],
                    "age": parts[2] if len(parts) >= 3 else np.nan,
                }
        return info

    if CONFIG[dataset]["workbook"] is None:
        # SEED-MYA ships no subject table, so gender and age stay missing.
        return {}

    workbook, _, subject_sheet = CONFIG[dataset]["workbook"]
    table = read_table_from_excel(data_path(dataset) / workbook, subject_sheet)
    table = table[pd.to_numeric(table["No."], errors="coerce").notna()]
    return {
        int(row["No."]): {"gender": row["Gender"], "age": row["Age"]}
        for _, row in table.iterrows()
    }


def read_cnt(path):
    # These recordings store 32-bit samples. Reading them as int16 doubles the
    # apparent duration and corrupts the channels, so the format is explicit.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Could not parse meas date from the header.*",
            category=RuntimeWarning,
        )
        return mne.io.read_raw_cnt(
            path,
            preload=True,
            data_format="int32",
            recompute_n_samples=True,
            verbose=False,
        )


def preprocess_cnt_file(dataset, path, trials, subject_info, output_path,
                        pipeline="v2"):
    subject_id, session_id = map(int, path.stem.split("_"))
    recording_stem = f"{dataset}_{path.stem}"
    n_trials = CONFIG[dataset]["n_trials"]
    print(f"\nReading {path}", flush=True)

    raw = read_cnt(path)
    preprocessing = shared.preprocess_raw(
        raw,
        CHANNEL_ORDER,
        pipeline=pipeline,
        montage_path=MONTAGE_PATH,
    )
    raw = preprocessing["raw"]

    print(f"Bad channels interpolated: {preprocessing['bad_channels']}")
    print(f"ICA EOG components: {preprocessing['eog_components']}")
    print(f"ICA muscle components: {preprocessing['muscle_components']}")
    print(f"ICA components removed: {preprocessing['ica_components']}")

    qc_file = Path("qc") / f"{recording_stem}_ica_scores.npz"
    ica_file = Path("qc") / f"{recording_stem}-ica.fif"
    np.savez_compressed(
        output_path / qc_file,
        **preprocessing["ica_scores"],
        excluded=np.asarray(preprocessing["ica_components"]),
    )
    preprocessing["ica"].save(output_path / ica_file, overwrite=True, verbose=False)

    rows = []
    for trial in trials:
        trial_order = trial["trial_order"]
        label = trial["label"]
        emotion = EMOTION_NAMES[label]
        # stimulus_id indexes the session-specific cell that ISC is computed in;
        # clip_id is the film, which repeats across all three sessions.
        stimulus_id = (session_id - 1) * n_trials + trial_order
        clip_id = trial["trial"]

        # Match the v1 convention exactly: crop in seconds after resampling.
        segment = raw.copy().crop(
            tmin=trial["start_sec"],
            tmax=min(trial["end_sec"], raw.times[-1]),
            include_tmax=False,
        )
        data = segment.get_data()
        duration_sec = data.shape[1] / shared.RESAMPLE_SFREQ

        artifact_mask = shared.fixed_window_artifact_mask(
            data, shared.RESAMPLE_SFREQ
        )
        muscle_suspect_mask = shared.annotation_window_mask(
            preprocessing["muscle_suspect_annotations"],
            trial["start_sec"],
            len(artifact_mask),
        )

        stem = (
            f"sub-{subject_id:02d}_ses-{session_id:02d}_"
            f"stimulus-{stimulus_id:02d}_label-{label}_{emotion}"
        )
        epoch_file = Path("epochs") / f"{stem}.npy"
        artifact_mask_file = (
            Path("artifact_masks") / f"{stem}_bad-amplitude-window.npy"
        )
        muscle_mask_file = (
            Path("artifact_masks") / f"{stem}_muscle-suspect-window.npy"
        )
        np.save(output_path / epoch_file, data)
        np.save(output_path / artifact_mask_file, artifact_mask)
        np.save(output_path / muscle_mask_file, muscle_suspect_mask)

        rows.append({
            "subject": f"sub-{subject_id:02d}",
            "subject_id": subject_id,
            "session": f"ses-{session_id:02d}",
            "session_id": session_id,
            "dataset": dataset,
            "preprocessing_version": (
                "v2_harmonized" if pipeline == "v2" else "v3_iclabel"
            ),
            "trial": clip_id,
            "trial_order": trial_order,
            "stimulus_id": stimulus_id,
            "clip_id": clip_id,
            "label": label,
            "emotion": emotion,
            "valence": VALENCE_NAMES[label],
            "source_label": trial["source_label"],
            "stimulus_name": trial["stimulus_name"],
            "arousal": trial["arousal"],
            "pa": trial["pa"],
            "na": trial["na"],
            "gender": subject_info.get(subject_id, {}).get("gender", np.nan),
            "age": subject_info.get(subject_id, {}).get("age", np.nan),
            "start_sec": trial["start_sec"],
            "end_sec": trial["end_sec"],
            "duration_sec": duration_sec,
            "source_sfreq": SOURCE_SFREQ,
            "resampled_sfreq": shared.RESAMPLE_SFREQ,
            "filter": "zero-phase FIR 1-50 Hz; 50 Hz notch",
            "montage": "SEED-VII channel_62_pos.locs; identical channel order",
            "asr_cutoff": shared.ASR_CUTOFF,
            "asr_variance_removed": preprocessing["asr_variance_removed"],
            "ica_method": shared.ICA_METHOD,
            "ica_fit_seconds": shared.ICA_FIT_SECONDS,
            "ica_fit_sampling": "uniform_chunks",
            "ica_fit_chunks": shared.ICA_FIT_CHUNKS,
            "ica_max_iter": shared.ICA_MAX_ITER,
            "eog_channels_available": True,
            "ecg_channel_available": False,
            "bad_channel_std_multiplier": shared.BAD_CHANNEL_STD_MULT,
            "bad_channels_interpolated": ";".join(preprocessing["bad_channels"]),
            "n_bad_channels_interpolated": len(preprocessing["bad_channels"]),
            "bad_channels_high_variance": ";".join(
                preprocessing["bad_channel_reasons"]["high_variance"]
            ),
            "bad_channels_flat": ";".join(
                preprocessing["bad_channel_reasons"]["flat"]
            ),
            "bad_channels_kurtosis_correlation": ";".join(
                preprocessing["bad_channel_reasons"]["kurtosis_correlation"]
            ),
            "ica_eog_components_removed": ";".join(
                map(str, preprocessing["eog_components"])
            ),
            "n_ica_eog_components_removed": len(preprocessing["eog_components"]),
            "ica_ecg_components_suspect": ";".join(
                map(str, preprocessing["ecg_components"])
            ),
            "n_ica_ecg_components_suspect": len(preprocessing["ecg_components"]),
            "ica_muscle_components_removed": ";".join(
                map(str, preprocessing["muscle_components"])
            ),
            "n_ica_muscle_components_removed": len(
                preprocessing["muscle_components"]
            ),
            "ica_components_removed": ";".join(
                map(str, preprocessing["ica_components"])
            ),
            "n_ica_components_removed": len(preprocessing["ica_components"]),
            "ica_n_components": preprocessing["ica_n_components"],
            "ica_removed_variance_ratio": preprocessing["ica_removed_variance"],
            "artifact_window_seconds": shared.CONTINUOUS_LABEL_INTERVAL_SEC,
            "artifact_peak_uv": shared.ARTIFACT_WINDOW_PEAK_UV,
            "artifact_flat_uv": shared.ARTIFACT_WINDOW_FLAT_UV,
            "n_bad_artifact_windows": int(artifact_mask.sum()),
            "n_artifact_windows": len(artifact_mask),
            "bad_artifact_window_fraction": (
                float(artifact_mask.mean()) if len(artifact_mask) else 0.0
            ),
            "artifact_mask_file": str(artifact_mask_file),
            "muscle_annotation_z_threshold": shared.MUSCLE_ANNOTATION_THRESHOLD,
            "n_muscle_suspect_windows": int(muscle_suspect_mask.sum()),
            "muscle_suspect_window_fraction": (
                float(muscle_suspect_mask.mean())
                if len(muscle_suspect_mask)
                else 0.0
            ),
            "muscle_suspect_mask_file": str(muscle_mask_file),
            "ica_file": str(ica_file),
            "ica_scores_file": str(qc_file),
            "n_channels": data.shape[0],
            "n_samples": data.shape[1],
            "epoch_file": str(epoch_file),
            "source_cnt": str(path.relative_to(data_path(dataset))),
            "trial_source": {
                "SEED": "time.txt",
                "SEED_MYA": "CNT trigger markers",
            }.get(dataset, "exp_info workbook"),
        })

    metadata = pd.DataFrame(rows)
    metadata.to_csv(
        output_path / "metadata_parts" / f"{recording_stem}_metadata.csv",
        index=False,
    )
    print(f"Saved {len(rows)} epochs and metadata to {output_path}")
    return metadata


def validate_dataset(dataset, paths, trials):
    config = CONFIG[dataset]
    assert len(paths) == config["n_recordings"], (
        f"{dataset}: expected {config['n_recordings']} CNT files, found {len(paths)}"
    )
    assert len(trials) == config["n_trials"]
    counts = pd.Series([EMOTION_NAMES[t["label"]] for t in trials]).value_counts()
    print(f"Dataset check passed for {dataset}:")
    print(f"  {len(paths)} CNT recordings, {config['n_trials']} clips per session")
    print(f"  clips per valence category: {counts.to_dict()}")
    if dataset == "SEED_MYA":
        print("  each session shows its own 15 films (clip_id == stimulus_id)")
    else:
        print("  the same clips repeat in every session (clip_id != stimulus_id)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess the SEED family with the shared v2 pipeline."
    )
    parser.add_argument("--dataset", required=True, choices=sorted(CONFIG))
    parser.add_argument(
        "--file-index",
        type=int,
        default=os.environ.get("FILE_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID")),
        help="Process one CNT file by 1-based subject/session order.",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--pipeline",
        choices=("v2", "v3_iclabel"),
        default=os.environ.get("PREPROCESSING_VERSION", "v2"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            os.environ.get("PREPROCESSED_ROOT", ROOT / "derivatives/preprocessed")
        ),
    )
    parser.add_argument("--output-dataset", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = args.dataset
    paths = sorted_cnt_files(dataset)
    # SEED-MYA clip boundaries live in each recording's trigger channel, so its
    # trial table is rebuilt per file rather than once for the whole dataset.
    per_recording_trials = dataset == "SEED_MYA"
    trials = load_trials(dataset, paths[0] if per_recording_trials else None)
    validate_dataset(dataset, paths, trials)
    if args.check:
        return

    subject_info = load_subject_info(dataset)
    output_path = args.output_root / (args.output_dataset or f"{dataset}_v2")
    for directory in ("epochs", "artifact_masks", "metadata_parts", "qc"):
        (output_path / directory).mkdir(parents=True, exist_ok=True)

    selected = paths
    if args.file_index is not None:
        assert 1 <= args.file_index <= len(paths), args.file_index
        selected = [paths[args.file_index - 1]]

    metadata = [
        preprocess_cnt_file(
            dataset,
            path,
            load_trials(dataset, path) if per_recording_trials else trials,
            subject_info,
            output_path,
            args.pipeline,
        )
        for path in selected
    ]
    if args.file_index is None:
        combined = pd.concat(metadata, ignore_index=True).sort_values(
            ["subject_id", "session_id", "trial_order"]
        )
        combined.to_csv(output_path / "metadata.csv", index=False)
        print(f"Saved combined metadata to {output_path / 'metadata.csv'}")


if __name__ == "__main__":
    main()
