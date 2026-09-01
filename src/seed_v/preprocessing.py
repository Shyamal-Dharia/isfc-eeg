import argparse
import os
from pathlib import Path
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

from psd_config import load_channel_order
from seed_vii import preprocessing as shared


DATA_PATH = ROOT / "data/SEED-V"
RAW_EEG_PATH = Path(
    os.environ.get(
        "SEED_V_RAW_PATH",
        "/scratch/shyamal/eeg/isfc-eeg/data/SEED-V/EEG_raw",
    )
)
MONTAGE_PATH = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
SOURCE_SFREQ = 1000.0
EMOTIONS = {0: "disgust", 1: "fear", 2: "sad", 3: "neutral", 4: "happy"}
SESSION_LABELS = {
    1: [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
    2: [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
    3: [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
}
SESSION_BOUNDARIES = {
    1: list(zip(
        [30, 132, 287, 555, 773, 982, 1271, 1628, 1730, 2025, 2227, 2435, 2667, 2932, 3204],
        [102, 228, 524, 742, 920, 1240, 1568, 1697, 1994, 2166, 2401, 2607, 2901, 3172, 3359],
    )),
    2: list(zip(
        [30, 299, 548, 646, 836, 1000, 1091, 1392, 1657, 1809, 1966, 2186, 2333, 2490, 2741],
        [267, 488, 614, 773, 967, 1059, 1331, 1622, 1777, 1908, 2153, 2302, 2428, 2709, 2817],
    )),
    3: list(zip(
        [30, 353, 478, 674, 825, 908, 1200, 1346, 1451, 1711, 2055, 2307, 2457, 2726, 2888],
        [321, 418, 643, 764, 877, 1147, 1284, 1418, 1679, 1996, 2275, 2425, 2664, 2857, 3066],
    )),
}


def parse_recording(path):
    subject_id, session_id, _ = path.stem.split("_")
    return int(subject_id), int(session_id)


def sorted_cnt_files():
    return sorted(RAW_EEG_PATH.glob("*.cnt"), key=parse_recording)


def validate_dataset(paths, channels):
    assert len(paths) == 48, f"Expected 48 CNT files, found {len(paths)}"
    assert len(channels) == 62, f"Expected 62 EEG channels, found {len(channels)}"
    assert {parse_recording(path) for path in paths} == {
        (subject, session)
        for subject in range(1, 17)
        for session in range(1, 4)
    }
    assert all(
        sorted(labels).count(label) == 3
        for labels in SESSION_LABELS.values()
        for label in EMOTIONS
    )
    assert all(
        len(SESSION_BOUNDARIES[session]) == 15
        and all(end > start for start, end in SESSION_BOUNDARIES[session])
        for session in SESSION_BOUNDARIES
    )
    print("Dataset check passed:")
    print("  16 participants x 3 sessions = 48 CNT files")
    print("  15 clips per session = 720 participant-video recordings")
    print("  45 session-specific clips, 9 per emotion, and 62 EEG channels")
    print("  Official SEED-V start/end timestamps define every clip")
    print("  VEO and HEO channels are available for EOG-informed ICA")


def read_raw(path, channels, session_id):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Could not parse meas date from the header.*",
            category=RuntimeWarning,
        )
        raw = mne.io.read_raw_cnt(
            path,
            preload=True,
            data_format="int32",
            recompute_n_samples=True,
            verbose=False,
        )
    assert raw.info["sfreq"] == SOURCE_SFREQ, (path, raw.info["sfreq"])
    assert raw.ch_names[:32] + raw.ch_names[33:42] + raw.ch_names[43:64] == list(channels)
    assert {"M1", "M2", "VEO", "HEO"}.issubset(raw.ch_names)
    assert raw.times[-1] >= SESSION_BOUNDARIES[session_id][-1][1], (
        path,
        raw.times[-1],
        SESSION_BOUNDARIES[session_id][-1][1],
    )
    return raw


def preprocess_cnt_file(path, channels, output_path, pipeline="v2"):
    subject_id, session_id = parse_recording(path)
    print(f"\nReading {path}", flush=True)
    raw = read_raw(path, channels, session_id)
    preprocessing = shared.preprocess_raw(
        raw,
        channels,
        pipeline=pipeline,
        montage_path=MONTAGE_PATH,
    )
    raw = preprocessing["raw"]

    print(f"Bad channels interpolated: {preprocessing['bad_channels']}")
    print(f"ICA EOG components: {preprocessing['eog_components']}")
    print("ICA ECG components: unavailable (no ECG channel)")
    print(f"ICA muscle components: {preprocessing['muscle_components']}")
    print(f"ICA components removed: {preprocessing['ica_components']}")

    qc_file = Path("qc") / f"{path.stem}_ica_scores.npz"
    ica_file = Path("qc") / f"{path.stem}-ica.fif"
    np.savez_compressed(
        output_path / qc_file,
        **preprocessing["ica_scores"],
        excluded=np.asarray(preprocessing["ica_components"]),
    )
    preprocessing["ica"].save(output_path / ica_file, overwrite=True, verbose=False)

    rows = []
    for trial_order, (start_sec, end_sec) in enumerate(
        SESSION_BOUNDARIES[session_id], start=1
    ):
        stimulus_id = (session_id - 1) * 15 + trial_order
        label = SESSION_LABELS[session_id][trial_order - 1]
        emotion = EMOTIONS[label]
        trial = raw.copy().crop(
            tmin=start_sec,
            tmax=end_sec,
            include_tmax=False,
        )
        data = trial.get_data()
        duration_sec = data.shape[1] / shared.RESAMPLE_SFREQ
        artifact_mask = shared.fixed_window_artifact_mask(data, shared.RESAMPLE_SFREQ)
        muscle_suspect_mask = shared.annotation_window_mask(
            preprocessing["muscle_suspect_annotations"],
            start_sec,
            len(artifact_mask),
        )

        stem = (
            f"sub-{subject_id:02d}_ses-{session_id:02d}_"
            f"stimulus-{stimulus_id:02d}_label-{label}_{emotion}"
        )
        epoch_file = Path("epochs") / f"{stem}.npy"
        artifact_mask_file = Path("artifact_masks") / f"{stem}_bad-amplitude-window.npy"
        muscle_mask_file = Path("artifact_masks") / f"{stem}_muscle-suspect-window.npy"
        np.save(output_path / epoch_file, data)
        np.save(output_path / artifact_mask_file, artifact_mask)
        np.save(output_path / muscle_mask_file, muscle_suspect_mask)

        rows.append({
            "subject": f"sub-{subject_id:02d}",
            "subject_id": subject_id,
            "session": f"ses-{session_id:02d}",
            "session_id": session_id,
            "dataset": "SEED-V",
            "preprocessing_version": (
                "v2_harmonized" if pipeline == "v2" else "v3_iclabel"
            ),
            "trial": stimulus_id,
            "trial_order": trial_order,
            "stimulus_id": stimulus_id,
            "label": label,
            "emotion": emotion,
            "start_sample_1000hz": int(start_sec * SOURCE_SFREQ),
            "end_sample_1000hz": int(end_sec * SOURCE_SFREQ),
            "start_sec": start_sec,
            "end_sec": end_sec,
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
            "bad_channels_high_variance": ";".join(preprocessing["bad_channel_reasons"]["high_variance"]),
            "bad_channels_flat": ";".join(preprocessing["bad_channel_reasons"]["flat"]),
            "bad_channels_kurtosis_correlation": ";".join(preprocessing["bad_channel_reasons"]["kurtosis_correlation"]),
            "ica_eog_components_removed": ";".join(map(str, preprocessing["eog_components"])),
            "n_ica_eog_components_removed": len(preprocessing["eog_components"]),
            "ica_ecg_components_suspect": ";".join(
                map(str, preprocessing["ecg_components"])
            ),
            "n_ica_ecg_components_suspect": len(preprocessing["ecg_components"]),
            "ica_muscle_components_removed": ";".join(map(str, preprocessing["muscle_components"])),
            "n_ica_muscle_components_removed": len(preprocessing["muscle_components"]),
            "ica_components_removed": ";".join(map(str, preprocessing["ica_components"])),
            "n_ica_components_removed": len(preprocessing["ica_components"]),
            "ica_n_components": preprocessing["ica_n_components"],
            "ica_variance_threshold": preprocessing["ica_variance_threshold"],
            "ica_removed_variance_ratio": preprocessing["ica_removed_variance"],
            "artifact_window_seconds": shared.CONTINUOUS_LABEL_INTERVAL_SEC,
            "artifact_peak_uv": shared.ARTIFACT_WINDOW_PEAK_UV,
            "artifact_flat_uv": shared.ARTIFACT_WINDOW_FLAT_UV,
            "n_bad_artifact_windows": int(artifact_mask.sum()),
            "n_artifact_windows": len(artifact_mask),
            "bad_artifact_window_fraction": float(artifact_mask.mean()) if len(artifact_mask) else 0.0,
            "artifact_mask_file": str(artifact_mask_file),
            "muscle_annotation_z_threshold": shared.MUSCLE_ANNOTATION_THRESHOLD,
            "n_muscle_suspect_windows": int(muscle_suspect_mask.sum()),
            "muscle_suspect_window_fraction": float(muscle_suspect_mask.mean()) if len(muscle_suspect_mask) else 0.0,
            "muscle_suspect_mask_file": str(muscle_mask_file),
            "ica_file": str(ica_file),
            "ica_scores_file": str(qc_file),
            "n_channels": data.shape[0],
            "n_samples": data.shape[1],
            "epoch_file": str(epoch_file),
            "source_cnt": path.name,
            "trial_source": "official SEED-V start/end timestamps",
        })

    metadata = pd.DataFrame(rows)
    metadata_file = output_path / "metadata_parts" / f"{path.stem}_metadata.csv"
    metadata.to_csv(metadata_file, index=False)
    print(f"Saved 15 epochs, artifact masks, and metadata to {output_path}")


def combine_metadata(output_path):
    parts = sorted((output_path / "metadata_parts").glob("*_metadata.csv"))
    assert len(parts) == 48, f"Expected 48 metadata parts, found {len(parts)}"
    metadata = pd.concat(map(pd.read_csv, parts), ignore_index=True)
    # Tasks completed before the one-component fallback was encountered used
    # the unchanged shared 0.99 setting and therefore lack this new audit field.
    metadata["ica_variance_threshold"] = metadata[
        "ica_variance_threshold"
    ].fillna(0.99)
    metadata = metadata.sort_values(
        ["subject_id", "session_id", "trial_order"]
    ).reset_index(drop=True)
    assert len(metadata) == 720
    assert metadata.groupby("stimulus_id")["subject_id"].nunique().eq(16).all()
    metadata.to_csv(output_path / "metadata.csv", index=False)
    print(f"Saved combined metadata to {output_path / 'metadata.csv'}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess SEED-V with the sequential SEED-VII v2 pipeline."
    )
    parser.add_argument(
        "--file-index",
        type=int,
        default=os.environ.get("FILE_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID")),
        help="Process one CNT file by 1-based participant/session order.",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--pipeline",
        choices=("v2", "v3_iclabel"),
        default=os.environ.get("PREPROCESSING_VERSION", "v2"),
    )
    parser.add_argument("--combine", action="store_true")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("PREPROCESSED_ROOT", ROOT / "derivatives/preprocessed")),
    )
    parser.add_argument(
        "--output-dataset",
        default=os.environ.get("PREPROCESSED_DATASET", "SEED_V_v2"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    paths = sorted_cnt_files()
    channels = load_channel_order(ROOT, "SEED-V").tolist()
    validate_dataset(paths, channels)
    output_path = args.output_root / args.output_dataset
    if args.check:
        return
    if args.combine:
        combine_metadata(output_path)
        return

    for directory in ("epochs", "artifact_masks", "metadata_parts", "qc"):
        (output_path / directory).mkdir(parents=True, exist_ok=True)
    selected_paths = paths
    if args.file_index is not None:
        assert 1 <= args.file_index <= len(paths)
        selected_paths = [paths[args.file_index - 1]]
    for path in selected_paths:
        preprocess_cnt_file(path, channels, output_path, args.pipeline)
    if args.file_index is None:
        combine_metadata(output_path)


if __name__ == "__main__":
    main()
