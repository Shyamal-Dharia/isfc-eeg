import argparse
import os
from pathlib import Path
import re
import sys


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import load_channel_order
from seed_vii import preprocessing as shared


DATA_PATH = ROOT / "data/SEED_IV"
RAW_EEG_PATH = DATA_PATH / "eeg_raw_data"
MONTAGE_PATH = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
SOURCE_SFREQ = 200.0
EMOTIONS = {0: "neutral", 1: "sad", 2: "fear", 3: "happy"}
SESSION_LABELS = {
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}


def parse_recording(path):
    return int(path.stem.split("_")[0]), int(path.parent.name)


def sorted_mat_files():
    return sorted(
        RAW_EEG_PATH.glob("*/*.mat"),
        key=lambda path: parse_recording(path),
    )


def trial_number(variable_name):
    match = re.search(r"eeg(\d+)$", variable_name)
    return int(match.group(1)) if match else None


def load_trials(path):
    matlab = loadmat(path)
    trials = {
        trial_number(name): values
        for name, values in matlab.items()
        if trial_number(name) is not None
    }
    assert sorted(trials) == list(range(1, 25)), path
    return [trials[index] for index in range(1, 25)]


def session_raw(path, channels):
    trials = load_trials(path)
    lengths = np.asarray([trial.shape[1] for trial in trials])
    cumulative_samples = np.concatenate(([0], np.cumsum(lengths)))
    boundaries = cumulative_samples / SOURCE_SFREQ
    data = np.concatenate(trials, axis=1)
    data *= 1e-6
    raw = mne.io.RawArray(
        data,
        mne.create_info(list(channels), SOURCE_SFREQ, "eeg"),
        verbose=False,
    )

    boundary_onsets = np.repeat(boundaries[1:-1], 2)
    raw.set_annotations(
        mne.Annotations(
            boundary_onsets,
            np.zeros(len(boundary_onsets)),
            ["BAD boundary", "EDGE boundary"] * (len(boundaries) - 2),
        )
    )
    return raw, boundaries, lengths


def preprocess_mat_file(path, channels, output_path, pipeline="v2"):
    subject_id, session_id = parse_recording(path)
    recording_stem = f"{path.stem}_session-{session_id}"
    print(f"\nReading {path}", flush=True)
    raw, boundaries, source_lengths = session_raw(path, channels)
    preprocessing = shared.preprocess_raw(
        raw,
        channels,
        pipeline=pipeline,
        montage_path=MONTAGE_PATH,
    )
    raw = preprocessing["raw"]

    print(f"Bad channels interpolated: {preprocessing['bad_channels']}")
    print("ICA EOG components: unavailable (no EOG channels)")
    print("ICA ECG components: unavailable (no ECG channel)")
    print(f"ICA muscle components: {preprocessing['muscle_components']}")
    print(f"ICA components removed: {preprocessing['ica_components']}")

    qc_file = Path("qc") / f"{recording_stem}_ica_scores.npz"
    ica_file = Path("qc") / f"{recording_stem}-ica.fif"
    np.savez_compressed(
        output_path / qc_file,
        **preprocessing["ica_scores"],
        excluded=np.asarray(preprocessing["ica_components"]),
    )
    preprocessing["ica"].save(
        output_path / ica_file,
        overwrite=True,
        verbose=False,
    )

    rows = []
    resampled_boundaries = np.rint(
        boundaries * shared.RESAMPLE_SFREQ
    ).astype(int)
    resampled_boundaries[-1] = raw.n_times
    for trial_order in range(1, 25):
        stimulus_id = (session_id - 1) * 24 + trial_order
        label = SESSION_LABELS[session_id][trial_order - 1]
        emotion = EMOTIONS[label]
        start_sample = resampled_boundaries[trial_order - 1]
        end_sample = resampled_boundaries[trial_order]
        data = raw.get_data(start=start_sample, stop=end_sample)
        duration_sec = data.shape[1] / shared.RESAMPLE_SFREQ

        artifact_mask = shared.fixed_window_artifact_mask(
            data,
            shared.RESAMPLE_SFREQ,
        )
        muscle_suspect_mask = shared.annotation_window_mask(
            preprocessing["muscle_suspect_annotations"],
            start_sample / shared.RESAMPLE_SFREQ,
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
            "dataset": "SEED_IV",
            "preprocessing_version": (
                "v2_harmonized" if pipeline == "v2" else "v3_iclabel"
            ),
            "trial": stimulus_id,
            "trial_order": trial_order,
            "stimulus_id": stimulus_id,
            "label": label,
            "emotion": emotion,
            "duration_sec": duration_sec,
            "source_sfreq": SOURCE_SFREQ,
            "resampled_sfreq": shared.RESAMPLE_SFREQ,
            "source_n_samples": int(source_lengths[trial_order - 1]),
            "filter": "zero-phase FIR 1-50 Hz; 50 Hz notch",
            "source_filter": "released SEED-IV 1-75 Hz signal",
            "montage": "SEED-VII channel_62_pos.locs; identical channel order",
            "asr_cutoff": shared.ASR_CUTOFF,
            "asr_variance_removed": preprocessing["asr_variance_removed"],
            "ica_method": shared.ICA_METHOD,
            "ica_fit_seconds": shared.ICA_FIT_SECONDS,
            "ica_fit_sampling": "uniform_chunks",
            "ica_fit_chunks": shared.ICA_FIT_CHUNKS,
            "ica_max_iter": shared.ICA_MAX_ITER,
            "eog_channels_available": False,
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
            # Empty under v2 (SEED-IV ships no EOG/ECG channels), but ICLabel
            # identifies ocular and cardiac components from topography and
            # spectrum, so report whatever the pipeline actually removed.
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
            "source_mat": str(path.relative_to(DATA_PATH)),
            "trial_source": "MATLAB trial array",
        })

    metadata = pd.DataFrame(rows)
    metadata_file = output_path / "metadata_parts" / f"{recording_stem}_metadata.csv"
    metadata.to_csv(metadata_file, index=False)
    print(f"Saved 24 epochs, artifact masks, and metadata to {output_path}")
    return metadata


def validate_dataset(paths, channels):
    assert len(paths) == 45, f"Expected 45 MAT files, found {len(paths)}"
    assert len(channels) == 62, f"Expected 62 EEG channels, found {len(channels)}"
    recordings = {parse_recording(path) for path in paths}
    assert recordings == {
        (subject, session)
        for subject in range(1, 16)
        for session in range(1, 4)
    }

    lengths = {}
    for path in paths:
        subject, session = parse_recording(path)
        entries = whosmat(path)
        assert len(entries) == 24, (path, len(entries))
        for name, shape, _ in entries:
            trial = trial_number(name)
            assert trial is not None and shape[0] == 62, (path, name, shape)
            lengths.setdefault((session, trial), {})[subject] = shape[1]
    assert all(
        len(subject_lengths) == 15 and len(set(subject_lengths.values())) == 1
        for subject_lengths in lengths.values()
    )
    assert all(
        sorted(labels).count(label) == 6
        for labels in SESSION_LABELS.values()
        for label in EMOTIONS
    )
    print("Dataset check passed:")
    print("  15 participants x 3 sessions = 45 MATLAB files")
    print("  24 trials per file = 1,080 participant-video recordings")
    print("  72 videos, 18 per emotion, and 62 EEG channels")
    print("  Every video has identical sample length across participants")
    print("  No EOG, ECG, mastoid, or other auxiliary channels are present")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess SEED-IV with the sequential SEED-VII v2 pipeline."
    )
    parser.add_argument(
        "--file-index",
        type=int,
        default=os.environ.get("FILE_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID")),
        help="Process one MATLAB file by 1-based participant/session order.",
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
            os.environ.get(
                "PREPROCESSED_ROOT",
                ROOT / "derivatives/preprocessed",
            )
        ),
    )
    parser.add_argument(
        "--output-dataset",
        default=os.environ.get("PREPROCESSED_DATASET", "SEED_IV_v2"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    paths = sorted_mat_files()
    channels = load_channel_order(ROOT, "SEED_IV").tolist()
    validate_dataset(paths, channels)
    if args.check:
        return

    output_path = args.output_root / args.output_dataset
    for directory in ("epochs", "artifact_masks", "metadata_parts", "qc"):
        (output_path / directory).mkdir(parents=True, exist_ok=True)

    selected_paths = paths
    if args.file_index is not None:
        assert 1 <= args.file_index <= len(paths)
        selected_paths = [paths[args.file_index - 1]]

    metadata = [
        preprocess_mat_file(path, channels, output_path, args.pipeline)
        for path in selected_paths
    ]
    if args.file_index is None:
        combined = pd.concat(metadata, ignore_index=True)
        combined = combined.sort_values(
            ["subject_id", "session_id", "trial_order"]
        ).reset_index(drop=True)
        combined.to_csv(output_path / "metadata.csv", index=False)
        print(f"Saved combined metadata to {output_path / 'metadata.csv'}")


if __name__ == "__main__":
    main()
