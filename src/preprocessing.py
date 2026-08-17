import glob
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

# Avoid each worker trying to use many CPU threads internally.
# This makes parallel processing more stable on shared servers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA


# find all cnt files in the data folder

DATASET = os.environ.get("DATASET", "SEED")
DATA_PATH = os.path.join(os.getcwd(), "data", DATASET)
if DATASET == "SEED":
    RAW_EEG_PATH = os.path.join(DATA_PATH, f"{DATASET}_RAW_EEG")
else:
    RAW_EEG_PATH = os.path.join(DATA_PATH, "01-EEG-raw")

CNT_FILES = glob.glob(os.path.join(RAW_EEG_PATH, "*.cnt"))
CNT_FILES = sorted(
    CNT_FILES,
    key=lambda x: tuple(
        map(int, os.path.basename(x).replace(".cnt", "").split("_"))
    ),
)

print(f"Found {len(CNT_FILES)} cnt files in {RAW_EEG_PATH}")

# Parallel settings.
# Start with N_JOBS=1 because each CNT file is large.
# N_JOBS=2 was tested on this server and can hit the memory limit.
# Example:
#   N_JOBS=1 python ./src/preprocessing.py
# Test first few:
#   MAX_FILES=3 N_JOBS=1 python ./src/preprocessing.py
N_JOBS = int(os.environ.get("N_JOBS", "1"))
MAX_FILES = os.environ.get("MAX_FILES")
FILE_INDEX = os.environ.get("FILE_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID"))
if MAX_FILES is not None:
    CNT_FILES = CNT_FILES[: int(MAX_FILES)]
if FILE_INDEX is not None:
    # FILE_INDEX / SLURM_ARRAY_TASK_ID is 1-based: 1 means first CNT file.
    CNT_FILES = [CNT_FILES[int(FILE_INDEX) - 1]]

OUTPUT_DATASET = os.environ.get("OUTPUT_DATASET", DATASET)
OUTPUT_PATH = os.path.join(
    os.getcwd(),
    "derivatives",
    "preprocessed",
    OUTPUT_DATASET,
)
EPOCH_PATH = os.path.join(OUTPUT_PATH, "epochs")
METADATA_PARTS_PATH = os.path.join(OUTPUT_PATH, "metadata_parts")
os.makedirs(EPOCH_PATH, exist_ok=True)
os.makedirs(METADATA_PARTS_PATH, exist_ok=True)


# important channels
EOG_CHANNELS = ["VEOG", "HEOG"]
MASTOID_CHANNELS = ["M1", "M2"]
EEG_CHANNEL_ORDER = [
    "FP1", "FPZ", "FP2", "AF3", "AF4",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    "CB1", "O1", "OZ", "O2", "CB2",
]

# 256 Hz is enough after low-pass filtering at 50 Hz, and it saves a lot of RAM.
RESAMPLE_SFREQ = 256

# Fit ICA on the first few minutes to make it faster.
# Set ICA_FIT_SECONDS=0 to fit ICA on the full file.
ICA_FIT_SECONDS = float(os.environ.get("ICA_FIT_SECONDS", "300"))
ICA_MAX_ITER = int(os.environ.get("ICA_MAX_ITER", "1000"))
ICA_REMOVE_MUSCLE = os.environ.get("ICA_REMOVE_MUSCLE", "1") == "1"
ICA_MUSCLE_THRESHOLD = float(os.environ.get("ICA_MUSCLE_THRESHOLD", "0.5"))

# Detect bad EEG channels before average reference.
# A channel is marked bad if its std is much larger than the median EEG channel std.
BAD_CHANNEL_STD_MULT = float(os.environ.get("BAD_CHANNEL_STD_MULT", "8"))


EMOTION_NAMES = {0: "sad", 1: "neutral", 2: "happy"}


def read_table_from_excel(path, sheet_name):
    table = pd.read_excel(path, sheet_name=sheet_name, header=None)
    table = table.dropna(how="all").reset_index(drop=True)
    header_index = table.index[
        table.apply(
            lambda row: (
                row.astype(str)
                .str.strip()
                .str.contains("No.", regex=False)
                .any()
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
    # epoch start/end samples from the original 1000 Hz recording
    # these are the real EEG movie clip boundaries
    with open(os.path.join(DATA_PATH, "time.txt"), "r") as f:
        time_text = f.read()

    start_points = list(map(
        int,
        re.search(r"start_point_list\s*=\s*\[([^\]]+)\]", time_text)
        .group(1)
        .split(","),
    ))
    end_points = list(map(
        int,
        re.search(r"end_point_list\s*=\s*\[([^\]]+)\]", time_text)
        .group(1)
        .split(","),
    ))

    # labels from stimulation file, in the same order as time.txt
    # Excel start/end times are source movie timestamps, NOT EEG epoch boundaries.
    stimulation = pd.read_excel(os.path.join(DATA_PATH, "SEED_stimulation.xlsx"))
    stimulation = (
        stimulation[stimulation["Label"].notna()]
        .head(15)
        .reset_index(drop=True)
    )
    labels = stimulation["Label"].astype(int).tolist()

    rows = []
    for trial_id, (start_sample, end_sample, label) in enumerate(
        zip(start_points, end_points, labels),
        start=1,
    ):
        rows.append({
            "trial": trial_id,
            "trial_order": trial_id,
            "source_trial": trial_id,
            "label": label,
            "source_label": label,
            "emotion": EMOTION_NAMES[label],
            "start_sample_1000hz": start_sample,
            "end_sample_1000hz": end_sample,
            "start_sec": start_sample / 1000,
            "end_sec": end_sample / 1000,
            "stimulus_name": np.nan,
            "arousal": np.nan,
            "pa": np.nan,
            "na": np.nan,
        })
    return rows


def load_cross_seed_trials(workbook_name, exp_sheet_name):
    info_path = os.path.join(DATA_PATH, workbook_name)
    exp_info = read_table_from_excel(info_path, exp_sheet_name)
    exp_info = exp_info[
        pd.to_numeric(exp_info["No. in stimuli"], errors="coerce").notna()
        & pd.to_numeric(exp_info["label"], errors="coerce").notna()
        & pd.to_numeric(exp_info["Trial Start second"], errors="coerce").notna()
        & pd.to_numeric(exp_info["Trial End second"], errors="coerce").notna()
    ].copy()
    exp_info = exp_info[
        ~exp_info.apply(
            lambda row: row.astype(str).str.strip().str.lower().eq("no use").any(),
            axis=1,
        )
    ].reset_index(drop=True)

    rows = []
    for trial_order, (_, row) in enumerate(exp_info.iterrows(), start=1):
        source_trial = int(row["No. in stimuli"])
        source_label = int(row["label"])
        label = source_label + 1
        start_sec = float(row["Trial Start second"])
        end_sec = float(row["Trial End second"])
        rows.append({
            "trial": source_trial,
            "trial_order": trial_order,
            "source_trial": source_trial,
            "label": label,
            "source_label": source_label,
            "emotion": EMOTION_NAMES[label],
            "start_sample_1000hz": int(round(start_sec * 1000)),
            "end_sample_1000hz": int(round(end_sec * 1000)),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "stimulus_name": row.get("film name", np.nan),
            "arousal": row.get("arousal", np.nan),
            "pa": row.get("PA", np.nan),
            "na": row.get("NA", np.nan),
        })
    return rows


def load_trials():
    if DATASET == "SEED":
        return load_seed_trials()
    if DATASET == "SEED-france":
        return load_cross_seed_trials("French_information .xlsx", "French_exp_info")
    if DATASET == "SEED-germany":
        return load_cross_seed_trials("German_information.xlsx", "German_exp_info")

    return load_seed_trials()


def load_seed_subject_info():
    # current file has: subject_id gender
    # if age is added later as third column, this code will save it too
    subject_info = {}
    with open(os.path.join(DATA_PATH, "subject-id-gender-seed.txt"), "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                subject_id = int(parts[0])
                gender = parts[1]
                age = parts[2] if len(parts) >= 3 else np.nan
                subject_info[subject_id] = {"gender": gender, "age": age}
    return subject_info


def load_cross_seed_subject_info(workbook_name, subject_sheet_name):
    info_path = os.path.join(DATA_PATH, workbook_name)
    sub_info = read_table_from_excel(info_path, subject_sheet_name)
    sub_info = sub_info[
        pd.to_numeric(sub_info["No."], errors="coerce").notna()
    ].copy()

    subject_info = {}
    for _, row in sub_info.iterrows():
        subject_id = int(row["No."])
        subject_info[subject_id] = {
            "gender": row["Gender"],
            "age": row["Age"],
        }
    return subject_info


def load_subject_info():
    if DATASET == "SEED":
        return load_seed_subject_info()
    if DATASET == "SEED-france":
        return load_cross_seed_subject_info("French_information .xlsx", "French_sub_info")
    if DATASET == "SEED-germany":
        return load_cross_seed_subject_info("German_information.xlsx", "German_sub_info")

    return load_seed_subject_info()


TRIALS = load_trials()
SUBJECT_INFO = load_subject_info()
print(f"Loaded {len(TRIALS)} usable trials for {DATASET}")


metadata_rows = []


def set_seed_montage(raw):
    # Use the Neuroscan polar coordinates supplied for this 64-channel cap.
    # CB1/CB2 are absent because the source table lists both as (0, 0),
    # which would incorrectly place them at CZ.
    montage_path = os.path.join(
        os.getcwd(), "config", "neuroscan_seed.locs"
    )
    neuroscan_montage = mne.channels.read_custom_montage(montage_path)
    neuroscan_positions = neuroscan_montage.get_positions()
    channel_positions = dict(neuroscan_positions["ch_pos"])

    # The 5% electrode-system nomenclature treats cerebellar Cb1/Cb2 as
    # alternative names for I1/I2. Use those positions only for CB1/CB2.
    standard_montage = mne.channels.make_standard_montage("standard_1005")
    standard_positions = standard_montage.get_positions()["ch_pos"]
    channel_positions["CB1"] = standard_positions["I1"].copy()
    channel_positions["CB2"] = standard_positions["I2"].copy()

    seed_montage = mne.channels.make_dig_montage(
        ch_pos=channel_positions,
        coord_frame=neuroscan_positions["coord_frame"],
    )
    raw.set_montage(seed_montage, on_missing="raise")
    print(f"Loaded Neuroscan montage: {montage_path}")
    print("Approximate montage positions used only for CB1=I1 and CB2=I2")


def detect_and_interpolate_bad_channels(raw):
    # Detect noisy channels using robust channel standard deviation.
    # This must happen before average reference, otherwise one bad channel
    # contaminates the reference and spreads noise to all EEG channels.
    eeg_raw = raw.copy().pick("eeg")
    eeg_data = eeg_raw.get_data()
    channel_stds = eeg_data.std(axis=1)
    median_std = np.median(channel_stds)

    bad_channels = [
        ch for ch, std in zip(eeg_raw.ch_names, channel_stds)
        if std > BAD_CHANNEL_STD_MULT * median_std
    ]

    raw.info["bads"] = bad_channels
    print(f"Bad channels detected: {bad_channels}")

    if len(bad_channels) > 0:
        raw.interpolate_bads(reset_bads=True, verbose=False)

    return bad_channels


def preprocess_cnt_file(cnt_file):
    print(f"\nReading {cnt_file}")

    subject_id, session_id = map(int, os.path.basename(cnt_file).replace(".cnt", "").split("_"))
    subject_name = f"sub-{subject_id:02d}"
    session_name = f"ses-{session_id:02d}"

    # SEED .cnt files work with read_raw_cnt, not read_raw_ant.
    # These recordings contain 32-bit samples. Reading them as int16 doubles
    # the apparent duration and corrupts the channel signals.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Could not parse meas date from the header.*",
            category=RuntimeWarning,
        )
        raw = mne.io.read_raw_cnt(
            cnt_file,
            preload=True,
            data_format="int32",
            recompute_n_samples=True,
            verbose=False,
        )

    print(f"Before preprocessing: ({len(raw.ch_names)}, {raw.n_times})")

    # Use conventional EOG names and mark them as EOG so ICA can use them.
    raw.rename_channels({"VEO": "VEOG", "HEO": "HEOG"})
    raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})

    # optional: M1 and M2 are mastoids, not scalp EEG for connectivity
    raw.set_channel_types({"M1": "misc", "M2": "misc"})

    # Map scalp channels to standard positions before interpolation.
    set_seed_montage(raw)

    # Enforce the official SEED channel order. Non-EEG channels remain after
    # these 62 channels and are removed before saving connectivity epochs.
    missing_channels = [
        channel for channel in EEG_CHANNEL_ORDER
        if channel not in raw.ch_names
    ]
    if missing_channels:
        raise ValueError(
            f"Missing expected SEED EEG channels: {missing_channels}"
        )
    non_eeg_channels = [
        channel for channel in raw.ch_names
        if channel not in EEG_CHANNEL_ORDER
    ]
    raw.reorder_channels(EEG_CHANNEL_ORDER + non_eeg_channels)

    # downsample first to reduce RAM before filtering and ICA
    raw.resample(RESAMPLE_SFREQ, verbose=False)

    # filter before ICA
    # MNE's default FIR filtering is zero-phase, which is appropriate for
    # later phase- and frequency-based connectivity analyses.
    raw.notch_filter(freqs=50, picks="eeg", phase="zero", verbose=False)
    raw.filter(
        l_freq=1.0,
        h_freq=50.0,
        picks="eeg",
        method="fir",
        phase="zero",
        verbose=False,
    )

    # detect and interpolate noisy EEG channels before average reference
    bad_channels = detect_and_interpolate_bad_channels(raw)

    # average reference, computed only over EEG channels
    # VEOG/HEOG are eog, M1/M2 are misc, so they are not included
    raw.set_eeg_reference(ref_channels="average", projection=False, verbose=False)

    # ICA for eye blink, eye movement, and muscle-artifact removal.
    ica = ICA(
        n_components=0.99,
        method="fastica",
        random_state=42,
        max_iter=ICA_MAX_ITER,
    )
    if ICA_FIT_SECONDS > 0:
        ica_raw = raw.copy().crop(tmin=0, tmax=ICA_FIT_SECONDS, include_tmax=False)
    else:
        ica_raw = raw

    ica.fit(ica_raw, picks="eeg", decim=5, verbose=False)

    eog_components = []
    for eog_channel in EOG_CHANNELS:
        inds, scores = ica.find_bads_eog(raw, ch_name=eog_channel, verbose=False,
                                         measure="correlation", threshold=0.5)
        eog_components.extend(inds)

    muscle_components = []
    if ICA_REMOVE_MUSCLE:
        muscle_components, muscle_scores = ica.find_bads_muscle(
            raw,
            threshold=ICA_MUSCLE_THRESHOLD,
            verbose=False,
        )

    ica.exclude = sorted(set(eog_components + muscle_components))
    print(f"ICA EOG components: {sorted(set(eog_components))}")
    print(f"ICA muscle components: {muscle_components}")
    print(f"ICA components removed: {ica.exclude}")

    raw = ica.apply(raw, verbose=False)

    # keep only scalp EEG channels for functional connectivity
    raw.pick("eeg")
    raw.reorder_channels(EEG_CHANNEL_ORDER)

    print(f"After preprocessing: ({len(raw.ch_names)}, {raw.n_times})")
    print(f"Remaining channels: {raw.ch_names}")

    file_metadata_rows = []

    # Segment into movie-clip epochs. Boundaries are recorded against the
    # original 1000 Hz files, but MNE crop uses seconds after resampling.
    for trial_info in TRIALS:
        trial_id = trial_info["trial"]
        label = trial_info["label"]
        emotion = trial_info["emotion"]
        start_sample = trial_info["start_sample_1000hz"]
        end_sample = trial_info["end_sample_1000hz"]
        start_sec = trial_info["start_sec"]
        end_sec = trial_info["end_sec"]

        trial = raw.copy().crop(tmin=start_sec, tmax=end_sec, include_tmax=False)
        data = trial.get_data()

        epoch_file = (
            f"{subject_name}_{session_name}_"
            f"trial-{trial_id:02d}_label-{label}_{emotion}.npy"
        )
        epoch_file_path = os.path.join(EPOCH_PATH, epoch_file)
        np.save(epoch_file_path, data)

        file_metadata_rows.append({
            "subject": subject_name,
            "subject_id": subject_id,
            "session": session_name,
            "session_id": session_id,
            "dataset": DATASET,
            "trial": trial_id,
            "trial_order": trial_info["trial_order"],
            "source_trial": trial_info["source_trial"],
            "label": label,
            "source_label": trial_info["source_label"],
            "emotion": emotion,
            "stimulus_name": trial_info["stimulus_name"],
            "arousal": trial_info["arousal"],
            "pa": trial_info["pa"],
            "na": trial_info["na"],
            "gender": SUBJECT_INFO.get(subject_id, {}).get("gender", np.nan),
            "age": SUBJECT_INFO.get(subject_id, {}).get("age", np.nan),
            "start_sample_1000hz": start_sample,
            "end_sample_1000hz": end_sample,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": end_sec - start_sec,
            "resampled_sfreq": RESAMPLE_SFREQ,
            "filter": "zero-phase FIR 1-50 Hz; 50 Hz notch",
            "ica_max_iter": ICA_MAX_ITER,
            "ica_remove_muscle": ICA_REMOVE_MUSCLE,
            "ica_muscle_threshold": ICA_MUSCLE_THRESHOLD,
            "montage": "Neuroscan polar coordinates",
            "montage_position_approximations": "CB1=I1;CB2=I2",
            "bad_channel_std_multiplier": BAD_CHANNEL_STD_MULT,
            "bad_channels_interpolated": ";".join(bad_channels),
            "n_bad_channels_interpolated": len(bad_channels),
            "ica_eog_components_removed": ";".join(
                map(str, sorted(set(eog_components)))
            ),
            "n_ica_eog_components_removed": len(set(eog_components)),
            "ica_muscle_components_removed": ";".join(
                map(str, muscle_components)
            ),
            "n_ica_muscle_components_removed": len(muscle_components),
            "ica_components_removed": ";".join(map(str, ica.exclude)),
            "n_ica_components_removed": len(ica.exclude),
            "n_channels": data.shape[0],
            "n_samples": data.shape[1],
            "epoch_file": os.path.join("epochs", epoch_file),
            "source_cnt": os.path.basename(cnt_file),
        })

    print(f"Saved {len(TRIALS)} epochs for {subject_name} {session_name}")
    return file_metadata_rows


# each subject has 3 sessions
# each session has 15 trials
# files are named as 1_1.cnt, 1_2.cnt, 1_3.cnt, ..., 15_3.cnt

print(f"Processing {len(CNT_FILES)} cnt files with N_JOBS={N_JOBS}")

if FILE_INDEX is not None:
    metadata_rows.extend(preprocess_cnt_file(CNT_FILES[0]))
    part_name = os.path.basename(CNT_FILES[0]).replace(".cnt", "_metadata.csv")
    metadata = pd.DataFrame(metadata_rows)
    metadata = metadata.sort_values(["subject_id", "session_id", "trial"]).reset_index(drop=True)
    metadata.to_csv(os.path.join(METADATA_PARTS_PATH, part_name), index=False)
    print(f"\nSaved metadata part: {os.path.join(METADATA_PARTS_PATH, part_name)}")
elif N_JOBS == 1:
    for cnt_file in CNT_FILES:
        metadata_rows.extend(preprocess_cnt_file(cnt_file))
else:
    with ProcessPoolExecutor(max_workers=N_JOBS) as executor:
        futures = [executor.submit(preprocess_cnt_file, cnt_file) for cnt_file in CNT_FILES]
        for future in as_completed(futures):
            metadata_rows.extend(future.result())


if FILE_INDEX is None:
    metadata = pd.DataFrame(metadata_rows)
    metadata = metadata.sort_values(["subject_id", "session_id", "trial"]).reset_index(drop=True)
    metadata.to_csv(os.path.join(OUTPUT_PATH, "metadata.csv"), index=False)
    print(f"\nSaved metadata: {os.path.join(OUTPUT_PATH, 'metadata.csv')}")
