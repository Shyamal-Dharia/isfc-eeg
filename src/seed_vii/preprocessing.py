import argparse
import csv
import os
import warnings
from datetime import datetime, time
from pathlib import Path


# Keep numerical libraries from starting a thread pool inside a SLURM task.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from mne_icalabel import label_components
from scipy.io import loadmat
from scipy.stats import kurtosis


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "SEED_VII"
RAW_EEG_PATH = DATA_PATH / "EEG_raw"
SAVE_INFO_PATH = DATA_PATH / "save_info"
CONTINUOUS_LABEL_PATH = DATA_PATH / "continuous_labels"
RESAMPLE_SFREQ = 256
CONTINUOUS_LABEL_INTERVAL_SEC = 4.0
ICA_FIT_SECONDS = float(os.environ.get("ICA_FIT_SECONDS", "300"))
ICA_FIT_CHUNKS = int(os.environ.get("ICA_FIT_CHUNKS", "10"))
ICA_MAX_ITER = int(os.environ.get("ICA_MAX_ITER", "1000"))
# "infomax" is the extended-Infomax decomposition ICLabel was trained on.
# "amica" swaps in pamica's AMICA and exports it as an mne ICA, so ICLabel
# scores both the same way and only the decomposition differs.
ICA_METHOD = os.environ.get("ICA_METHOD", "infomax")
AMICA_DEVICE = os.environ.get("AMICA_DEVICE", "cuda")
AMICA_MAX_ITER = int(os.environ.get("AMICA_MAX_ITER", "2000"))
AMICA_N_MIX = int(os.environ.get("AMICA_N_MIX", "3"))
ICA_REMOVE_MUSCLE = os.environ.get("ICA_REMOVE_MUSCLE", "1") == "1"
ICA_MUSCLE_THRESHOLD = float(os.environ.get("ICA_MUSCLE_THRESHOLD", "0.8"))
BAD_CHANNEL_STD_MULT = float(os.environ.get("BAD_CHANNEL_STD_MULT", "8"))
BAD_CHANNEL_KURTOSIS_Z = float(os.environ.get("BAD_CHANNEL_KURTOSIS_Z", "6"))
BAD_CHANNEL_NEIGHBOR_CORR = float(
    os.environ.get("BAD_CHANNEL_NEIGHBOR_CORR", "0.4")
)
ICA_EYE_THRESHOLD = float(os.environ.get("ICA_EYE_THRESHOLD", "0.8"))
# ICLabel (pipeline "v3_iclabel"). ICLabel expects extended-Infomax components
# from average-referenced data filtered 1-100 Hz, so that variant fits and labels
# on a wideband copy and applies the resulting spatial filter to the 1-50 Hz
# analysis signal. Components whose most likely class is neither brain nor other
# are removed when that class probability reaches the threshold.
ICLABEL_HIGH_HZ = float(os.environ.get("ICLABEL_HIGH_HZ", "100"))
ICLABEL_THRESHOLD = float(os.environ.get("ICLABEL_THRESHOLD", "0.8"))
ICLABEL_KEEP = {"brain", "other"}
# ICLabel class strings as returned by mne-icalabel, mapped onto the metadata
# fields the existing wrappers already write.
ICLABEL_EYE = "eye blink"
ICLABEL_MUSCLE = "muscle artifact"
ICLABEL_HEART = "heart beat"
ARTIFACT_WINDOW_PEAK_UV = float(
    os.environ.get("ARTIFACT_WINDOW_PEAK_UV", "500")
)
ARTIFACT_WINDOW_FLAT_UV = float(
    os.environ.get("ARTIFACT_WINDOW_FLAT_UV", "0.5")
)
# Artifact Subspace Reconstruction, applied after the average reference and
# before ICA. 0 disables it (v2 / v3_iclabel). It repairs high-variance
# transients in place rather than rejecting the window, which mainly matters
# here because large bursts otherwise dominate the ICA solution. Chang, Hsu,
# Pion-Tonachini & Jung report 20-30 as the useful range when ASR is used as
# ICA preprocessing; the aggressive k=5 of clean_artifacts removes brain signal.
ASR_CUTOFF = float(os.environ.get("ASR_CUTOFF", "0"))
MUSCLE_ANNOTATION_THRESHOLD = float(
    os.environ.get("MUSCLE_ANNOTATION_THRESHOLD", "4")
)
EMOTION_CODES = {
    "disgust": 0,
    "fear": 1,
    "sad": 2,
    "neutral": 3,
    "happy": 4,
    "anger": 5,
    "surprise": 6,
}

# The dataset's example loader identifies these two recordings as having
# missing or inaccurate CNT triggers and supplies the recording start clocks.
CSV_TRIGGER_RECORDING_STARTS = {
    "14_20221015_1": time(14, 25, 34),
    "9_20221111_3": time(14, 1, 27),
}


def parse_recording_name(path):
    subject_id, date, session_id = path.stem.split("_")
    return int(subject_id), date, int(session_id)


def sorted_cnt_files():
    return sorted(
        RAW_EEG_PATH.glob("*.cnt"),
        key=lambda path: (
            parse_recording_name(path)[0],
            parse_recording_name(path)[2],
        ),
    )


def load_stimuli():
    table = pd.read_excel(
        DATA_PATH / "emotion_label_and_stimuli_order.xlsx",
        header=None,
    )
    stimuli = {}
    for row_index in range(0, len(table), 2):
        if table.iloc[row_index, 0] != "Video index":
            continue

        stimulus_ids = table.iloc[row_index, 1:].dropna().astype(int).tolist()
        emotions = (
            table.iloc[row_index + 1, 1:1 + len(stimulus_ids)]
            .str.strip()
            .str.lower()
            .tolist()
        )
        session_id = int(stimulus_ids[0] - 1) // 20 + 1
        for trial_order, (stimulus_id, emotion) in enumerate(
            zip(stimulus_ids, emotions),
            start=1,
        ):
            stimuli[stimulus_id] = {
                "stimulus_id": stimulus_id,
                "session_id": session_id,
                "trial_order": trial_order,
                "emotion": emotion,
                "label": EMOTION_CODES[emotion],
            }
    return stimuli


def load_subjects():
    table = pd.read_excel(DATA_PATH / "subject info.xlsx")
    return {
        int(row["No"]): {
            "gender": str(row["Sex"]).lower(),
            "age": int(row["Age"]),
            "e_value": float(row["E value"]),
            "p_value": float(row["P value"]),
            "n_value": float(row["N value"]),
            "l_value": float(row["L value"]),
        }
        for _, row in table.iterrows()
    }


def load_channel_order():
    table = pd.read_excel(
        DATA_PATH / "Channel Order.xlsx",
        sheet_name="Sheet1",
        header=None,
    )
    return table.iloc[:, 0].dropna().astype(str).tolist()


def load_feedback(recording_stem):
    path = SAVE_INFO_PATH / f"{recording_stem}_save_info.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    return [
        {
            "stimulus_file": row[1],
            "elicitation_score": float(row[2]),
        }
        for row in rows
    ]


def load_csv_trial_boundaries(recording_stem):
    path = SAVE_INFO_PATH / f"{recording_stem}_trigger_info.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

    event_types = [row[0] for row in rows]
    if event_types != [event for _ in range(20) for event in ("1", "2")]:
        raise ValueError(f"Unexpected trigger order in {path}")

    timestamps = [datetime.fromisoformat(row[1]) for row in rows]
    recording_start = datetime.combine(
        timestamps[0].date(),
        CSV_TRIGGER_RECORDING_STARTS[recording_stem],
    )
    return [
        (
            (timestamps[index] - recording_start).total_seconds(),
            (timestamps[index + 1] - recording_start).total_seconds(),
        )
        for index in range(0, len(timestamps), 2)
    ]


def load_trial_boundaries(raw, recording_stem):
    if recording_stem in CSV_TRIGGER_RECORDING_STARTS:
        return load_csv_trial_boundaries(recording_stem), "trigger_info_csv"

    events = [
        (float(onset), description)
        for onset, description in zip(
            raw.annotations.onset,
            raw.annotations.description,
        )
        if description in {"1", "2"}
    ]
    event_types = [description for _, description in events]
    if event_types != [event for _ in range(20) for event in ("1", "2")]:
        raise ValueError(f"Unexpected CNT trigger order in {recording_stem}.cnt")

    return [
        (events[index][0], events[index + 1][0])
        for index in range(0, len(events), 2)
    ], "cnt_annotations"


def robust_zscore(values):
    finite = np.isfinite(values)
    median = np.median(values[finite])
    scale = 1.4826 * np.median(np.abs(values[finite] - median))
    if scale == 0:
        scale = np.finfo(float).eps
    scores = np.full_like(values, np.nan, dtype=float)
    scores[finite] = (values[finite] - median) / scale
    return scores


def neighboring_channel_correlations(eeg, data):
    positions = np.array([channel["loc"][:3] for channel in eeg.info["chs"]])
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = np.corrcoef(data)
    scores = []
    for channel_index in range(len(eeg.ch_names)):
        neighbors = np.argsort(distances[channel_index])[1:5]
        values = correlations[channel_index, neighbors]
        scores.append(np.nanmedian(values) if np.any(np.isfinite(values)) else -1)
    return np.array(scores)


def find_bad_eeg_channels(raw, enhanced=False):
    eeg = raw.copy().pick("eeg")
    channel_stds = eeg.get_data().std(axis=1)
    median_std = np.median(channel_stds)
    reasons = {
        "high_variance": [
            channel
            for channel, std in zip(eeg.ch_names, channel_stds)
            if std > BAD_CHANNEL_STD_MULT * median_std
        ],
        "flat": [],
        "kurtosis_correlation": [],
    }
    if not enhanced:
        return reasons

    reasons["flat"] = [
        channel
        for channel, std in zip(eeg.ch_names, channel_stds)
        if std < median_std / BAD_CHANNEL_STD_MULT
    ]
    data = eeg.get_data()
    channel_kurtosis = np.full(len(eeg.ch_names), np.nan)
    nonflat = channel_stds > 0
    channel_kurtosis[nonflat] = kurtosis(
        data[nonflat],
        axis=1,
        fisher=False,
        bias=False,
    )
    kurtosis_outliers = (
        robust_zscore(channel_kurtosis) > BAD_CHANNEL_KURTOSIS_Z
    )
    poorly_correlated = (
        neighboring_channel_correlations(eeg, data)
        < BAD_CHANNEL_NEIGHBOR_CORR
    )
    reasons["kurtosis_correlation"] = [
        channel
        for channel, is_bad in zip(
            eeg.ch_names,
            kurtosis_outliers & poorly_correlated,
        )
        if is_bad
    ]
    return reasons


def detect_and_interpolate_bad_channels(raw, enhanced=False, qc_raw=None):
    reasons = find_bad_eeg_channels(
        raw if qc_raw is None else qc_raw,
        enhanced=enhanced,
    )
    bad_channels = sorted({
        channel
        for reason in ("high_variance", "flat")
        for channel in reasons[reason]
    })

    raw.info["bads"] = bad_channels
    if bad_channels:
        raw.interpolate_bads(reset_bads=True, verbose=False)
    return bad_channels, reasons


def representative_raw(raw, total_seconds, chunks=ICA_FIT_CHUNKS):
    duration = raw.n_times / raw.info["sfreq"]
    if total_seconds <= 0 or total_seconds >= duration:
        return raw

    chunk_seconds = total_seconds / chunks
    starts = np.linspace(0, duration - chunk_seconds, chunks)
    pieces = [
        raw.copy().crop(
            tmin=float(start),
            tmax=float(start + chunk_seconds),
            include_tmax=False,
        )
        for start in starts
    ]
    return mne.concatenate_raws(pieces, preload=True, verbose=False)


def apply_asr(signal, cutoff=None):
    """Clean `signal` in place with ASR; return the fraction of variance changed.

    Calibration segments are found by asrpy itself from the quietest parts of
    the recording, so this needs no separate rest block.
    """
    from asrpy import ASR

    cutoff = ASR_CUTOFF if cutoff is None else cutoff
    picks = mne.pick_types(signal.info, eeg=True)
    before = signal.get_data(picks=picks)
    asr = ASR(sfreq=float(signal.info["sfreq"]), cutoff=cutoff)
    asr.fit(signal, picks="eeg")
    cleaned = asr.transform(signal, picks="eeg")
    signal._data[picks] = cleaned.get_data(picks=picks)
    after = signal.get_data(picks=picks)
    denominator = np.var(before, axis=1)
    keep = denominator > 0
    if not np.any(keep):
        return 0.0
    return float(np.mean(1.0 - np.var(after, axis=1)[keep] / denominator[keep]))


def fit_amica(ica_raw, rank):
    """Fit AMICA on `ica_raw` and return it as an `mne.preprocessing.ICA`.

    pamica's wrapper exports the decomposition into a real MNE ICA object --
    orthonormal `pca_components_` plus the AMICA unmixing matrix -- so
    `label_components` scores it exactly as it scores the Infomax arm and the
    two are comparable. `pcakeep` sizes the model to the same data rank the
    Infomax arm uses. Unlike `ICA.fit(decim=5)` this consumes every sample,
    which is the setting AMICA is normally run at.
    """
    from pamica.mne_compat import AMICAICA
    from pamica.torch_impl.utils import setup_device

    # setup_device falls back to CPU when the requested accelerator is missing.
    # That is an ~8x slowdown with no other signal, so refuse it rather than
    # silently produce an arm whose cost cannot be compared.
    device = setup_device(AMICA_DEVICE)
    if AMICA_DEVICE != "cpu" and device.type == "cpu":
        raise RuntimeError(
            f"AMICA_DEVICE={AMICA_DEVICE!r} requested but resolved to CPU; "
            "no accelerator is visible to torch."
        )
    print(f"AMICA fitting on {device}", flush=True)

    amica = AMICAICA(
        n_models=1,
        n_mix=AMICA_N_MIX,
        random_state=42,
        device=device,
        verbose=False,
    )
    amica.fit(
        ica_raw,
        picks="eeg",
        pcakeep=int(rank),
        max_iter=AMICA_MAX_ITER,
    )
    if not amica.converged_:
        raise RuntimeError(f"AMICA fit degenerate: {amica.stop_reason_}")
    return amica.to_mne_ica()


def fixed_window_artifact_mask(data, sfreq):
    samples_per_window = int(round(CONTINUOUS_LABEL_INTERVAL_SEC * sfreq))
    n_windows = data.shape[1] // samples_per_window
    windows = data[:, :n_windows * samples_per_window].reshape(
        data.shape[0],
        n_windows,
        samples_per_window,
    )
    peak_to_peak = np.ptp(windows, axis=2)
    peak = ARTIFACT_WINDOW_PEAK_UV * 1e-6
    flat = ARTIFACT_WINDOW_FLAT_UV * 1e-6
    return np.any((peak_to_peak > peak) | (peak_to_peak < flat), axis=0)


def annotation_window_mask(annotations, start_sec, n_windows):
    window_starts = start_sec + np.arange(n_windows) * CONTINUOUS_LABEL_INTERVAL_SEC
    window_ends = window_starts + CONTINUOUS_LABEL_INTERVAL_SEC
    mask = np.zeros(n_windows, dtype=bool)
    for onset, duration, description in zip(
        annotations.onset,
        annotations.duration,
        annotations.description,
    ):
        if not description.lower().startswith("bad"):
            continue
        annotation_end = onset + duration
        mask |= (window_starts < annotation_end) & (window_ends > onset)
    return mask


def preprocess_raw(raw, channel_order, pipeline="v1", montage_path=None):
    rename = {
        source: target
        for source, target in {"VEO": "VEOG", "HEO": "HEOG"}.items()
        if source in raw.ch_names
    }
    if rename:
        raw.rename_channels(rename)
    channel_types = {
        channel: channel_type
        for channel, channel_type in {
            "VEOG": "eog",
            "HEOG": "eog",
            "ECG": "ecg",
            "M1": "misc",
            "M2": "misc",
        }.items()
        if channel in raw.ch_names
    }
    if channel_types:
        raw.set_channel_types(channel_types, on_unit_change="ignore")
    montage = mne.channels.read_custom_montage(
        montage_path or DATA_PATH / "src" / "channel_62_pos.locs"
    )
    raw.set_montage(montage, on_missing="raise")

    use_iclabel = pipeline == "v3_iclabel"
    enhanced = pipeline in ("v2", "v3_iclabel")

    raw.resample(RESAMPLE_SFREQ, verbose=False)
    raw.notch_filter(freqs=50, picks="eeg", phase="zero", verbose=False)
    # Snapshot before the analysis band-pass; ICLabel needs the wider band.
    wideband = raw.copy() if use_iclabel else None
    raw.filter(
        l_freq=1.0,
        h_freq=50.0,
        picks="eeg",
        method="fir",
        phase="zero",
        verbose=False,
    )

    channel_qc_raw = representative_raw(raw, ICA_FIT_SECONDS) if enhanced else None
    bad_channels, bad_channel_reasons = detect_and_interpolate_bad_channels(
        raw,
        enhanced=enhanced,
        qc_raw=channel_qc_raw,
    )
    raw.set_eeg_reference(
        ref_channels="average",
        projection=False,
        verbose=False,
    )
    asr_variance_removed = apply_asr(raw) if ASR_CUTOFF > 0 else float("nan")

    if use_iclabel:
        # Same bad channels, interpolation and average reference as the analysis
        # signal, but band-passed 1-ICLABEL_HIGH_HZ so ICLabel sees the spectral
        # range it was trained on.
        wideband.info["bads"] = list(bad_channels)
        if bad_channels:
            wideband.interpolate_bads(reset_bads=True, verbose=False)
        wideband.filter(
            l_freq=1.0,
            h_freq=ICLABEL_HIGH_HZ,
            picks="eeg",
            method="fir",
            phase="zero",
            verbose=False,
        )
        wideband.set_eeg_reference(
            ref_channels="average",
            projection=False,
            verbose=False,
        )
        if ASR_CUTOFF > 0:
            apply_asr(wideband)

    ica_raw = representative_raw(
        wideband if use_iclabel else raw, ICA_FIT_SECONDS
    ) if enhanced else raw
    if not enhanced and ICA_FIT_SECONDS > 0:
        ica_raw = raw.copy().crop(
            tmin=0,
            tmax=min(ICA_FIT_SECONDS, raw.times[-1]),
            include_tmax=False,
        )
    iclabel_labels = []
    iclabel_probabilities = []
    eog_components = []
    ecg_components = []
    muscle_components = []
    eog_scores = {"VEOG": np.array([]), "HEOG": np.array([])}
    ecg_scores = np.array([])
    muscle_scores = np.array([])

    if use_iclabel:
        # ICLabel expects an extended-Infomax decomposition. Fit at the data
        # rank: average reference removes one dimension and every interpolated
        # channel removes another, so a variance target would ask for components
        # the data cannot support.
        ica_variance_threshold = float("nan")
        n_eeg = len(mne.pick_types(ica_raw.info, eeg=True))
        # Interpolated channels are linear combinations of their neighbours and
        # the average reference removes one more dimension, so cap the estimate.
        rank_ceiling = n_eeg - len(bad_channels) - 1
        rank = min(
            int(mne.compute_rank(ica_raw, rank=None, verbose=False)["eeg"]),
            int(rank_ceiling),
        )
        if ICA_METHOD == "amica":
            ica = fit_amica(ica_raw, rank)
        else:
            ica = ICA(
                n_components=int(rank),
                method="infomax",
                fit_params=dict(extended=True),
                random_state=42,
                max_iter=ICA_MAX_ITER,
            )
            ica.fit(ica_raw, picks="eeg", decim=5, verbose=False)

        labelling = label_components(ica_raw, ica, method="iclabel")
        iclabel_labels = list(labelling["labels"])
        iclabel_probabilities = np.asarray(labelling["y_pred_proba"]).tolist()
        excluded = [
            index
            for index, (name, probability) in enumerate(
                zip(iclabel_labels, iclabel_probabilities)
            )
            if name not in ICLABEL_KEEP and probability >= ICLABEL_THRESHOLD
        ]
        # Report against the same metadata fields the v2 wrappers already write.
        chosen = set(excluded)
        eog_components = [i for i in chosen if iclabel_labels[i] == ICLABEL_EYE]
        muscle_components = [
            i for i in chosen if iclabel_labels[i] == ICLABEL_MUSCLE
        ]
        ecg_components = [i for i in chosen if iclabel_labels[i] == ICLABEL_HEART]
        ica.exclude = sorted(chosen)
    else:
        ica_variance_threshold = 0.99
        ica = ICA(
            n_components=ica_variance_threshold,
            method="fastica",
            random_state=42,
            max_iter=ICA_MAX_ITER,
        )
        try:
            ica.fit(ica_raw, picks="eeg", decim=5, verbose=False)
        except RuntimeError as error:
            if "threshold results in 1 component" not in str(error):
                raise
            # ponytail: MNE cannot fit one-component ICA; its documented remedy is
            # a higher variance target. This deterministic fallback changes no
            # recording whose 99% target already retains at least two components.
            ica_variance_threshold = 0.999
            ica = ICA(
                n_components=ica_variance_threshold,
                method="fastica",
                random_state=42,
                max_iter=ICA_MAX_ITER,
            )
            ica.fit(ica_raw, picks="eeg", decim=5, verbose=False)

        eog_components = []
        eog_scores = {"VEOG": np.array([]), "HEOG": np.array([])}
        for channel in ("VEOG", "HEOG"):
            if channel not in raw.ch_names:
                continue
            components, scores = ica.find_bads_eog(
                raw,
                ch_name=channel,
                measure="correlation",
                threshold=ICA_EYE_THRESHOLD,
                verbose=False,
            )
            eog_components.extend(components)
            eog_scores[channel] = scores

        ecg_components = []
        ecg_scores = np.array([])
        if enhanced and "ECG" in raw.ch_names:
            ecg_components, ecg_scores = ica.find_bads_ecg(
                raw,
                ch_name="ECG",
                method="correlation",
                measure="zscore",
                threshold="auto",
                verbose=False,
            )

        muscle_components = []
        muscle_scores = np.array([])
        if ICA_REMOVE_MUSCLE:
            muscle_components, muscle_scores = ica.find_bads_muscle(
                raw,
                threshold=ICA_MUSCLE_THRESHOLD,
                verbose=False,
            )

    if not use_iclabel:
        ica.exclude = sorted(set(eog_components + muscle_components))
    removed_variance = 0.0
    if ica.exclude:
        removed_variance = ica.get_explained_variance_ratio(
            ica_raw,
            components=ica.exclude,
            ch_type="eeg",
        )["eeg"]
    ica.apply(raw, verbose=False)
    raw.pick(channel_order)
    raw.reorder_channels(channel_order)

    muscle_suspect_annotations = mne.Annotations([], [], [])
    if enhanced:
        muscle_suspect_annotations, _ = mne.preprocessing.annotate_muscle_zscore(
            raw,
            threshold=MUSCLE_ANNOTATION_THRESHOLD,
            ch_type="eeg",
            filter_freq=(30, 45),
            verbose=False,
        )

    return {
        "raw": raw,
        "ica": ica,
        "ica_scores": {
            "eog_veog": eog_scores["VEOG"],
            "eog_heog": eog_scores["HEOG"],
            "ecg": ecg_scores,
            "muscle": muscle_scores,
            "iclabel_labels": np.asarray(iclabel_labels, dtype=object),
            "iclabel_probabilities": np.asarray(
                iclabel_probabilities, dtype=float
            ),
        },
        "bad_channels": bad_channels,
        "bad_channel_reasons": bad_channel_reasons,
        "eog_components": sorted(set(eog_components)),
        "ecg_components": ecg_components,
        "muscle_components": muscle_components,
        "ica_components": ica.exclude,
        "ica_n_components": ica.n_components_,
        "ica_variance_threshold": ica_variance_threshold,
        "ica_removed_variance": removed_variance,
        "asr_cutoff": ASR_CUTOFF,
        "asr_variance_removed": asr_variance_removed,
        "muscle_suspect_annotations": muscle_suspect_annotations,
        "iclabel_labels": iclabel_labels,
        "iclabel_probabilities": iclabel_probabilities,
    }


def preprocess_cnt_file(
    cnt_file,
    stimuli,
    subjects,
    channel_order,
    pipeline,
    output_path,
):
    subject_id, _, session_id = parse_recording_name(cnt_file)
    recording_stem = cnt_file.stem
    subject_name = f"sub-{subject_id:02d}"
    session_name = f"ses-{session_id:02d}"
    print(f"\nReading {cnt_file}")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Could not parse meas date from the header.*",
            category=RuntimeWarning,
        )
        raw = mne.io.read_raw_cnt(
            cnt_file,
            preload=True,
            data_format="auto",
            recompute_n_samples=True,
            verbose=False,
        )

    boundaries, trigger_source = load_trial_boundaries(raw, recording_stem)
    feedback = load_feedback(recording_stem)
    continuous_labels = loadmat(CONTINUOUS_LABEL_PATH / f"{subject_id}.mat")
    preprocessing = preprocess_raw(raw, channel_order, pipeline=pipeline)
    raw = preprocessing["raw"]

    print(f"Bad channels interpolated: {preprocessing['bad_channels']}")
    print(f"ICA EOG components: {preprocessing['eog_components']}")
    print(f"ICA ECG suspect components: {preprocessing['ecg_components']}")
    print(f"ICA muscle components: {preprocessing['muscle_components']}")
    print(f"ICA components removed: {preprocessing['ica_components']}")

    qc_file = ""
    ica_file = ""
    if pipeline in ("v2", "v3_iclabel"):
        qc_file = Path("qc") / f"{recording_stem}_ica_scores.npz"
        ica_file = Path("qc") / f"{recording_stem}-ica.fif"
        np.savez_compressed(
            output_path / qc_file,
            **preprocessing["ica_scores"],
            excluded=np.array(preprocessing["ica_components"]),
        )
        preprocessing["ica"].save(
            output_path / ica_file,
            overwrite=True,
            verbose=False,
        )

    metadata_rows = []
    for trial_order, ((start_sec, end_sec), trial_feedback) in enumerate(
        zip(boundaries, feedback),
        start=1,
    ):
        stimulus_id = (session_id - 1) * 20 + trial_order
        stimulus = stimuli[stimulus_id]
        label = stimulus["label"]
        emotion = stimulus["emotion"]
        label_values = continuous_labels[str(stimulus_id)].ravel()

        trial = raw.copy().crop(
            tmin=start_sec,
            tmax=end_sec,
            include_tmax=False,
        )
        data = trial.get_data()
        duration_sec = data.shape[1] / RESAMPLE_SFREQ
        labeled_duration_sec = len(label_values) * CONTINUOUS_LABEL_INTERVAL_SEC
        if labeled_duration_sec > duration_sec + CONTINUOUS_LABEL_INTERVAL_SEC:
            raise ValueError(
                f"Continuous labels exceed EEG duration for "
                f"{recording_stem} stimulus {stimulus_id}"
            )

        stem = (
            f"{subject_name}_{session_name}_stimulus-{stimulus_id:02d}_"
            f"label-{label}_{emotion}"
        )
        epoch_file = Path("epochs") / f"{stem}.npy"
        continuous_label_file = (
            Path("continuous_labels") / f"{stem}_continuous-label.npy"
        )
        np.save(output_path / epoch_file, data)
        np.save(output_path / continuous_label_file, label_values)

        artifact_mask_file = ""
        artifact_mask = np.zeros(0, dtype=bool)
        muscle_suspect_mask_file = ""
        muscle_suspect_mask = np.zeros(0, dtype=bool)
        if pipeline in ("v2", "v3_iclabel"):
            artifact_mask = fixed_window_artifact_mask(data, RESAMPLE_SFREQ)
            muscle_suspect_mask = annotation_window_mask(
                preprocessing["muscle_suspect_annotations"],
                start_sec,
                len(artifact_mask),
            )
            artifact_mask_file = (
                Path("artifact_masks") / f"{stem}_bad-amplitude-window.npy"
            )
            muscle_suspect_mask_file = (
                Path("artifact_masks") / f"{stem}_muscle-suspect-window.npy"
            )
            np.save(output_path / artifact_mask_file, artifact_mask)
            np.save(output_path / muscle_suspect_mask_file, muscle_suspect_mask)

        subject = subjects[subject_id]
        metadata_rows.append({
            "subject": subject_name,
            "subject_id": subject_id,
            "session": session_name,
            "session_id": session_id,
            "dataset": "SEED_VII",
            "preprocessing_version": pipeline,
            "trial": stimulus_id,
            "trial_order": trial_order,
            "stimulus_id": stimulus_id,
            "label": label,
            "emotion": emotion,
            "stimulus_file": trial_feedback["stimulus_file"],
            "elicitation_score": trial_feedback["elicitation_score"],
            "gender": subject["gender"],
            "age": subject["age"],
            "e_value": subject["e_value"],
            "p_value": subject["p_value"],
            "n_value": subject["n_value"],
            "l_value": subject["l_value"],
            "start_sample_1000hz": int(round(start_sec * 1000)),
            "end_sample_1000hz": int(round(end_sec * 1000)),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": duration_sec,
            "resampled_sfreq": RESAMPLE_SFREQ,
            "filter": "zero-phase FIR 1-50 Hz; 50 Hz notch",
            "continuous_label_interval_sec": CONTINUOUS_LABEL_INTERVAL_SEC,
            "n_continuous_labels": len(label_values),
            "labeled_duration_sec": labeled_duration_sec,
            "unlabeled_tail_sec": max(0.0, duration_sec - labeled_duration_sec),
            "continuous_label_min": label_values.min(),
            "continuous_label_max": label_values.max(),
            "asr_cutoff": ASR_CUTOFF,
            "asr_variance_removed": preprocessing["asr_variance_removed"],
            "ica_method": ICA_METHOD,
            "ica_fit_seconds": ICA_FIT_SECONDS,
            "ica_fit_sampling": (
                "uniform_chunks"
                if pipeline in ("v2", "v3_iclabel")
                else "recording_start"
            ),
            "ica_fit_chunks": (
                ICA_FIT_CHUNKS if pipeline in ("v2", "v3_iclabel") else 1
            ),
            "ica_max_iter": ICA_MAX_ITER,
            "ica_remove_muscle": ICA_REMOVE_MUSCLE,
            "ica_eye_threshold": ICA_EYE_THRESHOLD,
            "ica_muscle_threshold": ICA_MUSCLE_THRESHOLD,
            "montage": "SEED-VII channel_62_pos.locs",
            "bad_channel_std_multiplier": BAD_CHANNEL_STD_MULT,
            "bad_channels_interpolated": ";".join(
                preprocessing["bad_channels"]
            ),
            "n_bad_channels_interpolated": len(
                preprocessing["bad_channels"]
            ),
            "bad_channels_high_variance": ";".join(
                preprocessing["bad_channel_reasons"]["high_variance"]
            ),
            "bad_channels_flat": ";".join(
                preprocessing["bad_channel_reasons"]["flat"]
            ),
            "bad_channels_kurtosis_correlation": ";".join(
                preprocessing["bad_channel_reasons"]["kurtosis_correlation"]
            ),
            "n_bad_channels_kurtosis_correlation": len(
                preprocessing["bad_channel_reasons"]["kurtosis_correlation"]
            ),
            "ica_eog_components_removed": ";".join(
                map(str, preprocessing["eog_components"])
            ),
            "n_ica_eog_components_removed": len(
                preprocessing["eog_components"]
            ),
            "ica_ecg_components_suspect": ";".join(
                map(str, preprocessing["ecg_components"])
            ),
            "n_ica_ecg_components_suspect": len(
                preprocessing["ecg_components"]
            ),
            "ica_muscle_components_removed": ";".join(
                map(str, preprocessing["muscle_components"])
            ),
            "n_ica_muscle_components_removed": len(
                preprocessing["muscle_components"]
            ),
            "ica_components_removed": ";".join(
                map(str, preprocessing["ica_components"])
            ),
            "n_ica_components_removed": len(
                preprocessing["ica_components"]
            ),
            "ica_n_components": preprocessing["ica_n_components"],
            "ica_removed_variance_ratio": preprocessing["ica_removed_variance"],
            "artifact_window_seconds": CONTINUOUS_LABEL_INTERVAL_SEC,
            "artifact_peak_uv": ARTIFACT_WINDOW_PEAK_UV,
            "artifact_flat_uv": ARTIFACT_WINDOW_FLAT_UV,
            "muscle_annotation_z_threshold": MUSCLE_ANNOTATION_THRESHOLD,
            "n_bad_artifact_windows": int(artifact_mask.sum()),
            "n_artifact_windows": len(artifact_mask),
            "bad_artifact_window_fraction": (
                artifact_mask.mean() if len(artifact_mask) else 0.0
            ),
            "artifact_mask_file": str(artifact_mask_file),
            "n_muscle_suspect_windows": int(muscle_suspect_mask.sum()),
            "muscle_suspect_window_fraction": (
                muscle_suspect_mask.mean() if len(muscle_suspect_mask) else 0.0
            ),
            "muscle_suspect_mask_file": str(muscle_suspect_mask_file),
            "ica_file": str(ica_file),
            "ica_scores_file": str(qc_file),
            "n_channels": data.shape[0],
            "n_samples": data.shape[1],
            "epoch_file": str(epoch_file),
            "continuous_label_file": str(continuous_label_file),
            "source_cnt": cnt_file.name,
            "trigger_source": trigger_source,
        })

    metadata = pd.DataFrame(metadata_rows)
    metadata_file = output_path / "metadata_parts" / f"{recording_stem}_metadata.csv"
    metadata.to_csv(metadata_file, index=False)
    print(f"Saved 20 epochs and continuous-label files")
    print(f"Saved metadata to {metadata_file}")
    return metadata


def validate_dataset(cnt_files, stimuli, subjects, channel_order):
    if len(cnt_files) != 80:
        raise ValueError(f"Expected 80 CNT files, found {len(cnt_files)}")
    if len(stimuli) != 80:
        raise ValueError(f"Expected 80 stimuli, found {len(stimuli)}")
    if len(subjects) != 20:
        raise ValueError(f"Expected 20 subjects, found {len(subjects)}")
    if len(channel_order) != 62:
        raise ValueError(f"Expected 62 EEG channels, found {len(channel_order)}")

    recordings = {
        (parse_recording_name(path)[0], parse_recording_name(path)[2])
        for path in cnt_files
    }
    expected_recordings = {
        (subject_id, session_id)
        for subject_id in range(1, 21)
        for session_id in range(1, 5)
    }
    if recordings != expected_recordings:
        raise ValueError("CNT files do not cover every subject and session")

    expected_label_keys = {str(stimulus_id) for stimulus_id in range(1, 81)}
    for subject_id in subjects:
        labels = loadmat(CONTINUOUS_LABEL_PATH / f"{subject_id}.mat")
        label_keys = {key for key in labels if not key.startswith("__")}
        if label_keys != expected_label_keys:
            raise ValueError(
                f"Unexpected continuous-label keys for subject {subject_id}"
            )
        if any(labels[key].size == 0 for key in expected_label_keys):
            raise ValueError(f"Empty continuous label for subject {subject_id}")

    for cnt_file in cnt_files:
        recording_stem = cnt_file.stem
        if len(load_feedback(recording_stem)) != 20:
            raise ValueError(f"Expected 20 feedback rows for {recording_stem}")
        trigger_file = SAVE_INFO_PATH / f"{recording_stem}_trigger_info.csv"
        with trigger_file.open(encoding="utf-8-sig") as file:
            if sum(1 for _ in file) != 40:
                raise ValueError(f"Expected 40 triggers in {trigger_file}")

    print("Dataset check passed:")
    print("  20 subjects x 4 sessions = 80 CNT files")
    print("  80 stimuli and 62 EEG channels")
    print("  20 feedback rows and 40 trigger rows per recording")
    print("  80 non-empty continuous-label vectors per subject")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess raw SEED-VII CNT recordings."
    )
    parser.add_argument(
        "--file-index",
        type=int,
        default=os.environ.get("FILE_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID")),
        help="Process one CNT file by 1-based subject/session order.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate dataset files and metadata without preprocessing EEG.",
    )
    parser.add_argument(
        "--pipeline",
        choices=("v1", "v2", "v3_iclabel"),
        default=os.environ.get("PREPROCESSING_VERSION", "v1"),
        help="Use the original pipeline or the opt-in artifact-QC pipeline.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            os.environ.get(
                "PREPROCESSED_ROOT",
                ROOT / "derivatives" / "preprocessed",
            )
        ),
        help="Parent directory for the preprocessed dataset.",
    )
    parser.add_argument(
        "--output-dataset",
        default=os.environ.get("PREPROCESSED_DATASET"),
        help="Output directory name; defaults to SEED_VII or SEED_VII_v2.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dataset = args.output_dataset or (
        {"v2": "SEED_VII_v2", "v3_iclabel": "SEED_VII_v3_iclabel"}.get(
            args.pipeline, "SEED_VII"
        )
    )
    output_path = args.output_root / output_dataset
    cnt_files = sorted_cnt_files()
    stimuli = load_stimuli()
    subjects = load_subjects()
    channel_order = load_channel_order()

    validate_dataset(cnt_files, stimuli, subjects, channel_order)
    if args.check:
        return

    for directory in ("epochs", "continuous_labels", "metadata_parts"):
        (output_path / directory).mkdir(parents=True, exist_ok=True)
    if args.pipeline in ("v2", "v3_iclabel"):
        for directory in ("artifact_masks", "qc"):
            (output_path / directory).mkdir(parents=True, exist_ok=True)

    selected_files = cnt_files
    if args.file_index is not None:
        if not 1 <= args.file_index <= len(cnt_files):
            raise ValueError(
                f"--file-index must be between 1 and {len(cnt_files)}"
            )
        selected_files = [cnt_files[args.file_index - 1]]

    all_metadata = []
    for cnt_file in selected_files:
        all_metadata.append(
            preprocess_cnt_file(
                cnt_file,
                stimuli,
                subjects,
                channel_order,
                args.pipeline,
                output_path,
            )
        )

    if args.file_index is None:
        metadata = pd.concat(all_metadata, ignore_index=True)
        metadata = metadata.sort_values(
            ["subject_id", "session_id", "trial_order"]
        ).reset_index(drop=True)
        metadata.to_csv(output_path / "metadata.csv", index=False)
        print(f"Saved combined metadata to {output_path / 'metadata.csv'}")


if __name__ == "__main__":
    main()
