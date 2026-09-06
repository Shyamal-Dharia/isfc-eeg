import os

import pandas as pd


DATASET = os.environ.get("DATASET", "SEED")
SFREQ = 256
WINDOW_SECONDS = 4
NPERSEG = WINDOW_SECONDS * SFREQ
NOVERLAP = NPERSEG // 2
ANALYSIS_SECONDS = 60
ANALYSIS_SEGMENT = "middle_60s"
SEGMENTS = [
    "full",
    "middle_60s",
    "middle_120s",
    "middle_180s",
]
PSD_TOTAL_BAND = (1, 50)

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 50),
}


def segment_duration_seconds(segment_mode):
    return int(segment_mode.removeprefix("middle_").removesuffix("s"))


def select_segment(data, segment_mode=ANALYSIS_SEGMENT):
    if segment_mode == "full":
        return data, 0

    duration_seconds = segment_duration_seconds(segment_mode)
    segment_samples = duration_seconds * SFREQ
    if data.shape[1] < segment_samples:
        raise ValueError(
            f"Trial has {data.shape[1] / SFREQ:.1f}s, "
            f"but {duration_seconds}s is required."
        )

    start = (data.shape[1] - segment_samples) // 2
    end = start + segment_samples
    return data[:, start:end], start


def load_channel_order(project_path, dataset=DATASET):
    data_path = os.path.join(project_path, "data", dataset)
    for workbook_name in ("channel-order.xlsx", "Channel Order.xlsx"):
        channel_order_path = os.path.join(data_path, workbook_name)
        if os.path.exists(channel_order_path):
            return (
                pd.read_excel(channel_order_path, header=None)
                .iloc[:, 0]
                .dropna()
                .astype(str)
                .str.strip()
                .to_numpy()
            )

    workbook_names = {
        "SEED-france": "French_information .xlsx",
        "SEED-germany": "German_information.xlsx",
    }
    if dataset not in workbook_names:
        # SEED-MYA ships no information workbook. Its montage file lists the
        # same harmonized 62-channel order the epochs are written in, but in
        # mixed case, so it is upper-cased to match the other datasets.
        locs_path = os.path.join(data_path, "channel_62_pos.locs")
        return (
            pd.read_csv(locs_path, sep=r"\s+", header=None)
            .iloc[:, 3]
            .astype(str)
            .str.strip()
            .str.upper()
            .to_numpy()
        )
    channel_sheet = pd.read_excel(
        os.path.join(data_path, workbook_names[dataset]),
        sheet_name="Channel_name_and_order",
        header=None,
    )
    return (
        channel_sheet
        .dropna(how="all")
        .iloc[1:, 1]
        .astype(str)
        .str.strip()
        .to_numpy()
    )
