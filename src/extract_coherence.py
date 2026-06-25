import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import coherence


DATASET = "SEED"
SFREQ = 256
WINDOW_SECONDS = 4
NPERSEG = WINDOW_SECONDS * SFREQ
NOVERLAP = NPERSEG // 2
SEGMENTS = [
    "full",
    "middle_30s",
    "middle_60s",
    "middle_120s",
    "middle_180s",
]

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 50),
}


def select_segment(data, segment_mode):
    if segment_mode == "full":
        return data, 0

    duration_seconds = int(
        segment_mode.removeprefix("middle_").removesuffix("s")
    )
    segment_samples = duration_seconds * SFREQ
    start = (data.shape[1] - segment_samples) // 2
    end = start + segment_samples
    return data[:, start:end], start


def calculate_band_coherence(data):
    n_channels = data.shape[0]
    band_names = list(BANDS)
    band_coherence = np.zeros(
        (len(band_names), n_channels, n_channels),
        dtype=np.float32,
    )

    for band_index in range(len(band_names)):
        np.fill_diagonal(band_coherence[band_index], 1)

    frequencies = None

    for channel_index in range(n_channels - 1):
        frequencies, values = coherence(
            data[channel_index],
            data[channel_index + 1 :],
            fs=SFREQ,
            window="hann",
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            detrend="constant",
            axis=-1,
        )

        for band_index, band_name in enumerate(band_names):
            low, high = BANDS[band_name]
            if band_name == "gamma":
                frequency_mask = (frequencies >= low) & (frequencies <= high)
            else:
                frequency_mask = (frequencies >= low) & (frequencies < high)

            band_values = values[:, frequency_mask].mean(axis=1)
            band_coherence[
                band_index,
                channel_index,
                channel_index + 1 :,
            ] = band_values
            band_coherence[
                band_index,
                channel_index + 1 :,
                channel_index,
            ] = band_values

    return band_coherence, frequencies


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract trial-level EEG coherence matrices."
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default="full",
        help="Use the complete trial or a centered fixed-duration segment.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    project_path = os.getcwd()
    preprocessed_path = os.path.join(
        project_path,
        "derivatives",
        "preprocessed",
        DATASET,
    )
    metadata_path = os.path.join(preprocessed_path, "metadata.csv")
    output_path = os.path.join(
        project_path,
        "derivatives",
        "connectivity",
        DATASET,
        "coherence",
        args.segment,
    )
    os.makedirs(output_path, exist_ok=True)

    metadata = pd.read_csv(metadata_path)
    channels = (
        pd.read_excel(
            os.path.join(project_path, "data", DATASET, "channel-order.xlsx"),
            header=None,
        )
        .iloc[:, 0]
        .astype(str)
        .str.strip()
        .to_numpy()
    )

    output_rows = []

    for row in metadata.itertuples(index=False):
        trial_path = os.path.join(preprocessed_path, row.epoch_file)
        data = np.load(trial_path)
        data, segment_start_sample = select_segment(data, args.segment)

        print(
            f"{row.subject} {row.session} trial {row.trial:02d}: "
            f"{data.shape[1] / SFREQ:.1f} seconds"
        )

        band_coherence, frequencies = calculate_band_coherence(data)

        output_name = (
            f"{row.subject}_{row.session}_trial-{row.trial:02d}_"
            f"label-{row.label}_{row.emotion}_coherence.npz"
        )
        output_file = os.path.join(output_path, output_name)

        np.savez_compressed(
            output_file,
            coherence=band_coherence,
            bands=np.array(list(BANDS)),
            band_limits_hz=np.array(list(BANDS.values())),
            channels=channels,
            frequency_bins_hz=frequencies,
            sfreq=SFREQ,
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            segment_mode=args.segment,
            segment_start_sec=segment_start_sample / SFREQ,
            segment_duration_sec=data.shape[1] / SFREQ,
            subject_id=row.subject_id,
            session_id=row.session_id,
            trial=row.trial,
            label=row.label,
            emotion=row.emotion,
        )

        output_rows.append({
            "subject": row.subject,
            "subject_id": row.subject_id,
            "session": row.session,
            "session_id": row.session_id,
            "trial": row.trial,
            "label": row.label,
            "emotion": row.emotion,
            "segment_mode": args.segment,
            "segment_start_sec": segment_start_sample / SFREQ,
            "segment_duration_sec": data.shape[1] / SFREQ,
            "coherence_file": output_name,
        })

    output_metadata = pd.DataFrame(output_rows)
    output_metadata.to_csv(
        os.path.join(output_path, "metadata.csv"),
        index=False,
    )

    print(f"Saved {len(output_metadata)} trial-level coherence files")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
