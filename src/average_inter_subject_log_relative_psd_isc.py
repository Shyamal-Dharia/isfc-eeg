import argparse
import os

import numpy as np
import pandas as pd

from psd_config import ANALYSIS_SEGMENT, DATASET, SEGMENTS


CORRELATION_LIMIT = 0.999999


def fisher_z_mean(values, axis=0):
    values = np.asarray(values, dtype=np.float64)
    clipped = np.clip(values, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    return np.tanh(np.arctanh(clipped).mean(axis=axis))


def arithmetic_mean(values, axis=0):
    return np.asarray(values, dtype=np.float64).mean(axis=axis)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Average group inter-subject log-relative PSD ISC and "
            "Wasserstein distances across sessions and stimuli."
        )
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default=ANALYSIS_SEGMENT,
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=None,
        help="Average only one session and write outputs under session_XX.",
    )
    parser.add_argument(
        "--analysis-name",
        default="inter_subject_log_relative_psd_isc",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    input_path = os.path.join(
        os.getcwd(),
        "derivatives",
        "connectivity",
        DATASET,
        args.analysis_name,
        args.segment,
    )
    analysis_path = input_path
    if args.session_id is not None:
        analysis_path = os.path.join(input_path, f"session_{args.session_id:02d}")
    output_path = os.path.join(analysis_path, "templates")
    os.makedirs(output_path, exist_ok=True)

    metadata = pd.read_csv(os.path.join(input_path, "metadata.csv"))
    if args.session_id is not None:
        metadata = metadata[metadata["session_id"] == args.session_id]
    metadata = metadata.reset_index(drop=True)
    matrices = []
    wasserstein_matrices = []
    bands = None
    channels = None

    for file_name in metadata["log_relative_psd_isc_file"]:
        with np.load(
            os.path.join(input_path, file_name),
            allow_pickle=True,
        ) as data:
            matrices.append(data["log_relative_psd_isc"])
            wasserstein_matrices.append(
                data["log_relative_psd_wasserstein"]
            )

            if bands is None:
                bands = data["bands"].astype(str)
                channels = data["channels"].astype(str)

    matrices = np.asarray(matrices)
    wasserstein_matrices = np.asarray(wasserstein_matrices)
    stimulus_templates = []
    stimulus_wasserstein_templates = []
    stimulus_rows = []

    for trial, group in metadata.groupby("trial", sort=True):
        indices = group.index.to_numpy()
        stimulus_templates.append(fisher_z_mean(matrices[indices], axis=0))
        stimulus_wasserstein_templates.append(
            arithmetic_mean(wasserstein_matrices[indices], axis=0)
        )
        stimulus_rows.append({
            "trial": trial,
            "emotion": group.iloc[0]["emotion"],
            "sessions_averaged": len(group),
        })

    stimulus_templates = np.asarray(stimulus_templates)
    stimulus_wasserstein_templates = np.asarray(
        stimulus_wasserstein_templates
    )
    stimulus_metadata = pd.DataFrame(stimulus_rows)
    emotions = np.asarray(
        sorted(stimulus_metadata["emotion"].unique()),
        dtype=str,
    )
    emotion_templates = np.asarray([
        fisher_z_mean(
            stimulus_templates[
                stimulus_metadata["emotion"].to_numpy() == emotion
            ],
            axis=0,
        )
        for emotion in emotions
    ])
    emotion_wasserstein_templates = np.asarray([
        arithmetic_mean(
            stimulus_wasserstein_templates[
                stimulus_metadata["emotion"].to_numpy() == emotion
            ],
            axis=0,
        )
        for emotion in emotions
    ])

    np.savez_compressed(
        os.path.join(output_path, "stimulus_templates.npz"),
        log_relative_psd_isc=stimulus_templates,
        log_relative_psd_wasserstein=stimulus_wasserstein_templates,
        trials=stimulus_metadata["trial"].to_numpy(),
        emotions=stimulus_metadata["emotion"].to_numpy(),
        bands=bands,
        channels=channels,
        averaging="fisher_z_mean",
        isc_averaging="fisher_z_mean",
        wasserstein_averaging="arithmetic_mean",
        session_id=args.session_id if args.session_id is not None else "all",
    )
    stimulus_metadata.to_csv(
        os.path.join(output_path, "stimulus_templates_metadata.csv"),
        index=False,
    )

    np.savez_compressed(
        os.path.join(output_path, "emotion_templates.npz"),
        log_relative_psd_isc=emotion_templates,
        log_relative_psd_wasserstein=emotion_wasserstein_templates,
        emotions=emotions,
        bands=bands,
        channels=channels,
        averaging="fisher_z_mean",
        isc_averaging="fisher_z_mean",
        wasserstein_averaging="arithmetic_mean",
        session_id=args.session_id if args.session_id is not None else "all",
    )

    print(f"Saved {len(stimulus_templates)} stimulus templates")
    print(f"Saved {len(emotion_templates)} emotion templates")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
