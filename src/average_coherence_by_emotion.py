import argparse
import os

import numpy as np
import pandas as pd

from extract_coherence import SEGMENTS


DATASET = "SEED"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Average coherence trials by subject, session, and emotion."
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default="full",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    project_path = os.getcwd()
    input_path = os.path.join(
        project_path,
        "derivatives",
        "connectivity",
        DATASET,
        "coherence",
        args.segment,
    )
    output_path = os.path.join(input_path, "mixed_effects")
    os.makedirs(output_path, exist_ok=True)

    metadata = pd.read_csv(os.path.join(input_path, "metadata.csv"))
    subject_metadata = (
        pd.read_csv(
            os.path.join(
                project_path,
                "derivatives",
                "preprocessed",
                DATASET,
                "metadata.csv",
            )
        )[["subject_id", "gender"]]
        .drop_duplicates()
    )
    metadata = metadata.merge(subject_metadata, on="subject_id")

    averaged_coherence = []
    averaged_rows = []
    bands = None
    channels = None

    groups = metadata.groupby(
        ["subject_id", "session_id", "emotion"],
        sort=True,
    )

    for (subject_id, session_id, emotion), group in groups:
        trial_coherence = []

        for file_name in group["coherence_file"]:
            with np.load(
                os.path.join(input_path, file_name),
                allow_pickle=True,
            ) as data:
                trial_coherence.append(data["coherence"])

                if bands is None:
                    bands = data["bands"].astype(str)
                    channels = data["channels"].astype(str)

        averaged_coherence.append(
            np.mean(trial_coherence, axis=0, dtype=np.float64).astype(
                np.float32
            )
        )
        averaged_rows.append({
            "subject_id": subject_id,
            "session_id": session_id,
            "subject_session": f"{subject_id}_{session_id}",
            "emotion": emotion,
            "gender": group.iloc[0]["gender"],
            "n_trials": len(group),
        })

    averaged_coherence = np.asarray(averaged_coherence)
    averaged_metadata = pd.DataFrame(averaged_rows)

    np.savez_compressed(
        os.path.join(output_path, "emotion_averages.npz"),
        coherence=averaged_coherence,
        bands=bands,
        channels=channels,
    )
    averaged_metadata.to_csv(
        os.path.join(output_path, "emotion_averages_metadata.csv"),
        index=False,
    )

    print(f"Saved coherence shape: {averaged_coherence.shape}")
    print(f"Saved metadata rows: {len(averaged_metadata)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
