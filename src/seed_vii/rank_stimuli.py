import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from preprocessing import load_stimuli


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "SEED_VII"
DEFAULT_OUTPUT_PATH = (
    ROOT
    / "derivatives"
    / "connectivity"
    / "SEED_VII"
    / "stimulus_selection"
)


def summarize_labels(label_vectors, intensity_threshold, subject_consensus):
    # ponytail: use the common prefix for aligned ISFC bins; revisit this if
    # missing labels ever occur inside a clip rather than only at its tail.
    n_segments = min(map(len, label_vectors))
    labels = np.stack([values[:n_segments] for values in label_vectors])
    high = labels > intensity_threshold
    high_subject_fraction = high.mean(axis=0)

    return {
        "n_subjects": len(label_vectors),
        "n_4s_segments": n_segments,
        "min_4s_segments": n_segments,
        "max_4s_segments": max(map(len, label_vectors)),
        "mean_intensity": labels.mean(),
        "median_subject_intensity": np.median(labels.mean(axis=1)),
        "high_rating_fraction": high.mean(),
        "subjects_mean_above_threshold": (
            labels.mean(axis=1) > intensity_threshold
        ).mean(),
        "reliable_high_segment_count": (
            high_subject_fraction >= subject_consensus
        ).sum(),
        "reliable_high_segment_fraction": (
            high_subject_fraction >= subject_consensus
        ).mean(),
    }


def rank_stimuli(
    continuous_label_path,
    stimuli,
    intensity_threshold=50,
    subject_consensus=0.7,
    top_per_emotion=3,
    include_neutral=False,
):
    subject_labels = [
        loadmat(path)
        for path in sorted(
            continuous_label_path.glob("*.mat"),
            key=lambda path: int(path.stem),
        )
    ]
    rows = []
    for stimulus_id, stimulus in sorted(stimuli.items()):
        label_vectors = [
            labels[str(stimulus_id)].ravel().astype(float)
            for labels in subject_labels
        ]
        rows.append({
            "stimulus_id": stimulus_id,
            "session_id": stimulus["session_id"],
            "trial_order": stimulus["trial_order"],
            "emotion": stimulus["emotion"],
            "label": stimulus["label"],
            **summarize_labels(
                label_vectors,
                intensity_threshold,
                subject_consensus,
            ),
        })

    ranking = pd.DataFrame(rows)
    ranking["eligible_for_ranking"] = (
        include_neutral | ranking["emotion"].ne("neutral")
    )
    ranking["emotion_rank"] = pd.NA
    eligible = ranking[ranking["eligible_for_ranking"]].sort_values(
        [
            "emotion",
            "reliable_high_segment_fraction",
            "high_rating_fraction",
            "mean_intensity",
        ],
        ascending=[True, False, False, False],
    )
    ranking.loc[eligible.index, "emotion_rank"] = (
        eligible.groupby("emotion").cumcount() + 1
    ).astype("Int64")
    ranking["emotion_rank"] = ranking["emotion_rank"].astype("Int64")
    ranking["selected"] = (
        ranking["eligible_for_ranking"]
        & ranking["emotion_rank"].le(top_per_emotion)
    )
    ranking["intensity_threshold"] = intensity_threshold
    ranking["subject_consensus"] = subject_consensus
    return ranking.sort_values("stimulus_id").reset_index(drop=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Rank SEED-VII movie clips by reliably high continuous labels."
        )
    )
    parser.add_argument("--top-per-emotion", type=int, default=3)
    parser.add_argument("--intensity-threshold", type=float, default=50)
    parser.add_argument("--subject-consensus", type=float, default=0.7)
    parser.add_argument(
        "--include-neutral",
        action="store_true",
        help=(
            "Rank neutral clips too. The SEED-VII paper treats neutral "
            "intensity labels as ambiguous."
        ),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ranking = rank_stimuli(
        DATA_PATH / "continuous_labels",
        load_stimuli(),
        intensity_threshold=args.intensity_threshold,
        subject_consensus=args.subject_consensus,
        top_per_emotion=args.top_per_emotion,
        include_neutral=args.include_neutral,
    )

    args.output_path.mkdir(parents=True, exist_ok=True)
    ranking_file = args.output_path / "stimulus_reliability.csv"
    selected_file = args.output_path / "selected_stimuli.csv"
    ranking.to_csv(ranking_file, index=False)
    ranking[ranking["selected"]].to_csv(selected_file, index=False)

    selected = ranking[ranking["selected"]][
        [
            "emotion",
            "emotion_rank",
            "stimulus_id",
            "n_4s_segments",
            "mean_intensity",
            "high_rating_fraction",
            "reliable_high_segment_fraction",
        ]
    ].sort_values(["emotion", "emotion_rank"])
    print(selected.to_string(index=False))
    print(f"\nFull ranking: {ranking_file}")
    print(f"Selected stimuli: {selected_file}")


if __name__ == "__main__":
    main()
