import numpy as np

from rank_stimuli import summarize_labels


def test_summarize_labels_uses_common_aligned_segments():
    labels = [
        np.asarray([0, 60, 80, 100]),
        np.asarray([0, 70, 90]),
        np.asarray([0, 40, 100]),
    ]

    summary = summarize_labels(
        labels,
        intensity_threshold=50,
        subject_consensus=2 / 3,
    )

    assert summary["n_subjects"] == 3
    assert summary["n_4s_segments"] == 3
    assert summary["max_4s_segments"] == 4
    assert summary["reliable_high_segment_count"] == 2
    assert np.isclose(summary["reliable_high_segment_fraction"], 2 / 3)
    assert np.isclose(summary["high_rating_fraction"], 5 / 9)
