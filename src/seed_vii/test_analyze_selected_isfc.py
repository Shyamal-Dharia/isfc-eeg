import numpy as np

from analyze_selected_isfc import (
    partial_f_statistics,
    summarize_distance_matrix,
    summarize_isc_matrix,
)


def test_matrix_summaries_separate_same_and_cross_channel_values():
    isc = np.asarray([
        [0.1, 0.2],
        [0.2, 0.3],
    ])
    distance = np.asarray([
        [1.0, 2.0],
        [2.0, 3.0],
    ])

    isc_summary = summarize_isc_matrix(isc)
    distance_summary = summarize_distance_matrix(distance)

    expected_same_z = np.mean(np.arctanh([0.1, 0.3]))
    assert np.isclose(isc_summary["same_channel_mean_z"], expected_same_z)
    assert np.isclose(
        isc_summary["cross_channel_mean_z"],
        np.arctanh(0.2),
    )
    assert np.isclose(
        isc_summary["cross_channel_mean_abs_z"],
        np.arctanh(0.2),
    )
    assert np.isclose(
        distance_summary["same_channel_mean_wasserstein"],
        2.0,
    )
    assert np.isclose(
        distance_summary["cross_channel_mean_wasserstein"],
        2.0,
    )


def test_partial_f_detects_added_group_explanatory_value():
    values = np.asarray([
        [0.0],
        [0.1],
        [1.0],
        [1.1],
    ])
    intercept = np.ones((4, 1))
    full_design = np.column_stack([
        intercept,
        [0.0, 0.0, 1.0, 1.0],
    ])

    statistic, numerator_df, denominator_df = partial_f_statistics(
        values,
        intercept,
        full_design,
    )

    assert numerator_df == 1
    assert denominator_df == 2
    assert statistic[0] > 100
