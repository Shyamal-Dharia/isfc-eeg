import numpy as np

from extract_inter_subject_log_relative_psd_isc import (
    align_subject_features,
    calculate_group_isc,
    calculate_group_wasserstein,
    calculate_pair_isc,
    calculate_pair_wasserstein,
    windowed_log_relative_psd,
)
from psd_config import ANALYSIS_SECONDS, BANDS, SFREQ


def test_windowed_log_relative_psd_uses_middle_60s_window_count():
    random = np.random.default_rng(42)
    data = random.normal(size=(4, ANALYSIS_SECONDS * SFREQ))

    features = windowed_log_relative_psd(data)

    assert features.shape == (len(BANDS), 4, 29)
    assert np.all(np.isfinite(features))
    assert np.allclose(features.mean(axis=-1), 0, atol=1e-5)
    assert np.allclose(features.std(axis=-1), 1, atol=1e-6)


def test_pair_isc_is_symmetric_and_bounded():
    random = np.random.default_rng(42)
    features_a = random.normal(size=(len(BANDS), 4, 29))
    features_b = random.normal(size=(len(BANDS), 4, 29))

    pair_isc = calculate_pair_isc(features_a, features_b)

    assert pair_isc.shape == (len(BANDS), 4, 4)
    assert np.allclose(pair_isc, pair_isc.transpose(0, 2, 1))
    assert np.all((pair_isc >= -1) & (pair_isc <= 1))


def test_pair_wasserstein_matches_sorted_window_distance():
    features_a = np.asarray([[
        [0.0, 2.0, 1.0],
        [3.0, 5.0, 4.0],
    ]])
    features_b = np.asarray([[
        [1.0, 1.0, 4.0],
        [2.0, 6.0, 4.0],
    ]])

    pair_distance = calculate_pair_wasserstein(features_a, features_b)
    expected_01 = np.mean(
        np.abs(
            np.sort(features_a[0, 0])
            - np.sort(features_b[0, 1])
        )
    )
    expected_10 = np.mean(
        np.abs(
            np.sort(features_a[0, 1])
            - np.sort(features_b[0, 0])
        )
    )

    assert pair_distance.shape == (1, 2, 2)
    assert np.allclose(pair_distance, pair_distance.transpose(0, 2, 1))
    assert np.allclose(
        pair_distance[0, 0, 1],
        (expected_01 + expected_10) / 2,
    )


def test_group_isc_averages_unique_subject_pairs():
    random = np.random.default_rng(42)
    subject_features = random.normal(size=(3, len(BANDS), 4, 29))

    group_mean, pair_std, n_pairs = calculate_group_isc(subject_features)

    pair_01 = calculate_pair_isc(subject_features[0], subject_features[1])
    pair_02 = calculate_pair_isc(subject_features[0], subject_features[2])
    pair_12 = calculate_pair_isc(subject_features[1], subject_features[2])
    expected = np.tanh(
        np.mean(
            [
                np.arctanh(pair_01),
                np.arctanh(pair_02),
                np.arctanh(pair_12),
            ],
            axis=0,
        )
    )

    assert n_pairs == 3
    assert group_mean.shape == (len(BANDS), 4, 4)
    assert pair_std.shape == group_mean.shape
    assert np.allclose(group_mean, expected)


def test_group_wasserstein_averages_unique_subject_pairs():
    random = np.random.default_rng(42)
    subject_features = random.normal(size=(3, len(BANDS), 4, 29))

    group_mean, pair_std, n_pairs = calculate_group_wasserstein(
        subject_features
    )

    pair_01 = calculate_pair_wasserstein(
        subject_features[0],
        subject_features[1],
    )
    pair_02 = calculate_pair_wasserstein(
        subject_features[0],
        subject_features[2],
    )
    pair_12 = calculate_pair_wasserstein(
        subject_features[1],
        subject_features[2],
    )
    expected = np.mean([pair_01, pair_02, pair_12], axis=0)

    assert n_pairs == 3
    assert group_mean.shape == (len(BANDS), 4, 4)
    assert pair_std.shape == group_mean.shape
    assert np.all(group_mean >= 0)
    assert np.allclose(group_mean, expected)


def test_align_subject_features_uses_common_time_window():
    first = np.ones((len(BANDS), 4, 5))
    second = np.ones((len(BANDS), 4, 3))

    aligned = align_subject_features([first, second])

    assert aligned.shape == (2, len(BANDS), 4, 3)
