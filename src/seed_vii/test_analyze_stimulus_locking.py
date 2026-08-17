import numpy as np

from analyze_stimulus_locking import circular_shift_null, permutation_p_values


def test_aligned_shared_time_courses_exceed_circular_shift_null():
    random = np.random.default_rng(42)
    shared = random.normal(size=(2, 4, 60))
    subject_features = np.asarray([
        shared + random.normal(scale=0.1, size=shared.shape)
        for _ in range(6)
    ])
    subject_features -= subject_features.mean(axis=-1, keepdims=True)
    subject_features /= subject_features.std(axis=-1, keepdims=True)

    observed, null = circular_shift_null(
        subject_features,
        n_permutations=199,
        random=np.random.default_rng(42),
    )
    raw_p, corrected_p = permutation_p_values(observed, null)

    assert observed.shape == (2, 2)
    assert null.shape == (199, 2, 2)
    assert np.all(raw_p <= 0.01)
    assert np.all(corrected_p <= 0.01)
