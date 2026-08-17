import numpy as np

from analyze_top3_emotion_differences import (
    loo_correlations,
    max_f_permutation,
    repeated_measures_f,
    within_subject_correlations,
)


def test_repeated_measures_permutation_and_leave_one_out():
    rng = np.random.default_rng(7)
    values = rng.normal(scale=0.05, size=(12, 3, 2))
    values[:, :, 0] += np.asarray([0.0, 1.0, 2.0])
    statistic, effect_size = repeated_measures_f(values)
    results = max_f_permutation(values, 499, random_seed=7)

    assert statistic[0] > statistic[1]
    assert effect_size[0] > 0.99
    assert results["max_f_fwer_p"][0] < 0.01

    time = np.linspace(0, 4 * np.pi, 40)
    common = np.stack([np.sin(time), np.cos(time)])
    features = np.asarray([
        common + rng.normal(scale=0.02, size=common.shape)
        for _ in range(6)
    ])[:, None, :, :]
    features = (
        features - features.mean(axis=-1, keepdims=True)
    ) / features.std(axis=-1, keepdims=True)
    masks = np.zeros((len(features), features.shape[-1]), dtype=bool)
    masks[0, 0] = True
    features[0, ..., 0] = 100
    correlations = loo_correlations(features, masks)
    within = within_subject_correlations(features, masks)

    assert correlations.shape == (6, 1, 2, 2)
    assert np.diagonal(correlations[:, 0], axis1=-2, axis2=-1).mean() > 0.99
    assert within.shape == correlations.shape
    assert np.allclose(
        np.diagonal(within, axis1=-2, axis2=-1),
        1,
    )
    assert np.allclose(within, np.swapaxes(within, -1, -2))
