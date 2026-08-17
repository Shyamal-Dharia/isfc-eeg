import numpy as np

from analyze_common_hubness import hubness_scores


def test_hubness_is_normalized_degree_and_averages_to_density():
    matrix = np.asarray([
        [1.0, 0.9, 0.1, 0.1],
        [0.9, 1.0, 0.8, 0.1],
        [0.1, 0.8, 1.0, 0.1],
        [0.1, 0.1, 0.1, 1.0],
    ])

    hubness, density, _ = hubness_scores(
        matrix,
        threshold_standard_deviations=1,
    )

    assert hubness.shape == (4,)
    assert np.all((hubness >= 0) & (hubness <= 1))
    assert np.isclose(hubness.mean(), density)
