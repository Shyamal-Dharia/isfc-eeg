import numpy as np

from analyze_fc_isfc_joint import (
    cross_channel_absolute_values,
    fc_isfc_magnitude_coupling,
)


def test_fc_isfc_summaries_exclude_diagonal_and_remove_distance():
    rows, columns = np.triu_indices(4, k=1)
    distances = np.asarray([1, 2, 3, 4, 5, 6], dtype=float)
    shared = np.asarray([1, 4, 2, 8, 3, 7], dtype=float)
    fc_edges = shared + 2 * distances
    isfc_edges = 3 * shared - distances
    fc = np.eye(4)[None, None, None]
    isfc = np.eye(4)[None, None, None]
    fc[0, 0, 0, rows, columns] = fc_edges
    fc[0, 0, 0, columns, rows] = fc_edges
    isfc[0, 0, 0, rows, columns] = isfc_edges
    isfc[0, 0, 0, columns, rows] = isfc_edges

    coupling = fc_isfc_magnitude_coupling(fc, isfc, distances)
    scalar, _ = cross_channel_absolute_values(fc, "fc")

    assert coupling.shape == (1, 1, 1)
    assert coupling.item() > 5
    assert np.isclose(scalar.item(), np.abs(fc_edges).mean())
