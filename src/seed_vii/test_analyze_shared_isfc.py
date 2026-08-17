import pandas as pd
import numpy as np

from analyze_shared_isfc import (
    common_region_connections,
    exact_positive_sign_flip_p,
)


def test_common_connection_uses_weakest_value_only_when_sign_matches():
    features = pd.DataFrame([
        {
            "emotion": "a",
            "band": "alpha",
            "region_1": "front",
            "region_2": "back",
            "mean_z": 0.3,
        },
        {
            "emotion": "b",
            "band": "alpha",
            "region_1": "front",
            "region_2": "back",
            "mean_z": 0.1,
        },
        {
            "emotion": "a",
            "band": "beta",
            "region_1": "front",
            "region_2": "back",
            "mean_z": 0.2,
        },
        {
            "emotion": "b",
            "band": "beta",
            "region_1": "front",
            "region_2": "back",
            "mean_z": -0.2,
        },
    ])

    common = common_region_connections(features).set_index("band")

    assert common.loc["alpha", "sign_consistent"]
    assert common.loc["alpha", "common_z"] == 0.1
    assert not common.loc["beta", "sign_consistent"]
    assert common.loc["beta", "common_z"] == 0


def test_exact_sign_flip_p_uses_all_sign_patterns():
    values = np.ones(4)

    p_value = exact_positive_sign_flip_p(values)

    assert np.isclose(p_value, 1 / 16)
