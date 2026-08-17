import numpy as np
import pandas as pd

from analyze_all_video_mixed_effects import (
    emotion_vector,
    joint_emotion_wald,
    observation_table,
    prepare_neutral_stimuli,
)
from analyze_top3_emotion_differences import centered_window_slice
from analyze_publication_sensitivities import outcome_array


def test_all_video_model_helpers_preserve_design_and_test_emotion(tmp_path):
    fixed_names = [
        "Intercept",
        "C(emotion, Treatment(reference='anger'))[T.disgust]",
        "C(emotion, Treatment(reference='anger'))[T.fear]",
        "C(emotion, Treatment(reference='anger'))[T.happy]",
        "C(emotion, Treatment(reference='anger'))[T.sad]",
        "C(emotion, Treatment(reference='anger'))[T.surprise]",
        "C(session_id)[T.2]",
        "C(session_id)[T.3]",
        "C(session_id)[T.4]",
        "duration_z",
    ]
    parameters = pd.Series(
        [0, 1, 2, 3, 4, 5, 0, 0, 0, 0],
        index=fixed_names,
        dtype=float,
    )
    covariance = pd.DataFrame(
        np.eye(len(fixed_names)),
        index=fixed_names,
        columns=fixed_names,
    )
    statistic, degrees_freedom, p_value = joint_emotion_wald(
        parameters, covariance
    )
    contrast = (
        emotion_vector("happy", fixed_names)
        - emotion_vector("anger", fixed_names)
    )

    assert statistic == 55
    assert degrees_freedom == 5
    assert p_value < 1e-9
    assert contrast @ parameters == 3
    neutral_names = fixed_names[:6] + [
        "C(emotion, Treatment(reference='anger'))[T.neutral]"
    ] + fixed_names[6:]
    assert emotion_vector("neutral", neutral_names)[6] == 1
    assert centered_window_slice(20, 13) == slice(3, 16)

    stimuli = pd.DataFrame({
        "stimulus_id": [1, 2],
        "session_id": [1, 2],
        "emotion": ["anger", "happy"],
        "emotion_rank": [1, 1],
        "mean_intensity": [40.0, 60.0],
    })
    metadata = pd.DataFrame({
        "stimulus_id": [1, 2],
        "n_subjects": [2, 2],
        "n_4s_windows": [13, 20],
    })
    table = observation_table(np.asarray([1, 2]), stimuli, metadata)

    assert table[["subject_id", "stimulus_id"]].to_numpy().tolist() == [
        [1, 1], [1, 2], [2, 1], [2, 2]
    ]
    assert table["duration_z"].notna().all()

    ranking_path = tmp_path / "ranking.csv"
    pd.DataFrame({
        "stimulus_id": range(1, 10),
        "emotion": ["neutral"] * 8 + ["anger"],
    }).to_csv(ranking_path, index=False)
    assert len(prepare_neutral_stimuli(ranking_path)) == 8

    long_table = pd.DataFrame({
        "subject_id": [1, 2, 1, 2],
        "stimulus_id": [1, 1, 1, 1],
        "band": ["delta", "delta", "theta", "theta"],
        "metric": ["isc"] * 4,
        "value": [1.0, 2.0, 3.0, 4.0],
    })
    values, outcomes = outcome_array(
        long_table, [1, 2], [1, 2], ["band", "metric"]
    )
    assert values.shape == (2, 2, 2)
    assert values[:, 0, 0].tolist() == [1.0, 2.0]
    assert np.isnan(values[:, 1]).all()
    assert [outcome["band"] for outcome in outcomes] == ["delta", "theta"]
