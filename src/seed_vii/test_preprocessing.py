import warnings

import mne
import numpy as np

from preprocessing import (
    detect_and_interpolate_bad_channels,
    find_bad_eeg_channels,
    fixed_window_artifact_mask,
    representative_raw,
)


def test_v2_qc_detects_bad_channels_and_windows():
    rng = np.random.default_rng(42)
    sfreq = 100
    times = np.arange(100 * sfreq) / sfreq
    common = 10e-6 * np.sin(2 * np.pi * 10 * times)
    data = common + rng.normal(scale=1e-6, size=(8, len(times)))
    data[1] = 0
    data[2] = rng.normal(scale=100e-6, size=len(times))
    data[3] = rng.normal(scale=7e-6, size=len(times))
    data[3, ::500] = 100e-6

    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    raw = mne.io.RawArray(
        data,
        mne.create_info(names, sfreq, "eeg"),
        verbose=False,
    )
    raw.set_montage("standard_1020")

    reasons = find_bad_eeg_channels(raw, enhanced=True)
    assert reasons["flat"] == ["Fp2"]
    assert "F3" in reasons["high_variance"]
    assert "F4" in reasons["kurtosis_correlation"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        interpolated, _ = detect_and_interpolate_bad_channels(
            raw.copy(),
            enhanced=True,
        )
    assert interpolated == ["F3", "Fp2"]

    sampled = representative_raw(raw, total_seconds=20, chunks=4)
    assert sampled.n_times == 20 * sfreq
    assert np.allclose(
        sampled.get_data()[:, -5 * sfreq:],
        raw.get_data()[:, -5 * sfreq:],
    )

    windows = np.tile(common[:12 * sfreq], (2, 1))
    windows[0, 4 * sfreq + 50] = 700e-6
    windows[1, 8 * sfreq:] = 0
    assert fixed_window_artifact_mask(windows, sfreq).tolist() == [
        False,
        True,
        True,
    ]
