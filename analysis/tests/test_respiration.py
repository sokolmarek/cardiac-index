import numpy as np
import pytest

from src.data.respiration import process_resp_window


def test_synthetic_sinusoid_recovers_fifteen_breaths_per_minute():
    fs = 50.0
    t = np.arange(60 * fs) / fs
    rng = np.random.default_rng(17)
    x = 2.0 * np.sin(2 * np.pi * 0.25 * t) + 0.4 * np.sin(2 * np.pi * 0.02 * t) + rng.normal(0, 0.05, t.size)

    got = process_resp_window(x, fs)

    assert got.breathing_rate_bpm == pytest.approx(15.0, abs=0.5)
    assert got.n_breaths in range(14, 17)
    assert got.valid_signal_fraction == 1.0
    assert got.qc_flag is None


def test_flat_line_is_flagged():
    got = process_resp_window(np.ones(3000), 50.0)
    assert got.qc_flag == "implausible_resp_rate"
    assert got.n_breaths == 0
