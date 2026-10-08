"""Tests for the M1 defensible cardiac-processing module
(src/data/cardiac.py) -- replaces the bootstrap's adaptive-threshold
detector. Uses neurokit2's own signal simulators so these tests run
without needing any real dataset present, and are fully deterministic."""

import neurokit2 as nk
import numpy as np

from src.data.cardiac import process_ecg_window, process_ppg_window


def test_ecg_clean_signal_recovers_known_heart_rate():
    sr = 500.0
    ecg = nk.ecg_simulate(duration=60, sampling_rate=sr, heart_rate=72, random_state=0)
    result = process_ecg_window(ecg, sr)
    assert result.source_modality == "ECG"
    assert result.qc_flag is None
    assert 65 <= result.mean_hr_bpm <= 79  # simulator's own jitter, not exact
    assert result.n_beats_raw > 0
    assert result.rmssd_ms > 0
    assert result.usable_duration_s == 60.0


def test_ppg_clean_signal_recovers_known_heart_rate():
    sr = 64.0
    ppg = nk.ppg_simulate(duration=60, sampling_rate=sr, heart_rate=75, random_state=0)
    result = process_ppg_window(ppg, sr)
    assert result.source_modality == "PPG"
    assert result.qc_flag is None
    assert 65 <= result.mean_hr_bpm <= 85
    assert result.n_beats_raw > 0


def test_ecg_and_ppg_results_are_never_conflated():
    sr = 500.0
    ecg = nk.ecg_simulate(duration=30, sampling_rate=sr, heart_rate=70, random_state=1)
    ecg_result = process_ecg_window(ecg, sr)
    ppg_result = process_ppg_window(ecg, sr)  # deliberately feed ECG into the PPG path
    assert ecg_result.source_modality == "ECG"
    assert ppg_result.source_modality == "PPG"
    assert ecg_result.detector != ppg_result.detector


def test_too_short_window_flagged_not_crashed():
    result = process_ecg_window(np.random.RandomState(0).randn(100), 700.0)
    assert result.qc_flag == "window_too_short_or_flat"
    assert result.n_beats_raw == 0
    assert result.usable_duration_s == 0.0


def test_flat_line_window_flagged_not_crashed():
    result = process_ecg_window(np.zeros(700 * 60), 700.0)
    assert result.qc_flag == "window_too_short_or_flat"


def test_pure_noise_window_flagged_implausible_or_insufficient():
    rng = np.random.RandomState(0)
    result = process_ecg_window(rng.randn(700 * 60) * 0.001, 700.0)
    # This exact input used to slip through as qc_flag=None with mean_hr in
    # the plausible range but RMSSD/SDNN in the hundreds of ms -- garbage
    # beat detection, not real HRV. implausible_hrv exists specifically to
    # catch this.
    assert result.qc_flag in ("implausible_hr", "insufficient_beats", "implausible_hrv")


def test_nan_containing_window_rejected():
    sig = np.full(700 * 60, np.nan)
    result = process_ecg_window(sig, 700.0)
    assert result.qc_flag == "window_too_short_or_flat"


def test_ppg_never_reports_ecg_quality_score():
    sr = 64.0
    ppg = nk.ppg_simulate(duration=60, sampling_rate=sr, heart_rate=70, random_state=2)
    result = process_ppg_window(ppg, sr)
    # No standalone reliable PPG quality index in neurokit2 -- must not be invented.
    assert result.quality_score is None


def test_detector_version_is_recorded():
    sr = 500.0
    ecg = nk.ecg_simulate(duration=30, sampling_rate=sr, heart_rate=70, random_state=3)
    result = process_ecg_window(ecg, sr)
    assert "neurokit2==" in result.detector_version
