import sys
import numpy as np
import pandas as pd
import pytest
from cardiac_index import Intervals, detect_beats
from cardiac_index.io import read_input, read_annotations


def test_ppg_detection_subsample_and_signal_gaps():
    import neurokit2 as nk
    ppg = nk.ppg_simulate(duration=40, sampling_rate=64, heart_rate=75, random_state=4)
    waveform = np.r_[ppg, np.full(64 * 5, np.nan), ppg]
    beats = detect_beats(waveform, 64, modality="ppg")
    assert 75 < len(beats.t) < 110
    assert len(np.unique(beats.run_id)) == 2
    assert np.any(np.abs(beats.t * 64 - np.round(beats.t * 64)) > 1e-3)
    iv = Intervals.from_beats(beats.t, beats.run_id, start=beats.start, end=beats.end)
    assert np.max(iv.rr) < 2


def test_csv_rr_closing_times_and_runs(tmp_path):
    path = tmp_path / "rr.csv"
    pd.DataFrame({"t": [800, 1600, 2400, 10800, 11600], "rr": [800] * 5,
                  "run": [0, 0, 0, 1, 1]}).to_csv(path, index=False)
    iv, fs, clock = read_input(path, input_kind="rr", units="ms")
    np.testing.assert_allclose(iv.t, [0.8, 1.6, 2.4, 10.8, 11.6])
    assert list(iv.run) == [0, 0, 0, 1, 1]
    assert fs is None and clock is None


def test_signal_csv_embedded_clock_and_numpy_channel(tmp_path):
    path = tmp_path / "signal.csv"
    x = np.sin(np.arange(200) / 10)
    pd.DataFrame({"time": np.arange(200) / 100, "ecg": x}).to_csv(path, index=False)
    signal, fs, times = read_input(path)
    np.testing.assert_allclose(signal, x, atol=1e-14)
    assert fs == pytest.approx(100)
    assert times[-1] == 1.99
    path = tmp_path / "signal.npy"
    np.save(path, np.column_stack([x, x * 2]))
    signal, fs, _ = read_input(path, fs=100, channel=1)
    np.testing.assert_array_equal(signal, x * 2)


@pytest.mark.parametrize("extension,module,extra", [(".edf", "pyedflib", "edf"), (".hea", "wfdb", "wfdb")])
def test_optional_reader_missing_dependency(tmp_path, monkeypatch, extension, module, extra):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=f"cardiac-index\\[{extra}\\]"):
        read_input(tmp_path / f"signal{extension}")


def test_annotations_reject_invalid_bounds():
    with pytest.raises(ValueError, match="end > start"):
        read_annotations(pd.DataFrame({"start": [20], "end": [10], "label": ["Task"]}))


@pytest.mark.parametrize("shape,channel", [((10, 2), -1), ((10, 2), 2), ((10,), 1)])
def test_numpy_channel_validation(tmp_path, shape, channel):
    path = tmp_path / "signal.npy"
    np.save(path, np.ones(shape))
    with pytest.raises(ValueError, match="Available channels: 0"):
        read_input(path, fs=100, channel=channel)


def test_review_malformed_rr_csv_is_rejected(tmp_path, intervals):
    rr = intervals.rr.copy()
    rr[(intervals.t > 330) & (intervals.t < 345)] *= 1.5
    path = tmp_path / "overlapping_rr.csv"
    pd.DataFrame({"t": intervals.t, "rr": rr, "run": intervals.run}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="overlap"):
        read_input(path, input_kind="rr")


@pytest.mark.parametrize("start,end", [(0.5, 3), (0, 1.5)])
def test_recording_bounds_must_enclose_intervals(start, end):
    with pytest.raises(ValueError, match="bounds must enclose"):
        Intervals(np.array([1, 2]), np.ones(2), np.ones(2, bool), np.zeros(2, int), start, end)


def test_overlap_validation_tolerance():
    rr = np.array([1, 1 + 5e-7])
    Intervals(np.array([1, 2]), rr, np.ones(2, bool), np.zeros(2, int))
    with pytest.raises(ValueError, match="overlap"):
        Intervals(np.array([1, 2]), np.array([1, 1 + 2e-6]), np.ones(2, bool), np.zeros(2, int))


def test_cli_invalid_numpy_channel_is_friendly(tmp_path, capsys):
    from cardiac_index.cli import main
    path = tmp_path / "signal.npy"
    np.save(path, np.ones((10, 2)))
    with pytest.raises(SystemExit) as exc:
        main(["analyze", str(path), "--fs", "100", "--channel", "2", "--outdir", str(tmp_path / "out")])
    assert exc.value.code == 2
    text = capsys.readouterr().err
    assert "Available channels: 0, 1" in text
    assert "Traceback" not in text
