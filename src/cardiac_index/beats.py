"""ECG and PPG detection with block overlap and sub-sample refinement."""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy.signal import decimate


@dataclass
class BeatSeries:
    """Detected beat times in seconds, run IDs and recording clock bounds."""
    t: np.ndarray
    run_id: np.ndarray
    start: float
    end: float
    fs_detect: float


def _parabolic(x: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    p = peaks[(peaks > 0) & (peaks < len(x) - 1)]
    den = x[p - 1] - 2 * x[p] + x[p + 1]
    delta = np.divide(0.5 * (x[p - 1] - x[p + 1]), den, out=np.zeros(len(p)), where=np.abs(den) > 1e-12)
    return p + np.clip(delta, -0.5, 0.5)


def _block(x: np.ndarray, fs: float, modality: str) -> np.ndarray:
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if modality == "ecg":
            cleaned = nk.ecg_clean(x, sampling_rate=fs, method="neurokit")
            cleaned, _ = nk.ecg_invert(cleaned, sampling_rate=fs, force=False)
            _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
            peaks = np.asarray(info["ECG_R_Peaks"], int)
        else:
            cleaned = nk.ppg_clean(x, sampling_rate=fs, method="elgendi")
            _, info = nk.ppg_peaks(cleaned, sampling_rate=fs, method="elgendi")
            peaks = np.asarray(info["PPG_Peaks"], int)
    return _parabolic(np.asarray(cleaned, float), peaks)


def detect_beats(signal: np.ndarray, fs: float, modality: str = "ecg", *,
                 times: np.ndarray | None = None) -> BeatSeries:
    """Detect ECG R peaks or PPG systolic peaks, splitting at invalid samples.

    Process 300 s blocks with 5 s overlap. ECG above 520 Hz is decimated
    using an FIR anti-aliasing filter. Returned beat times preserve the input clock.
    Waveform cleaning is offline. Causality guarantees apply to beat_index.
    """
    if modality not in ("ecg", "ppg"):
        raise ValueError("modality must be 'ecg' or 'ppg'")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be positive and finite")
    x = np.asarray(signal, float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("Signal must be a one-dimensional array with at least two samples")
    t = np.arange(len(x)) / fs if times is None else np.asarray(times, float)
    if t.shape != x.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Sample times must match the signal and increase strictly")
    q = max(1, int(fs // 250)) if modality == "ecg" and fs > 520 else 1
    rate = fs / q
    valid = np.isfinite(x)
    boundaries = np.r_[True, np.diff(t) > max(2 / fs, 0.25)]
    runs = []
    a = None
    for i in range(len(x)):
        if a is not None and (not valid[i] or boundaries[i]):
            runs.append((a, i))
            a = None
        if a is None and valid[i]:
            a = i
    if a is not None:
        runs.append((a, len(x)))
    found, ids = [], []
    for rid, (a, b) in enumerate(runs):
        if (b - a) / fs < 20:
            continue
        y = x[a:b]
        clock = t[a:b]
        if q > 1:
            y = decimate(y, q, ftype="fir", zero_phase=True)
            clock = clock[::q][:len(y)]
        block, overlap = int(300 * rate), int(5 * rate)
        pieces = []
        for offset in range(0, len(y), block):
            stop = min(len(y), offset + block + overlap)
            chunk = y[offset:stop]
            if len(chunk) >= 5 * rate and np.std(chunk) > 0:
                try:
                    p = _block(chunk, rate, modality)
                except (ValueError, IndexError, ZeroDivisionError):
                    p = np.empty(0)
                lo = 0 if offset == 0 else overlap / 2
                hi = stop - offset if stop == len(y) else block + overlap / 2
                pieces.append(p[(p >= lo) & (p < hi)] + offset)
            if stop == len(y):
                break
        if pieces:
            p = np.unique(np.round(np.concatenate(pieces), 3))
            bt = np.interp(p, np.arange(len(clock)), clock)
            bt = bt[np.r_[True, np.diff(bt) > 0.25]] if len(bt) else bt
            found.append(bt)
            ids.append(np.full(len(bt), rid, int))
    return BeatSeries(np.concatenate(found) if found else np.empty(0),
                      np.concatenate(ids) if ids else np.empty(0, int),
                      float(t[0]), float(t[-1]), rate)
