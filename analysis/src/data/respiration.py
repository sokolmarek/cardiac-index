"""Deterministic respiratory-belt processing for fixed-length windows.

The belt's raw DC level is dominated by placement and fastening.  Features
computed here therefore use a detrended, 0.1--0.7 Hz band-passed signal.
Participant normalization is deliberately absent: if used, it belongs inside
training folds so validation/test participants cannot influence preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as scipy_signal


@dataclass
class RespWindowStats:
    breathing_rate_bpm: float
    rate_sd_bpm: float
    rate_rmssd_bpm: float
    detrended_amplitude_mean: float
    detrended_amplitude_sd: float
    valid_signal_fraction: float
    n_breaths: int
    qc_flag: str | None


def _empty(valid_fraction: float) -> RespWindowStats:
    return RespWindowStats(
        breathing_rate_bpm=float("nan"),
        rate_sd_bpm=float("nan"),
        rate_rmssd_bpm=float("nan"),
        detrended_amplitude_mean=float("nan"),
        detrended_amplitude_sd=float("nan"),
        valid_signal_fraction=valid_fraction,
        n_breaths=0,
        qc_flag="implausible_resp_rate",
    )


def process_resp_window(signal: np.ndarray, fs: float) -> RespWindowStats:
    """Extract rate, rate variability, and detrended amplitude statistics.

    Non-finite samples are counted in ``valid_signal_fraction`` and linearly
    interpolated only for filtering/peak detection. They are never represented
    as measured data. Windows with too little usable or varying signal receive
    ``implausible_resp_rate`` rather than causing the adapter to fail.
    """
    x = np.asarray(signal, dtype=float).ravel()
    if x.size == 0 or not np.isfinite(fs) or fs <= 0:
        return _empty(0.0)

    valid = np.isfinite(x)
    valid_fraction = float(valid.mean())
    if valid.sum() < max(3, int(2 * fs)):
        return _empty(valid_fraction)

    if not valid.all():
        positions = np.arange(x.size)
        x = np.interp(positions, positions[valid], x[valid])
    if np.std(x) <= np.finfo(float).eps:
        return _empty(valid_fraction)

    detrended = scipy_signal.detrend(x, type="linear")
    try:
        sos = scipy_signal.butter(4, [0.1, 0.7], btype="bandpass", fs=fs, output="sos")
        filtered = scipy_signal.sosfiltfilt(sos, detrended)
    except ValueError:
        return _empty(valid_fraction)

    amplitude = np.abs(scipy_signal.hilbert(filtered))
    amp_mean = float(np.mean(amplitude))
    amp_sd = float(np.std(amplitude))
    if not np.isfinite(amp_mean) or amp_mean <= np.finfo(float).eps:
        return _empty(valid_fraction)

    # At most 40 breaths/min means consecutive inspiratory peaks should be
    # separated by at least 1.5 s. Prominence relative to the filtered scale
    # suppresses small noise ripples without depending on belt DC magnitude.
    peaks, _ = scipy_signal.find_peaks(
        filtered,
        distance=max(1, int(fs * 60.0 / 40.0)),
        prominence=max(float(np.std(filtered)) * 0.25, np.finfo(float).eps),
    )
    intervals_s = np.diff(peaks) / fs
    rates = 60.0 / intervals_s if intervals_s.size else np.array([], dtype=float)
    breathing_rate = float(60.0 / np.mean(intervals_s)) if intervals_s.size else float("nan")
    rate_sd = float(np.std(rates, ddof=1)) if rates.size >= 2 else float("nan")
    rate_rmssd = float(np.sqrt(np.mean(np.diff(rates) ** 2))) if rates.size >= 2 else float("nan")
    qc_flag = None
    if len(peaks) < 4 or not np.isfinite(breathing_rate) or not (4.0 <= breathing_rate <= 40.0):
        qc_flag = "implausible_resp_rate"

    return RespWindowStats(
        breathing_rate_bpm=breathing_rate,
        rate_sd_bpm=rate_sd,
        rate_rmssd_bpm=rate_rmssd,
        detrended_amplitude_mean=amp_mean,
        detrended_amplitude_sd=amp_sd,
        valid_signal_fraction=valid_fraction,
        n_breaths=int(len(peaks)),
        qc_flag=qc_flag,
    )
