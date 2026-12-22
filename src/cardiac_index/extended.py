"""Extended index I+ for 30 and 60 s windows (Equation 8 of the paper and its Supplementary Methods).

I+ adds three changes from the person's rest to the index I: the distance of six-beat patterns from the resting
patterns, the fraction of successive interval changes that reverse direction, and the change in heart rate.
The terms and constants were chosen on the 18 development datasets and tested once on independent data.
I+ has its own numerical scale. The 0-100 score and its bands apply to I only.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.spatial.distance import cdist

from .core import Reference, window_index
from .intervals import Intervals

WINDOWS = (30, 60)
MOTIF = 6           # consecutive log intervals per pattern
MIN_ROWS = 12       # patterns needed in the window and in the reference


@dataclass(frozen=True)
class PatternReference:
    """Resting medians of (heart rate, log change size, reversal fraction) and the resting patterns."""
    medians: np.ndarray
    views: tuple[np.ndarray, ...]
    origin: np.ndarray


def _clip(iv: Intervals, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = idx[iv.valid[idx]]
    return iv.t[idx], iv.rr[idx], iv.run[idx]


def _features(t: np.ndarray, rr: np.ndarray, run: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Three window statistics and the matrix of six-beat patterns inside uninterrupted runs."""
    linked = (run[:-1] == run[1:]) & (np.abs(np.diff(t) - rr[1:]) < 0.005)
    pairs = linked[1:] & linked[:-1]
    y = np.log(rr)
    dy = np.diff(y)
    values = np.array([60 / rr.mean() if len(rr) else np.nan, np.nan, np.nan])
    if len(rr) >= 10 and pairs.sum() >= 5:
        values[1] = np.log(0.003 + np.mean(np.abs(dy[linked])))
        values[2] = np.mean((dy[:-1] * dy[1:] < 0)[pairs])
    rows = np.empty((0, MOTIF))
    if len(rr) >= MOTIF:
        rows = np.lib.stride_tricks.sliding_window_view(y, MOTIF)
        rows = rows[np.lib.stride_tricks.sliding_window_view(linked, MOTIF - 1).all(1)]
    return values, rows


def _views(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape around the pattern's mean and successive changes, each normalised for amplitude."""
    def unit(a: np.ndarray) -> np.ndarray:
        return a / (0.002 + np.mean(np.abs(a)))
    return unit(rows - rows.mean(1, keepdims=True)), unit(np.diff(rows, axis=1))


def _distance(current: tuple[np.ndarray, ...], rest: tuple[np.ndarray, ...], same: bool = False) -> np.ndarray:
    out = []
    for a, b in zip(current, rest):
        d = cdist(a, b, "cityblock") / a.shape[1]
        if same:
            np.fill_diagonal(d, np.inf)
        out.append(np.log(0.05 + d.min(1)).mean())
    return np.array(out)


def pattern_reference(ref: Reference, window: float) -> PatternReference:
    """Fit the resting medians and patterns on calibration windows (step W/4, coverage of at least 70%)."""
    cal, (a, b) = ref.calibration, ref.rest
    stats, used = [], np.zeros(len(cal.t), bool)
    for s in np.arange(a, b - window + 1e-9, window / 4):
        idx = cal.select(s, s + window)
        if cal.rr[idx[cal.valid[idx]]].sum() / window < 0.7:
            continue
        used[idx] = True
        stats.append(_features(*_clip(cal, idx))[0])
    if not stats or not np.isfinite(stats).any(0).all():
        raise ValueError(f"Rest is too short or sparse for the extended index at {window:g} s")
    rows = _features(*_clip(cal, np.flatnonzero(used)))[1]
    views = _views(rows) if len(rows) >= MIN_ROWS else ()
    return PatternReference(np.nanmedian(np.array(stats), axis=0), views, _distance(views, views, True))


def combine(index: float, dh: float, df: float, drho: float, dpattern: float) -> float:
    """I+ from the unbounded index and the changes in heart rate, change size, reversals and patterns."""
    level = (np.arcsinh(index / np.sqrt(3)) + 4 * dpattern + max(0.0, np.tanh(6 * drho))
             + np.clip((dh - 2) / 4, 0, 2))
    exertion = max(min(max(dh / 22, 2 * df), 10 * drho), min(dh / 40, 2 + 10 * drho))
    return float(level - expit(10 * (exertion - 1)) * max(0.0, level - 2))


def extended_index(intervals: Intervals, ref: Reference, window: float = 60, step: float | None = None) -> pd.DataFrame:
    """Score retrospective windows with I+ (default step W/2), next to the index I.

    Columns: t0, t1, I, I+, the changes from rest d_hr (beats/min), d_change, d_reversal and d_pattern, and
    ``patterns``, which is False when too few six-beat patterns were available and d_pattern was set to zero.
    Windows that share intervals with the calibration rest have no I+ and no d_pattern, because they would be compared
    with their own patterns. Use a separate rest period to see resting values.
    Only the window lengths tested on independent data (30 and 60 s) are accepted.
    """
    if window not in WINDOWS:
        raise ValueError("The extended index is available for windows of 30 and 60 s")
    base = window_index(intervals, ref, window, step)
    fit = pattern_reference(ref, window)
    rows = []
    for w in base.itertuples():
        values, x = _features(*_clip(intervals, intervals.select(w.t0, w.t1)))
        dh, df, drho = values - fit.medians
        enough = bool(fit.views) and len(x) >= MIN_ROWS
        dp = float((_distance(_views(x), fit.views) - fit.origin).sum()) if enough else 0.0
        if w.t0 < ref.rest[1] and w.t1 > ref.rest[0]:
            dp = np.nan
        ok = np.isfinite([w.I, dh, df, drho, dp]).all()
        rows.append((combine(w.I, dh, df, drho, dp) if ok else np.nan, dh, df, drho, dp, enough))
    out = base[["t0", "t1", "I", "coverage", "n_beats"]].copy()
    out[["I+", "d_hr", "d_change", "d_reversal", "d_pattern", "patterns"]] = pd.DataFrame(
        rows, index=out.index, columns=["I+", "d_hr", "d_change", "d_reversal", "d_pattern", "patterns"])
    return out
