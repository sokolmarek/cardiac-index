"""Interval cleaning, run boundaries and clock support, in seconds."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import median_filter


def connected_stretches(t: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Stretch IDs from opening-to-previous-closing continuity within 1e-6 s."""
    if not len(t):
        return np.empty(0, int)
    connected = np.r_[False, np.abs(t[1:] - rr[1:] - t[:-1]) <= 1e-6]
    return np.cumsum(~connected) - 1


def causal_clean(t: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Clean with the in-bounds median of the current and ten preceding positions."""
    return clean(rr, connected_stretches(t, rr), causal=True)


def clean(rr: np.ndarray, run: np.ndarray, causal: bool = False) -> np.ndarray:
    """Apply 0.3–2.0 s bounds and a 25% local median gate per run.

    Offline uses the reference's centred 11-interval median. Online uses
    at most 11 intervals ending at the current beat, without future values.
    """
    bounded = np.isfinite(rr) & (rr >= 0.3) & (rr <= 2.0)
    valid = bounded.copy()
    for r in np.unique(run):
        idx = np.flatnonzero(run == r)
        x = rr[idx]
        if causal:
            for j, i in enumerate(idx):
                past = x[max(0, j - 10):j + 1]
                past = past[(past >= 0.3) & (past <= 2.0)]
                med = np.median(past) if len(past) else 1.0
                valid[i] &= abs(rr[i] / med - 1.0) <= 0.25
        else:
            good = bounded[idx]
            filled = np.where(good, x, np.median(x[good]) if good.any() else 1.0)
            med = median_filter(filled, size=11, mode="nearest")
            valid[idx] &= np.abs(x / med - 1.0) <= 0.25
    return valid


@dataclass
class Intervals:
    """Intervals closing at ``t``, validity and contiguous run identifiers.

    ``start`` and ``end`` describe the recording clock, including missing data.
    ``causal_valid`` is separate from the offline centred cleaning mask.
    ``excluded`` preserves external quality exclusions through all recleaning.
    """

    t: np.ndarray
    rr: np.ndarray
    valid: np.ndarray
    run: np.ndarray
    start: float | None = None
    end: float | None = None
    causal_valid: np.ndarray | None = None
    excluded: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.t, self.rr = np.asarray(self.t, float), np.asarray(self.rr, float)
        self.valid, self.run = np.asarray(self.valid, bool), np.asarray(self.run, int)
        if any(a.ndim != 1 or len(a) != len(self.t) for a in (self.t, self.rr, self.valid, self.run)):
            raise ValueError("Interval arrays must be one-dimensional and have equal lengths")
        if not np.isfinite(self.t).all() or not np.isfinite(self.rr).all() or np.any(self.rr <= 0):
            raise ValueError("Interval times and positive durations must be finite")
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("Closing times must be strictly increasing")
        opening = self.t - self.rr
        if np.any(opening[1:] < self.t[:-1] - 1e-6):
            raise ValueError("Intervals overlap: an opening precedes the previous closing beat by more than 1e-6 s")
        self.causal_valid = causal_clean(self.t, self.rr) if self.causal_valid is None else np.asarray(self.causal_valid, bool)
        if self.causal_valid.shape != self.valid.shape:
            raise ValueError("Causal validity must match interval shape")
        self.excluded = np.zeros(len(self.t), bool) if self.excluded is None else np.asarray(self.excluded, bool)
        if self.excluded.shape != self.valid.shape:
            raise ValueError("Exclusion mask must match interval shape")
        self.valid = self.valid & ~self.excluded
        self.causal_valid = self.causal_valid & ~self.excluded
        if self.start is None:
            self.start = float(self.t[0] - self.rr[0]) if len(self.t) else 0.0
        if self.end is None:
            self.end = float(self.t[-1]) if len(self.t) else self.start
        if not np.isfinite([self.start, self.end]).all() or self.end < self.start:
            raise ValueError("Recording clock must have finite ordered bounds")
        if len(self.t) and (opening.min() < self.start - 1e-6 or self.t[-1] > self.end + 1e-6):
            raise ValueError("Recording bounds must enclose every interval opening and closing")

    @classmethod
    def from_beats(cls, times: np.ndarray, run_id: np.ndarray | None = None,
                   *, start: float | None = None, end: float | None = None,
                   excluded: np.ndarray | None = None) -> Intervals:
        """Clean beat times in seconds, never forming intervals across runs.

        Without explicit run IDs, gaps longer than 5 s start a new run.
        Pass run IDs from a detector to retain all known signal boundaries.
        The optional exclusion mask matches the retained interval rows.
        """
        t = np.asarray(times, float)
        if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Beat times must be a finite, strictly increasing vector")
        r = np.r_[0, np.cumsum(np.diff(t) > 5)] if len(t) else np.empty(0, int)
        if run_id is not None:
            given = np.asarray(run_id)
            if given.shape != t.shape:
                raise ValueError("Run IDs must match beat times")
            r = np.r_[0, np.cumsum(given[1:] != given[:-1])] if len(t) else r
        same = np.diff(r) == 0
        rr, tt, rn = np.diff(t)[same], t[1:][same], r[1:][same]
        return cls(tt, rr, clean(rr, rn), rn,
                   float(t[0]) if start is None and len(t) else start,
                   float(t[-1]) if end is None and len(t) else end,
                   causal_clean(tt, rr), excluded)

    @classmethod
    def from_rr(cls, rr: np.ndarray, *, units: str = "s", start: float = 0.0,
                excluded: np.ndarray | None = None) -> Intervals:
        """Convert positive RR durations, retaining long invalid intervals for online resets."""
        if units not in ("s", "ms"):
            raise ValueError("units must be 's' or 'ms'")
        values = np.asarray(rr, float) / (1000 if units == "ms" else 1)
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("RR durations must be a positive finite vector")
        return cls.from_beats(np.r_[start, start + np.cumsum(values)],
                              np.zeros(len(values) + 1, int), excluded=excluded)

    def select(self, t0: float, t1: float) -> np.ndarray:
        """Indices closing in [t0, t1), with opening beat at or after t0."""
        a, b = np.searchsorted(self.t, [t0, t1])
        idx = np.arange(a, b)
        return idx[self.t[idx] - self.rr[idx] >= t0]

    def subset(self, t0: float, t1: float) -> Intervals:
        """Restrict the clock and intervals to a segment."""
        i = self.select(t0, t1)
        return Intervals(self.t[i], self.rr[i], self.valid[i], self.run[i],
                         t0, t1, self.causal_valid[i], self.excluded[i])


def vectors(iv: Intervals, center: float, scale: float, *, causal: bool = False) -> np.ndarray:
    """Four-interval delay vectors aligned to closing beats, NaN at breaks."""
    valid = iv.causal_valid if causal else iv.valid
    out = np.full((len(iv.t), 4), np.nan)
    if len(iv.t) < 4:
        return out
    x = np.where(valid, (iv.rr - center) / scale, np.nan)
    v = np.lib.stride_tricks.sliding_window_view(x, 4)
    runs = np.lib.stride_tricks.sliding_window_view(iv.run, 4)
    connected = np.isclose(iv.t[1:] - iv.rr[1:], iv.t[:-1], rtol=0, atol=1e-6 if causal else 1e-8)
    links = np.lib.stride_tricks.sliding_window_view(connected, 3)
    same = np.ones(len(v), bool) if causal else (runs == runs[:, :1]).all(1)
    ok = np.isfinite(v).all(1) & same & links.all(1)
    out[3:][ok] = v[ok]
    return out
