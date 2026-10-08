"""Beat intervals shared by the index and every comparator (one cleaning rule for all)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

RR_MIN_S, RR_MAX_S = 0.3, 2.0      # 30–200 bpm
LOCAL_DEV_MAX = 0.25               # |RR / local median - 1|; missed/extra/ectopic beats
LOCAL_MEDIAN_BEATS = 11


@dataclass
class Intervals:
    t: np.ndarray       # time of the beat that closes each interval (s)
    rr: np.ndarray      # interval (s)
    valid: np.ndarray   # passes the cleaning rule
    run: np.ndarray     # contiguous run id (intervals never bridge runs)


def from_beats(t: np.ndarray, run_id: np.ndarray) -> Intervals:
    t = np.asarray(t, float)
    run_id = np.asarray(run_id)
    if len(t) < 2:
        return Intervals(np.empty(0), np.empty(0), np.empty(0, bool), np.empty(0, int))
    same = np.diff(run_id) == 0
    rr = np.diff(t)[same]
    tt = t[1:][same]
    rn = run_id[1:][same]
    valid = (rr >= RR_MIN_S) & (rr <= RR_MAX_S)
    # local median per run
    dev_ok = np.ones_like(valid)
    for r in np.unique(rn):
        idx = np.flatnonzero(rn == r)
        x = rr[idx].copy()
        x[~valid[idx]] = np.nan
        filled = np.where(np.isnan(x), np.nanmedian(x) if np.isfinite(x).any() else 1.0, x)
        med = median_filter(filled, size=LOCAL_MEDIAN_BEATS, mode="nearest")
        dev_ok[idx] = np.abs(rr[idx] / med - 1.0) <= LOCAL_DEV_MAX
    return Intervals(tt, rr, valid & dev_ok, rn)


def window(iv: Intervals, t0: float, t1: float) -> Intervals:
    """Intervals whose closing beat lies in [t0, t1) and whose opening beat is >= t0."""
    sel = (iv.t >= t0) & (iv.t < t1) & (iv.t - iv.rr >= t0)
    return Intervals(iv.t[sel], iv.rr[sel], iv.valid[sel], iv.run[sel])


def valid_segments(iv: Intervals) -> list[np.ndarray]:
    """Maximal stretches of consecutive valid intervals in one run (index arrays)."""
    out, cur = [], []
    for i in range(len(iv.rr)):
        if iv.valid[i] and (not cur or iv.run[i] == iv.run[cur[-1]]):
            cur.append(i)
        else:
            if len(cur):
                out.append(np.asarray(cur))
            cur = [i] if iv.valid[i] else []
    if cur:
        out.append(np.asarray(cur))
    return out
