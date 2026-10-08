"""Causal exponential beat filters and an explicit integer-second output grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .core import Reference
from .intervals import Intervals, vectors
from .geometry import invsqrt, gaussian_matrix
from .scoring import population_entry, add_scores

GRID = np.linspace(0.03125, 0.96875, 31)


def causal_smooth(values: np.ndarray, smooth: float = 20) -> np.ndarray:
    """EMA on a 1 Hz grid, retaining NaNs and resetting after more than 5 missing seconds."""
    if not np.isfinite(smooth) or smooth < 0:
        raise ValueError("smooth must be finite and nonnegative")
    x = np.asarray(values, float)
    if smooth == 0:
        return x.copy()
    a = 1 - np.exp(-1 / smooth)
    out = np.full(len(x), np.nan)
    state, gap = np.nan, 0
    for i, value in enumerate(x):
        if not np.isfinite(value):
            gap += 1
            if gap > 5:
                state = np.nan
            continue
        state = value if not np.isfinite(state) else state + a * (value - state)
        out[i] = state
        gap = 0
    return out


def _beat_components(iv: Intervals, ref: Reference, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Update weighted sums and squared weights once per closing beat."""
    n = len(iv.t)
    components = np.full((n, 3), np.nan)
    run_start = np.empty(n)
    x = vectors(iv, ref.center, ref.scale, causal=True)
    u = ref.model.rescale(iv.rr)
    rh = invsqrt(ref.online_spd)
    sw = sw2 = sv = sv2 = 0.0
    ecdf = np.zeros(len(GRID))
    sx, sxx = np.zeros(4), np.zeros((4, 4))
    start = 0.0
    for i in range(n):
        reset = (i == 0 or iv.t[i] - iv.rr[i] - iv.t[i - 1] > 5 or iv.rr[i] > 5)
        if reset:
            sw = sw2 = sv = sv2 = 0.0
            ecdf.fill(0)
            sx.fill(0)
            sxx.fill(0)
            start = iv.t[i] if iv.rr[i] > 5 else iv.t[i] - iv.rr[i]
        run_start[i] = start
        elapsed = 0.0 if reset else iv.t[i] - iv.t[i - 1]
        a = float(np.exp(-elapsed / tau))
        sw, sw2 = a * sw, a * a * sw2
        sv, sv2 = a * sv, a * a * sv2
        ecdf *= a
        sx *= a
        sxx *= a
        if iv.causal_valid[i]:
            sw += 1
            sw2 += 1
            ecdf += u[i] <= GRID
        if np.isfinite(x[i]).all():
            sv += 1
            sv2 += 1
            sx += x[i]
            sxx += np.outer(x[i], x[i])
        if sw > 0:
            dev = ecdf / sw - GRID
            neff = sw * sw / sw2
            components[i, 0] = np.sqrt(neff) * np.max(np.abs(dev))
            components[i, 2] = np.sqrt(neff) * (np.max(dev) - np.max(-dev))
        if sv2 > 0 and sv * sv / sv2 >= 6:
            mu = sx / sv
            cov = sxx / sv - np.outer(mu, mu)
            cov = 0.9 * cov + 0.1 * np.eye(4) * max(np.trace(cov) / 4, 1e-6) + 1e-10 * np.eye(4)
            p = gaussian_matrix(mu, cov)
            mat = rh @ p @ rh
            lw = np.log(np.maximum(np.linalg.eigvalsh((mat + mat.T) / 2), 1e-15))
            components[i, 1] = np.linalg.norm(lw)
    return components, run_start


def _second_components(iv: Intervals, ref: Reference, tau: float) -> pd.DataFrame:
    grid = np.arange(np.ceil(iv.start), np.floor(iv.end) + 1, dtype=int)
    out = pd.DataFrame({"t": grid})
    out[["K", "D", "S"]] = np.nan
    out["coverage"] = 0.0
    if not len(iv.t):
        return out
    components, starts = _beat_components(iv, ref, tau)
    last = np.searchsorted(iv.t, grid, side="right") - 1
    exists = last >= 0
    at = np.maximum(last, 0)
    span = min(tau, 30)
    # Only intervals already closed at this second contribute coverage.
    valid_rr = np.where(iv.causal_valid, iv.rr, 0.0)
    cumulative = np.r_[0.0, np.cumsum(valid_rr)]
    left = np.searchsorted(iv.t, grid - span, side="right")
    coverage = cumulative[at + 1] - cumulative[left]
    crossing = np.minimum(left, len(iv.t) - 1)
    excess = np.maximum(grid - span - (iv.t[crossing] - iv.rr[crossing]), 0)
    coverage -= np.where((left <= last) & iv.causal_valid[crossing], np.minimum(excess, iv.rr[crossing]), 0)
    coverage = np.where(exists, np.maximum(coverage, 0) / span, 0)
    ok = exists & (grid - iv.t[at] <= 3) & (grid - starts[at] >= tau) & (coverage >= 0.7)
    out.loc[ok, ["K", "D", "S"]] = components[at[ok]]
    out["coverage"] = coverage
    return out


def calibration_medians(ref: Reference, tau: float, smooth: float) -> np.ndarray:
    """Center smoothed components on at least 30 defined seconds inside rest."""
    key = (tau, smooth)
    if key not in ref.online_medians:
        cal = _second_components(ref.online_context, ref, tau)
        for component in ("K", "D", "S"):
            cal[component] = causal_smooth(cal[component].to_numpy(float), smooth)
        a, b = ref.rest
        rest = cal.loc[(cal.t >= a) & (cal.t < b), ["K", "D", "S"]]
        counts = rest.notna().sum()
        if (counts < 30).any():
            support = ", ".join(f"{c}={counts[c]}" for c in counts.index)
            raise ValueError(f"Online calibration needs at least 30 defined seconds per component inside rest ({support})")
        ref.online_medians[key] = rest.median().to_numpy(float)
    return ref.online_medians[key]


def beat_index(intervals: Intervals, ref: Reference, tau: float = 30, smooth: float = 20,
               *, scale: str = "surprise") -> pd.DataFrame:
    """Return one row at every integer second, including gaps and warm-up NaNs.

    State uses only beats closing at or before the displayed second. Missing
    beats older than 3 s, coverage below 70% of trailing min(tau,30) s and the
    first tau s of each run are blanked. The bundled CDF uses smooth=20 s.
    Other smoothing choices retain the same population mapping.
    K, D and S are smoothed separately before calibration centering and fusion.
    Calibration runs continuously from the reference recording start and selects
    only rest_start <= t < rest_end. I_raw is the smooth=0 index with its own
    smooth=0 calibration medians. I is never smoothed again. With a reference
    fitted before the scored period, outputs are causal for supplied beat times.
    """
    entry = population_entry("online", tau)
    if not np.isfinite(smooth) or smooth < 0:
        raise ValueError("smooth must be finite and nonnegative")
    med = calibration_medians(ref, tau, smooth)
    raw_med = calibration_medians(ref, tau, 0)
    out = _second_components(intervals, ref, tau)
    sigma = np.array([entry["sigma"][c] for c in ("K", "D", "S")])
    out["I_raw"] = ((out[["K", "D", "S"]].to_numpy(float) - raw_med) / sigma).sum(1) / np.sqrt(3)
    for component in ("K", "D", "S"):
        out[component] = causal_smooth(out[component].to_numpy(float), smooth)
    z = (out[["K", "D", "S"]].to_numpy(float) - med) / sigma
    out[["K~", "D~", "S~"]] = z
    out["I"] = z.sum(1) / np.sqrt(3)
    out = add_scores(out, entry, scale)
    out.attrs.update(tau=tau, smooth=smooth, population_smooth=entry["smooth"])
    return out
