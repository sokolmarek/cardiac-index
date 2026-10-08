"""Renewal inverse Gaussian fitting and windowed cardiac index."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import invgauss

from .intervals import Intervals, clean, causal_clean, vectors
from .geometry import embedding, distance, karcher_mean
from .scoring import population_entry, add_scores


@dataclass(frozen=True)
class RenewalModel:
    """Resting inverse Gaussian mean, shape and calibration count."""
    mu: float
    lam: float
    n_fit: int

    def rescale(self, rr: np.ndarray) -> np.ndarray:
        """Probability integral transform, clipped away from 0 and 1."""
        return np.clip(invgauss.cdf(rr, self.mu / self.lam, scale=self.lam), 1e-9, 1 - 1e-9)


def misfit(u: np.ndarray) -> tuple[float, float]:
    """Return exact Kolmogorov K and signed S for finite rescaled intervals."""
    u = np.sort(np.asarray(u, float))
    u = u[np.isfinite(u)]
    n = len(u)
    if not n:
        return np.nan, np.nan
    plus = np.max(np.arange(1, n + 1) / n - u)
    minus = np.max(u - np.arange(n) / n)
    return float(np.sqrt(n) * max(plus, minus)), float(np.sqrt(n) * (plus - minus))


@dataclass
class Reference:
    """Personal rest fit, including independent window and pooled online references."""
    model: RenewalModel
    center: float
    scale: float
    rest: tuple[float, float]
    calibration: Intervals
    online_spd: np.ndarray
    online_context: Intervals
    windows: dict[float, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    online_medians: dict[tuple[float, float], np.ndarray] = field(default_factory=dict)


def fit_reference(intervals: Intervals, rest: tuple[float, float] | None = None) -> Reference:
    """Fit the resting model and SPD reference (default first 180 s, minimum 60 s).

    The rest duration must be observed and at least 70% covered by valid intervals.
    Constant intervals cannot support a dispersion model and raise ValueError.
    Online centering retains the original recording through rest end, without
    resetting filters at rest start. External exclusions always remain excluded.
    """
    if rest is None:
        rest = (float(intervals.start), min(float(intervals.start) + 180, float(intervals.end)))
    a, b = map(float, rest)
    if not np.isfinite([a, b]).all() or b - a < 60:
        raise ValueError("A resting segment of at least 60 s is required")
    if a < intervals.start - 1e-8 or b > intervals.end + 1e-8:
        raise ValueError("Rest must lie inside the recording clock")
    cal = intervals.subset(a, b)
    # Reclean within rest, so neither its median gate nor its vectors sees task data.
    cal.valid = clean(cal.rr, cal.run) & ~cal.excluded
    cal.causal_valid = causal_clean(cal.t, cal.rr) & ~cal.excluded
    y = cal.rr[cal.valid]
    if len(y) < 30 or y.sum() / (b - a) < 0.7:
        raise ValueError("Rest needs at least 30 valid intervals and 70% coverage")
    mu, sd = float(np.mean(y)), float(np.std(y, ddof=0))
    if sd < 1e-8:
        raise ValueError("Rest intervals have insufficient variation")
    lam = float(1 / np.mean((y - mu) ** 2 / (mu ** 2 * y)))
    p = embedding(vectors(cal, mu, sd), min_rows=20, shrink=0.1)
    if p is None:
        raise ValueError("Rest needs at least 20 complete four-interval delay vectors")
    context = intervals.subset(intervals.start, b)
    return Reference(RenewalModel(mu, lam, len(y)), mu, sd, (a, b), cal, p, context)


def _raw_windows(iv: Intervals, ref: Reference, window: float, starts: np.ndarray,
                 pref: np.ndarray | None = None, *, reference_pass: bool = False) -> tuple[pd.DataFrame, list[np.ndarray]]:
    x = vectors(iv, ref.center, ref.scale)
    u = ref.model.rescale(iv.rr)
    min_n = 4 if window < 20 else 8
    rows, ps = [], []
    for s in starts:
        idx = iv.select(s, s + window)
        good = idx[iv.valid[idx]]
        coverage = float(iv.rr[good].sum() / window)
        k, d, signed = np.nan, np.nan, np.nan
        p = embedding(x[idx], min_rows=min_n)
        if p is not None and (coverage >= 0.7 or reference_pass):
            ps.append(p)
        if coverage >= 0.7:
            if len(good) >= min_n:
                k, signed = misfit(u[good])
            if p is not None:
                if pref is not None:
                    d = distance(pref, p)
        rows.append({"t0": float(s), "t1": float(s + window), "K": k, "D": d,
                     "S": signed, "coverage": coverage, "n_beats": len(good)})
    return pd.DataFrame(rows, columns=["t0", "t1", "K", "D", "S", "coverage", "n_beats"]), ps


def window_reference(ref: Reference, window: float) -> tuple[np.ndarray, np.ndarray]:
    """Build a Karcher reference and component medians at calibration step W/4."""
    if window not in ref.windows:
        a, b = ref.rest
        starts = np.arange(a, b - window + 1e-9, window / 4)
        _, matrices = _raw_windows(ref.calibration, ref, window, starts, reference_pass=True)
        if len(matrices) < 2:
            raise ValueError(f"Rest is too short or sparse for two {window:g} s calibration windows")
        pref = karcher_mean(matrices)
        cal, _ = _raw_windows(ref.calibration, ref, window, starts, pref)
        med = cal[["K", "D", "S"]].median().to_numpy(float)
        if not np.isfinite(med).all():
            raise ValueError("Calibration components are undefined")
        ref.windows[window] = pref, med
    return ref.windows[window]


def window_index(intervals: Intervals, ref: Reference, window: float = 30,
                 step: float | None = None, *, scale: str = "surprise") -> pd.DataFrame:
    """Score retrospective windows (default step W/2), retaining failed gates as NaN rows.

    Intervals must open inside the window. Delay vectors may reach back before
    evaluation starts, while all calibration vectors stay inside rest.
    Offline centred cleaning can use later beats. Window outputs are not causal.
    Population constants are available for W = 10, 15, 30, 60, 90, 120 s.
    """
    entry = population_entry("windows", window)
    step = window / 2 if step is None else float(step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Window step must be positive and finite")
    pref, med = window_reference(ref, window)
    starts = np.arange(intervals.start, intervals.end - window + 1e-9, step)
    out, _ = _raw_windows(intervals, ref, window, starts, pref)
    z = (out[["K", "D", "S"]].to_numpy(float) - med) / np.array([entry["sigma"][c] for c in ("K", "D", "S")])
    out[["K~", "D~", "S~"]] = z
    out["I"] = z.sum(1) / np.sqrt(3)
    return add_scores(out, entry, scale)
