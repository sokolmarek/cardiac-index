"""Causal beat-by-beat index: exponentially forgetting versions of the three components, on a 1 Hz grid.

The rules below are shared with the public toolkit (toolkit/src/cardiac_index/online.py); the population constants it
ships are computed from this engine, so the two must stay identical (toolkit/tests/research_parity.py).

Cleaning (causal): an interval is valid when it lies in 0.3-2.0 s and within 25 % of the median of the in-bounds
intervals among itself and the ten preceding positions of its connected stretch (opening beat = previous closing beat).
Runs: a new run starts when an interval opens more than GAP_S after the previous closing beat or is itself longer than
GAP_S; every run starts from a zero state (run start = opening time of its first interval, or its closing time when the
interval is longer than GAP_S).
At every beat k the state is summarised with exponential forgetting in elapsed time, time constant tau (seconds):
    per-beat decay a_k = exp(-(t_k - t_{k-1}) / tau) (valid or not), weights w_k = 1 for valid beats with a defined
    residual, else 0, EW mean of x = S(w x) / S(w), effective n = S(w)^2 / S2(w^2), with S_k = a_k S_{k-1} + input_k
    and S2 using a_k^2.
Nothing depends on future beats.
Components (same meaning as the window statistics):
    K  Kolmogorov misfit of the renewal-model residuals u0: sqrt(n_eff) * max |F_w(g) - g| over a 31-point grid
       of the exponentially weighted ECDF;
    S  signed Kolmogorov statistic of the same ECDF: sqrt(n_eff) * (max(F_w - g) - max(g - F_w)); > 0 when the
       beats arrive earlier (the heart is faster) than the resting model predicts;
    D  affine-invariant distance between the EW Gaussian embedding of standardised 4-dim delay vectors and the
       pooled calibration embedding (calibration vectors whose four intervals all lie inside the calibration span);
    L  signed level of the history-model residuals: sqrt(n_eff) * EW mean of -Phi^-1(u8) (clipped at +-3).
HRV-type comparators with the same memory: EW heart rate (60 / EW mean RR), EW RMSSD, EW SD of RR.
Output grid (`online_unit`): one row per integer second t from the start to the end of every recording (its first
interval or labelled span to its last beat or labelled span), holding the state after the last beat closing at or
before t. A second is undefined (NaN) when no beat closed in the last STALE_S seconds, during the first tau seconds of a
run (warm-up of the zero-state filters), or when valid closed intervals cover less than 70 % of [t - min(tau, 30), t].
Optionally every quantity is then smoothed with a causal exponential moving average of time constant `smooth` seconds
on the grid: undefined seconds stay undefined and hold the state, which restarts after more than RESET_S consecutive
undefined seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import riemann as R
from .stream import _vectors

GRID = np.linspace(0.03125, 0.96875, 31)
STALE_S = 3.0          # a second without a beat for longer than this is undefined
GAP_S = 5.0            # a gap or an interval longer than this starts a new run (filters restart)
MIN_COVER = 0.7        # share of the trailing min(tau, 30) s covered by valid intervals
RESET_S = 5            # the output smoothing restarts after more than this many undefined seconds
CONNECT_S = 1e-6       # an interval is connected when it opens within this of the previous closing beat
QUANT = ["K", "S", "L", "D", "hr", "rmssd", "sdnn"]


def _ew_tv(xw: np.ndarray, dlog: np.ndarray, chunk: float = 50.0) -> np.ndarray:
    """S_k = a_k S_{k-1} + xw_k with log a_k = dlog_k <= 0 and zero initial state, for 1-D or 2-D xw (rows = beats).
    The first row of every chunk is a direct recurrence step (any decay, no division); the rows after it use the
    closed form exp(L_i - L_b) within at most `chunk` e-foldings of it."""
    xw = np.asarray(xw, float)
    dlog = np.asarray(dlog, float)
    n = len(dlog)
    out = np.empty_like(xw)
    L = np.cumsum(dlog)
    carry = np.zeros(xw.shape[1:])
    b = 0
    while b < n:
        out[b] = np.exp(dlog[b]) * carry + xw[b]
        e = max(int(np.searchsorted(L[b] - L, chunk, side="right")), b + 1)
        if e > b + 1:
            M = L[b + 1:e] - L[b]                                  # in [-chunk, 0]
            f = np.exp(M) if xw.ndim == 1 else np.exp(M)[:, None]
            out[b + 1:e] = f * (out[b] + np.cumsum(xw[b + 1:e] / f, axis=0))
        carry = out[e - 1]
        b = e
    return out


def _ew_mean(x, w, dlog):
    """EW weighted mean and effective n (x may be 2-D with one column per quantity)."""
    xs = np.where((w > 0) if np.ndim(x) == 1 else (w > 0)[:, None], x, 0.0)
    ww = w if np.ndim(x) == 1 else w[:, None]
    sx = _ew_tv(ww * xs, dlog)
    sw = _ew_tv(w, dlog)
    sw2 = _ew_tv(w * w, 2.0 * dlog)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sx / (sw if np.ndim(x) == 1 else sw[:, None])
        return mean, sw ** 2 / sw2


def causal_valid(t: np.ndarray, rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal cleaning mask and connected-stretch ids (see the module docstring)."""
    t, rr = np.asarray(t, float), np.asarray(rr, float)
    conn = np.r_[False, np.abs(t[1:] - rr[1:] - t[:-1]) <= CONNECT_S]
    stretch = np.cumsum(~conn) - 1
    bounded = np.isfinite(rr) & (rr >= 0.3) & (rr <= 2.0)
    x = pd.Series(np.where(bounded, rr, np.nan))
    med = x.groupby(stretch).rolling(11, min_periods=1).median().to_numpy()   # groups are contiguous and ordered
    med = np.where(np.isfinite(med), med, 1.0)
    return bounded & (np.abs(rr / med - 1.0) <= 0.25), stretch


def online_run(t, rr, valid, seg, u0, u8, center, scale, Pref, tau):
    """Components for one run of beats (arrays sorted by time, zero initial state); causal in time."""
    n = len(t)
    dt = np.r_[0.0, np.diff(t)]                      # elapsed time per beat (the first decays a zero state)
    dlog = -np.maximum(dt, 0.0) / tau
    out = {}
    # K, S: EW ECDF of u0 on a grid
    w0 = (valid & np.isfinite(u0)).astype(float)
    uu = np.where(w0 > 0, u0, 0.5)
    F, neff0 = _ew_mean((uu[:, None] <= GRID[None, :]).astype(float), w0, dlog)
    dev = F - GRID
    out["K"] = np.sqrt(neff0) * np.nanmax(np.abs(dev), axis=1)
    out["S"] = np.sqrt(neff0) * (np.nanmax(dev, axis=1) - np.nanmax(-dev, axis=1))
    # L: EW mean of residual z (history model)
    w8 = (valid & np.isfinite(u8)).astype(float)
    z8 = np.clip(ndtri(np.clip(np.where(w8 > 0, u8, 0.5), 1e-9, 1 - 1e-9)), -3, 3)
    mz, neff8 = _ew_mean(z8, w8, dlog)
    out["L"] = -np.sqrt(neff8) * mz
    # D: EW Gaussian embedding of standardised delay vectors vs the calibration embedding
    x = np.where(valid, (rr - center) / scale, np.nan)
    X = _vectors(x, seg, 4)
    wv = np.isfinite(X).all(1).astype(float)
    X0 = np.nan_to_num(X)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    mom = np.column_stack([X0] + [X0[:, i] * X0[:, j] for i, j in pairs])
    mm, neffv = _ew_mean(mom, wv, dlog)
    mu = mm[:, :4]
    M2 = np.empty((n, 4, 4))
    for c, (i, j) in enumerate(pairs):
        M2[:, i, j] = M2[:, j, i] = mm[:, 4 + c]
    D = np.full(n, np.nan)
    if Pref is not None:
        Rih = R.sqrtm_inv(Pref)
        ok = np.isfinite(mu).all(1) & (neffv >= 6)
        for k in np.flatnonzero(ok):
            C = M2[k] - np.outer(mu[k], mu[k])
            C = 0.9 * C + 0.1 * np.eye(4) * max(np.trace(C) / 4, 1e-6) + 1e-10 * np.eye(4)
            P = np.empty((5, 5))
            P[:4, :4] = C + np.outer(mu[k], mu[k])
            P[:4, 4] = P[4, :4] = mu[k]
            P[4, 4] = 1.0
            A = Rih @ P @ Rih
            lw = np.log(np.maximum(np.linalg.eigvalsh((A + A.T) / 2), 1e-15))
            D[k] = np.sqrt(np.sum(lw ** 2))
    out["D"] = D
    # comparators with the same memory
    wr = valid.astype(float)
    m12, _ = _ew_mean(np.column_stack([rr, rr ** 2]), wr, dlog)
    mrr = m12[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["hr"] = 60.0 / mrr
    d = np.diff(rr, prepend=np.nan)
    wd = (valid & np.r_[False, valid[:-1]] & np.r_[False, seg[1:] == seg[:-1]] & (seg >= 0)).astype(float)
    ms, _ = _ew_mean(np.nan_to_num(d) ** 2, wd, dlog)
    out["rmssd"] = np.sqrt(ms)
    out["sdnn"] = np.sqrt(np.maximum(m12[:, 1] - mrr ** 2, 0))
    out["neff"] = neff8
    return out


def calib_pref(beats: pd.DataFrame, spans: pd.DataFrame, center: float, scale: float):
    """Pooled Gaussian embedding of the calibration delay vectors whose four intervals all lie inside the
    calibration span (the online reference)."""
    Xs = []
    for r in spans[spans.role == "calib_fit"].itertuples():
        b = beats[beats.rec == r.rec].sort_values("t")
        x = np.where(b.valid, (b.rr - center) / scale, np.nan)
        X = _vectors(x, b.seg.to_numpy(), 4)
        opening = (b.t - b.rr).to_numpy()
        first = np.full(len(b), -np.inf)
        first[3:] = opening[:-3]                      # opening time of the earliest interval of each vector
        sel = ((b.t >= r.t0) & (b.t < r.t1)).to_numpy() & (first >= r.t0)
        Xs.append(X[sel])
    if not Xs:
        return None
    X = np.concatenate(Xs)
    X = X[np.isfinite(X).all(1)]
    return R.spd(X, shrink=0.1) if len(X) >= 20 else None


def smooth_ema(x: np.ndarray, s: float) -> np.ndarray:
    """Causal EMA on a 1 Hz grid with time constant s: undefined seconds stay undefined and hold the state, which
    restarts after more than RESET_S consecutive undefined seconds (identical to the toolkit's causal_smooth)."""
    x = np.asarray(x, float)
    if not s or s <= 0:
        return x.copy()
    a = 1.0 - np.exp(-1.0 / s)
    y = np.full(len(x), np.nan)
    st, gap = np.nan, 0
    for i in range(len(x)):
        if not np.isfinite(x[i]):
            gap += 1
            if gap > RESET_S:
                st = np.nan
            continue
        st = x[i] if not np.isfinite(st) else st + a * (x[i] - st)
        y[i] = st
        gap = 0
    return y


def coverage(grid: np.ndarray, t: np.ndarray, rr: np.ndarray, ok: np.ndarray, span: float) -> np.ndarray:
    """Share of [g - span, g] covered by valid intervals closed at or before g (intervals do not overlap)."""
    if not len(t):
        return np.zeros(len(grid))
    cs = np.r_[0.0, np.cumsum(np.where(ok, rr, 0.0))]
    last = np.searchsorted(t, grid, side="right") - 1
    left = np.searchsorted(t, grid - span, side="right")             # first interval closing after g - span
    c = cs[np.maximum(last, -1) + 1] - cs[left]
    cross = np.minimum(left, len(t) - 1)
    excess = np.maximum(grid - span - (t[cross] - rr[cross]), 0.0)   # part of that interval before g - span
    c = c - np.where((left <= last) & ok[cross], np.minimum(excess, rr[cross]), 0.0)
    return np.where(last >= 0, np.maximum(c, 0.0) / span, 0.0)


def online_rec(b: pd.DataFrame, bounds: tuple[float, float], center: float, scale: float, Pref, tau: float,
               smooth: float = 0.0) -> dict:
    """Per-second grid of one recording (beats sorted by time; bounds = recording start and end)."""
    grid = np.arange(np.ceil(bounds[0]), np.floor(bounds[1]) + 1.0)
    ng = len(grid)
    g = {"sec": grid.astype(int), "t": grid, "run": np.full(ng, -1), "valid": np.zeros(ng, bool),
         "coverage": np.zeros(ng), "neff": np.full(ng, np.nan)}
    for q in QUANT:
        g[q] = np.full(ng, np.nan)
    t, rr = b.t.to_numpy(float), b.rr.to_numpy(float)
    if len(t):
        cv, stretch = causal_valid(t, rr)
        brk = np.r_[True, (t[1:] - rr[1:]) - t[:-1] > GAP_S] | (rr > GAP_S)
        run = np.cumsum(brk) - 1
        first = np.flatnonzero(brk)
        start = np.where(rr[first] > GAP_S, t[first], t[first] - rr[first])
        comp = {q: np.full(len(t), np.nan) for q in QUANT + ["neff"]}
        u0, u8 = b.u0.to_numpy(float), b.u8.to_numpy(float)
        for ri, a in enumerate(first):
            e = first[ri + 1] if ri + 1 < len(first) else len(t)
            o = online_run(t[a:e], rr[a:e], cv[a:e], stretch[a:e], u0[a:e], u8[a:e], center, scale, Pref, tau)
            for q in comp:
                comp[q][a:e] = o[q]
        k = np.searchsorted(t, grid, side="right") - 1                  # last beat closing at or before t
        has = k >= 0
        kk = np.maximum(k, 0)
        cov = coverage(grid, t, rr, cv, min(tau, 30.0))
        good = has & (grid - t[kk] <= STALE_S) & (grid - start[run[kk]] >= tau) & (cov >= MIN_COVER)
        g["run"] = np.where(has, run[kk], -1)
        g["valid"] = good
        g["coverage"] = cov
        g["neff"] = np.where(good, comp["neff"][kk], np.nan)
        for q in QUANT:
            g[q] = np.where(good, comp[q][kk], np.nan)
    if smooth and smooth > 0:
        for q in QUANT:
            g[q] = smooth_ema(g[q], smooth)
    return g


def online_unit(beats: pd.DataFrame, spans: pd.DataFrame, tau: float, smooth: float = 0.0) -> pd.DataFrame:
    """Per-second components (true 1 Hz grid over every recording, see the module docstring) for one
    (unit, channel, fold) beat table, with span labels. Recordings with labelled spans but no beats give
    undefined rows."""
    center, scale = float(beats.center.iloc[0]), float(beats.scale.iloc[0])
    Pref = calib_pref(beats, spans, center, scale)
    outs = []
    for rec in sorted(set(beats.rec.unique()) | set(spans.rec.unique()), key=str):
        b = beats[beats.rec == rec].sort_values("t")
        sp = spans[spans.rec == rec]
        lo = list(sp.t0) + ([float(b.t.iloc[0] - b.rr.iloc[0])] if len(b) else [])
        hi = list(sp.t1) + ([float(b.t.iloc[-1])] if len(b) else [])
        if not lo:
            continue
        g = online_rec(b, (min(lo), max(hi)), center, scale, Pref, tau, smooth)
        outs.append(pd.DataFrame({"rec": rec, **g}))
    if not outs:
        return pd.DataFrame()
    df = pd.concat(outs, ignore_index=True)
    df["role"], df["construct"], df["level"], df["name"], df["span_t0"], df["span_t1"] = None, None, np.nan, None, np.nan, np.nan
    for r in spans.itertuples():
        m = (df.rec == r.rec) & (df.t >= r.t0) & (df.t < r.t1)
        if r.role == "calib_fit":
            m &= df.role.isna() | (df.role != "calib_fit")
        df.loc[m, ["role", "construct", "level", "name", "span_t0", "span_t1"]] = \
            [r.role, r.construct, r.level, r.name, r.t0, r.t1]
    return df
