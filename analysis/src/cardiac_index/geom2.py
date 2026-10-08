"""Second-generation geometry of the beat series (iteration 4, 2026-09-26).

Two ideas beyond the m = 4 AIRM distance of the Gaussian delay embedding:

1. Longer memory.
   tk   Toeplitz / Kahler geometry of the window's autoregressive process (Barbaresco 2008-2013; Jeuris & Vandebril
        2016). Burg's method (multi-segment, gaps respected) gives the power P0 and reflection coefficients
        mu_1..mu_p of the window's mean-removed standardised intervals. The Kahler metric on Toeplitz HPD(n = p+1),
            ds^2 = n (dP0/P0)^2 + sum_k (n - k) |dmu_k|^2 / (1 - |mu_k|^2)^2,
        is, for real mu in (-1, 1), flat in the coordinates c = (sqrt(n) log P0, sqrt(n - k) atanh mu_k): the
        geodesic distance is Euclidean in c and the Frechet mean is the coordinate mean. p lags reach 8 beats with
        p + 1 parameters instead of the (p+1)(p+2)/2 of a full covariance, so short windows stay stable.
   rgm  AIRM Gaussian embedding of spaced lags (0, 1, 2, 4, 8): a 5-dim embedding reaching 8 beats back.

2. Rest-weighted distance (tangent-space Mahalanobis). The AIRM distance is the Euclidean norm of the tangent vector
   T = vec(log(R^-1/2 P R^-1/2)) at the reference R; every direction counts equally. The person's rest windows show
   which directions fluctuate anyway; weighting by the inverse of their second moment (shrunk toward a population
   target, see scripts/geom2_finalize.py) asks "how unusual for this person at rest". Same for tk coordinates.

This module only produces coordinates (tangent vectors, tk coordinates); distances and Mahalanobis statistics are
formed in scripts/geom2_finalize.py so population targets can be computed leave-one-dataset-out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import riemann as R
from . import stream as S

LAGS_M = (8, 4, 2, 1, 0)                  # spaced-lag embedding (column order oldest -> newest)
P_TK = {5: 2, 10: 3, 15: 4, 30: 8, 60: 8, 90: 8, 120: 8}


def burg(segs: list[np.ndarray], p: int) -> tuple[float, np.ndarray]:
    """Multi-segment Burg: pooled forward/backward prediction errors across contiguous segments.
    Returns (P0, reflection coefficients k_1..k_p); orders with no data get k = 0 (white)."""
    segs = [s - 0.0 for s in segs if len(s) >= 1]
    N = sum(len(s) for s in segs)
    if N < 2:
        return np.nan, np.full(p, np.nan)
    P0 = float(sum(np.sum(s ** 2) for s in segs) / N)
    f = [s.copy() for s in segs]
    b = [s.copy() for s in segs]
    ks = np.zeros(p)
    for m in range(p):
        num = den = 0.0
        pairs = []
        for fi, bi in zip(f, b):
            if len(fi) < 2:
                continue
            ff, bb = fi[1:], bi[:-1]
            num += -2.0 * float(ff @ bb)
            den += float(ff @ ff + bb @ bb)
            pairs.append((ff, bb))
        if den <= 0 or not pairs:
            break
        k = float(np.clip(num / den, -0.98, 0.98))
        ks[m] = k
        f = [ff + k * bb for ff, bb in pairs]
        b = [bb + k * ff for ff, bb in pairs]
    return P0, ks


def tk_coords(P0: float, ks: np.ndarray) -> np.ndarray:
    n = len(ks) + 1
    w = np.sqrt(n - np.arange(1, n))
    return np.concatenate([[np.sqrt(n) * np.log(max(P0, 1e-8))], w * np.arctanh(ks)])


def _runs(x: np.ndarray, seg: np.ndarray) -> list[np.ndarray]:
    """Contiguous finite stretches of x within one segment id."""
    ok = np.isfinite(x) & (seg >= 0)
    if not ok.any():
        return []
    brk = np.flatnonzero(~ok[:-1] | ~ok[1:] | (seg[1:] != seg[:-1])) + 1
    return [p[np.isfinite(p)] for p in np.split(np.where(ok, x, np.nan), brk) if np.isfinite(p).sum() >= 1]


def tvec(P: np.ndarray, Rih: np.ndarray) -> np.ndarray:
    """Tangent vector at the reference (upper triangle, off-diagonals x sqrt 2): ||tvec|| = AIRM distance."""
    L = R.logm(Rih @ P @ Rih)
    iu = np.triu_indices(L.shape[0])
    return L[iu] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))


class GeomRec:
    def __init__(self, b: pd.DataFrame, center: float, scale: float):
        b = b.sort_values("t")
        self.t = b.t.to_numpy()
        self.rr = b.rr.to_numpy()
        self.valid = b.valid.to_numpy(bool)
        self.seg = b.seg.to_numpy()
        self.start = self.t - self.rr
        self.x = np.where(self.valid, (self.rr - center) / scale, np.nan)
        V = S._vectors(self.x, self.seg, max(LAGS_M) + 1)
        self.XM = V[:, [max(LAGS_M) - l for l in LAGS_M]]
        self.X4 = S._vectors(self.x, self.seg, 4)

    def sel(self, t0, t1):
        a, b = np.searchsorted(self.t, [t0, t1])
        keep = self.start[a:b] >= t0
        return np.arange(a, b)[keep]

    def tk(self, idx: np.ndarray, p: int, min_n: int) -> np.ndarray | None:
        x = self.x[idx]
        if np.isfinite(x).sum() < max(min_n, p + 2):
            return None
        x = x - np.nanmean(x)
        P0, ks = burg(_runs(x, self.seg[idx]), p)
        return None if not np.isfinite(P0) else tk_coords(P0, ks)


def geom_rows(beats: pd.DataFrame, spans: pd.DataFrame, W: float, step_frac: float = 0.5,
              min_n: int | None = None) -> list[dict]:
    """Coordinates for the same windows as stream.window_rows (same t0 grid); keys rec, t0, role, name."""
    min_n = min_n or (4 if W < 20 else 8)
    p = P_TK[int(W)]
    center, scale = float(beats.center.iloc[0]), float(beats.scale.iloc[0])
    grs = {rec: GeomRec(g, center, scale) for rec, g in beats.groupby("rec")}
    cal = spans[spans.role == "calib_fit"]
    P4s, PMs, TKs = [], [], []
    for r in cal.itertuples():
        g = grs.get(r.rec)
        if g is None:
            continue
        for s in np.arange(r.t0, r.t1 - W + 1e-9, W / 4):
            idx = g.sel(s, s + W)
            P = S._spd(g.X4[idx], min_n)
            if P is not None:
                P4s.append(P)
            P = S._spd(g.XM[idx], min_n)
            if P is not None:
                PMs.append(P)
            c = g.tk(idx, p, min_n)
            if c is not None:
                TKs.append(c)
    Rih4 = R.sqrtm_inv(R.karcher_mean(P4s)) if len(P4s) >= 2 else None
    RihM = R.sqrtm_inv(R.karcher_mean(PMs)) if len(PMs) >= 2 else None
    tk_ref = np.mean(TKs, axis=0) if len(TKs) >= 2 else None
    rows = []
    for r in spans.itertuples():
        g = grs.get(r.rec)
        if g is None:
            continue
        step = W / 4 if r.role == "calib_fit" else W * step_frac
        for s in np.arange(r.t0, r.t1 - W + 1e-9, step):
            idx = g.sel(s, s + W)
            row = {"rec": r.rec, "t0": s, "role": r.role, "name": r.name}
            if Rih4 is not None:
                P = S._spd(g.X4[idx], min_n)
                if P is not None:
                    row |= {f"t4_{i}": v for i, v in enumerate(tvec(P, Rih4))}
            if RihM is not None:
                P = S._spd(g.XM[idx], min_n)
                if P is not None:
                    row |= {f"tm_{i}": v for i, v in enumerate(tvec(P, RihM))}
            if tk_ref is not None:
                c = g.tk(idx, p, min_n)
                if c is not None:
                    row |= {f"tk_{i}": v for i, v in enumerate(c - tk_ref)}
            if len(row) > 4:
                rows.append(row)
    return rows
