"""Affine-invariant Riemannian geometry of delay-embedded beat-interval series.

A window of intervals, standardised by the person's baseline interval mean and SD (a canonical, dimensionless
frame in which the baseline sits at mean 0, covariance ~ correlation), is delay-embedded with dimension m (lag 1). Its sample mean mu and shrinkage covariance S are packed into the
Gaussian embedding P = [[S + mu mu^T, mu], [mu^T, 1]] in SPD(m+1) (Lovric, Min-Oo & Ruh 2000; Calvo & Oller
1990), so P carries level, dispersion and serial dependence at once. The reference is the Karcher (Frechet) mean
of the person's baseline-window matrices. With eigenvalues l_i of P_ref^{-1/2} P P_ref^{-1/2}:

- dist:      sqrt(sum log^2 l_i)               affine-invariant distance (the proposal's geometric misfit)
- logdet:    sum log l_i = log det S - log det S_ref   (generalised-variance change; < 0 = more regular)
- level:     Fisher-metric mean shift along the constant (level) direction of the embedding,
             1^T S_ref^-1 (mu_ref - mu) / sqrt(1^T S_ref^-1 1); > 0 = shorter intervals than the reference.
             (The geodesic distance is unsigned; `logdet` and `level` give it a direction.)

All operations are (m+1)x(m+1) eigen-decompositions: real-time on any device.
"""
from __future__ import annotations

import numpy as np

from .intervals import Intervals, valid_segments


def _eigfun(P: np.ndarray, f) -> np.ndarray:
    w, V = np.linalg.eigh(P)
    return (V * f(w)) @ V.T


def sqrtm_inv(P):
    return _eigfun(P, lambda w: 1.0 / np.sqrt(np.maximum(w, 1e-15)))


def sqrtm(P):
    return _eigfun(P, lambda w: np.sqrt(np.maximum(w, 1e-15)))


def logm(P):
    return _eigfun(P, lambda w: np.log(np.maximum(w, 1e-15)))


def expm_sym(S):
    return _eigfun(S, np.exp)


def embed(iv: Intervals, m: int, center: float, scale: float) -> np.ndarray:
    """Delay vectors (rows) from valid stretches only, in baseline-standardised units (RR - center) / scale."""
    rows = []
    for seg in valid_segments(iv):
        r = (iv.rr[seg] - center) / scale
        if len(r) < m:
            continue
        rows.append(np.lib.stride_tricks.sliding_window_view(r, m))
    return np.concatenate(rows) if rows else np.empty((0, m))


def spd(X: np.ndarray, shrink: float = 0.1) -> np.ndarray | None:
    """Gaussian embedding of delay vectors; covariance shrunk toward its mean-variance diagonal."""
    n, m = X.shape
    if n < m + 4:
        return None
    mu = X.mean(0)
    C = np.cov(X, rowvar=False, bias=False)
    C = (1 - shrink) * C + shrink * np.eye(m) * np.trace(C) / m + 1e-10 * np.eye(m)
    P = np.empty((m + 1, m + 1))
    P[:m, :m] = C + np.outer(mu, mu)
    P[:m, m] = P[m, :m] = mu
    P[m, m] = 1.0
    return P


def karcher_mean(Ps: list[np.ndarray], iters: int = 50, tol: float = 1e-9) -> np.ndarray:
    M = np.mean(Ps, axis=0)
    for _ in range(iters):
        Mh, Mih = sqrtm(M), sqrtm_inv(M)
        T = np.mean([logm(Mih @ P @ Mih) for P in Ps], axis=0)
        M = Mh @ expm_sym(T) @ Mh
        if np.linalg.norm(T) < tol:
            break
    return M


def compare(Pref: np.ndarray, P: np.ndarray) -> dict:
    Rih = sqrtm_inv(Pref)
    A = Rih @ P @ Rih
    w = np.linalg.eigvalsh((A + A.T) / 2)
    lw = np.log(np.maximum(w, 1e-15))
    m = P.shape[0] - 1
    mu_r, mu = Pref[:m, m], P[:m, m]
    S_r = Pref[:m, :m] - np.outer(mu_r, mu_r)
    a = np.linalg.solve(S_r, np.ones(m))
    level = float(a @ (mu_r - mu) / np.sqrt(a.sum()))   # Fisher-metric mean shift along the level direction
    return {"dist": float(np.sqrt(np.sum(lw ** 2))), "logdet": float(np.sum(lw)), "level": level}
