"""Two-timescale adaptive reference for beat-by-beat detection (iteration 5, 2026-09-26).

Why the frozen e-detector failed (ITERATION2 §sequential): under the resting model the history-model residuals
z_k = -Phi^-1(u8_k) should be iid N(0, 1), but on held-out rest they carry a slowly wandering level (|mean| 0.13-0.36)
and spread (variance ratio 0.7-1.3): the long-range (1/f-like) low-frequency power of heart rhythm that an AR(8)
fitted on 3 min cannot represent. The fix is to put the drift INTO the null model:

    z_k = mu_k + s_k eps_k,  eps_k ~ N(0, 1),     mu_k = mu_{k-1} + w_k,  w_k ~ N(0, q dt_k)    (local level)

filtered by a Kalman filter (Barbieri & Brown 2006 adapt the point-process parameters the same way). q (per second)
and the initial offset variance p0 are empirical-Bayes estimates: pooled maximum likelihood on held-out rest of the
OTHER corpora (leave-one-dataset-out). s_k^2 is tracked with the steady-state Kalman gain as forgetting factor. The
standardised one-step innovations zeta_k = (z_k - mu_k|k-1) / sqrt(P_k|k-1 + s_k^2) are then iid N(0, 1) under
drifting rest, so the e-detector of `sequential.py` on zeta regains its meaning.

Slow reference, fast departure: while an internal (never-reset) max-CUSUM of the e-values exceeds log(BF_gate)
(Bayes factor 20 = "strong evidence", Kass & Raftery 1995), the reference is frozen, so a sustained response is not
absorbed; after T_max seconds of freezing the reference is released (a new steady state becomes the reference).
"""
from __future__ import annotations

import numpy as np

from . import sequential as SQ

# log e-value of every alternative in sequential.ALTS as a + b z + c z^2 (for a fast scalar loop)
_A = np.array([-(p * p) / 2 if k in ("up", "down") else -np.log(p) for k, p in SQ.ALTS])
_B = np.array([p if k == "up" else (-p if k == "down" else 0.0) for k, p in SQ.ALTS])
_C = np.array([0.0 if k in ("up", "down") else -(1 / p ** 2 - 1) / 2 for k, p in SQ.ALTS])


def filter_residuals(z: np.ndarray, t: np.ndarray, q: float, p0: float, gate: float | None = np.log(20.0),
                     t_max: float = 900.0, mu0: float = 0.0, s0: float = 1.0) -> np.ndarray:
    """Standardised innovations zeta (NaN where z is NaN). gate=None: plain adaptive (no freezing)."""
    n = len(z)
    out = np.full(n, np.nan)
    mu, P, s2 = mu0, p0, s0 * s0
    lam = float(np.clip(np.sqrt(q * 0.8), 1e-4, 0.2))        # steady-state gain per beat (dt ~ 0.8 s, r ~ 1)
    C = np.zeros(len(SQ.ALTS))
    frozen_since = None
    t_prev = t[0] if n else 0.0
    for k in range(n):
        dt = max(t[k] - t_prev, 0.0)
        t_prev = t[k]
        if not np.isfinite(z[k]):
            continue
        frozen = gate is not None and C.max() >= gate
        if frozen and frozen_since is None:
            frozen_since = t[k]
        if frozen and t[k] - frozen_since > t_max:
            frozen, frozen_since, C[:] = False, None, 0.0
        if not frozen:
            frozen_since = None
            P += q * dt
        S = P + s2
        e = z[k] - mu
        zeta = e / np.sqrt(S)
        out[k] = zeta
        if gate is not None:
            zc = min(max(zeta, -6.0), 6.0)
            C = np.maximum(0.0, C + _A + _B * zc + _C * zc * zc)
        if not frozen:
            K = P / S
            mu += K * e
            P *= (1 - K)
            s2 = (1 - lam) * s2 + lam * max(e * e - P, 0.05)
    return out


def loglik(z: np.ndarray, t: np.ndarray, q: float, p0: float) -> tuple[float, int]:
    """Gaussian log-likelihood of the local-level model (s fixed at 1) on one rest span: sum of log N(e; 0, S)."""
    mu, P = 0.0, p0
    ll, n = 0.0, 0
    t_prev = t[0]
    for k in range(len(z)):
        dt = max(t[k] - t_prev, 0.0)
        t_prev = t[k]
        if not np.isfinite(z[k]):
            continue
        P += q * dt
        S = P + 1.0
        e = z[k] - mu
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        n += 1
        K = P / S
        mu += K * e
        P *= (1 - K)
    return ll, n
