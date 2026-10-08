"""History-dependent inverse-Gaussian point process of heartbeats (Barbieri et al. 2005) and time-rescaling
misfit statistics used as a state index.

Model: RR_k | H_k ~ IG(mu_k, lam), mu_k = theta_0 + sum_{j=1..p} theta_j * RR_{k-j}.
It is fitted once, by maximum likelihood, on the person's resting baseline. On a new window the probability
integral transform u_k = F_IG(RR_k; mu_k, lam) (equivalently the time-rescaling theorem, tau_k = -log(1 - u_k)
~ Exp(1)) is Uniform(0,1) if the baseline model still describes the heart; departures are the index:

- ks:        Kolmogorov statistic sqrt(n) * sup|ECDF(u) - u|   (the proposal's unsigned misfit)
- ks_signed: sqrt(n) * (D+ - D-): > 0 when beats arrive earlier than the baseline model predicts
- ad, cvm:   Anderson-Darling A^2 and Cramer-von Mises W^2 of u against Uniform(0,1) (whole-distribution misfit)
- z_loc:     -sqrt(n) * mean(Phi^-1(u))          beats earlier than predicted  -> positive
- z_med:     robust (median) version of z_loc
- z_disp:    -sqrt(n/2) * log(var(Phi^-1(u)))    beats more regular than predicted -> positive
- nll:       mean negative log-likelihood under the baseline model (surprise, nats/beat)

p = 0 gives the renewal inverse-Gaussian model (level + dispersion only). Everything per beat is O(p): the
index updates beat by beat in real time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats
from scipy.special import ndtri

from .intervals import Intervals, valid_segments


@dataclass
class IGModel:
    theta: np.ndarray   # [theta_0, theta_1..theta_p]
    lam: float
    p: int
    n_fit: int


def _design(iv: Intervals, p: int, with_seg: bool = False):
    """Rows (1, RR_{k-1}..RR_{k-p}) and targets RR_k over valid stretches with full valid history."""
    X, y, sid = [], [], []
    for si, seg in enumerate(valid_segments(iv)):
        r = iv.rr[seg]
        if len(r) <= p:
            continue
        for k in range(p, len(r)):
            X.append(np.concatenate([[1.0], r[k - p:k][::-1]]) if p else [1.0])
            y.append(r[k])
            sid.append(si)
    if not y:
        out = np.empty((0, p + 1)), np.empty(0)
        return out + (np.empty(0, int),) if with_seg else out
    out = np.asarray(X, float), np.asarray(y, float)
    return out + (np.asarray(sid),) if with_seg else out


def _ig_nll(w: np.ndarray, mu: np.ndarray, lam: float) -> np.ndarray:
    return -(0.5 * np.log(lam / (2 * np.pi * w ** 3)) - lam * (w - mu) ** 2 / (2 * mu ** 2 * w))


def fit(iv: Intervals, p: int = 8) -> IGModel | None:
    X, y = _design(iv, p)
    if len(y) < max(30, 4 * (p + 1)):
        return None
    theta = np.linalg.lstsq(X, y, rcond=None)[0]

    def lam_of(th):
        mu = np.clip(X @ th, 0.05, None)
        return 1.0 / np.mean((y - mu) ** 2 / (mu ** 2 * y))

    def obj(th):
        mu = X @ th
        if np.any(mu <= 0.05):
            return 1e9
        return float(np.sum(_ig_nll(y, mu, lam_of(th))))

    res = optimize.minimize(obj, theta, method="L-BFGS-B")
    th = res.x if res.success or res.fun < obj(theta) else theta
    return IGModel(th, float(lam_of(th)), p, len(y))


def rescale(model: IGModel, iv: Intervals, with_seg: bool = False):
    """u_k and per-beat NLL for every interval of `iv` with a full valid history (+ stretch id if asked)."""
    X, y, sid = _design(iv, model.p, with_seg=True)
    if not len(y):
        return (np.empty(0), np.empty(0)) + ((np.empty(0, int),) if with_seg else ())
    mu = np.clip(X @ model.theta, 0.05, None)
    u = stats.invgauss.cdf(y, mu / model.lam, scale=model.lam)   # scipy: IG(mean=mu) = invgauss(mu/lam, scale=lam)
    out = np.clip(u, 1e-9, 1 - 1e-9), _ig_nll(y, mu, model.lam)
    return out + (sid,) if with_seg else out


def residual_geometry(u: np.ndarray, sid: np.ndarray, m: int = 4, clip: float = 3.0) -> dict:
    """Riemannian misfit of the time-rescaled residuals z = Phi^-1(u) (winsorised at +-clip).

    Under the baseline model z is iid N(0,1), so the Gaussian embedding of its m-dim delay vectors has the
    IDENTITY as reference: no reference estimation, and one closed-form statistic
        D = sqrt(sum_i log^2 l_i),  l_i = eigenvalues of P = [[S + mu mu^T, mu], [mu^T, 1]]
    captures level (mu), dispersion (trace/logdet of S) and serial dependence (off-diagonal S) together.
    Signed parts: logdet = sum log l_i (< 0: more regular), level = -sqrt(n_vec) * mean(mu) (> 0: faster).
    """
    from .riemann import spd
    z = np.clip(ndtri(u), -clip, clip)
    rows = [np.lib.stride_tricks.sliding_window_view(z[sid == s], m) for s in np.unique(sid) if (sid == s).sum() >= m]
    X = np.concatenate(rows) if rows else np.empty((0, m))
    P = spd(X, shrink=0.1) if len(X) else None
    if P is None:
        return {"rdist": np.nan, "rlogdet": np.nan, "rlevel": np.nan}
    w = np.linalg.eigvalsh(P)
    lw = np.log(np.maximum(w, 1e-15))
    return {"rdist": float(np.sqrt(np.sum(lw ** 2))), "rlogdet": float(np.sum(lw)),
            "rlevel": float(-np.sqrt(len(X)) * np.mean(P[:m, m]))}


def misfit(u: np.ndarray, nll: np.ndarray) -> dict:
    n = len(u)
    if n < 8:
        return {k: np.nan for k in ("ks", "ks_signed", "ad", "cvm", "z_loc", "z_med", "z_disp", "nll")} | {"n_pp": n}
    us = np.sort(u)
    ecdf_hi = np.arange(1, n + 1) / n
    ecdf_lo = np.arange(0, n) / n
    d_plus = float(np.max(ecdf_hi - us))     # ECDF above the diagonal: many small u (early beats)
    d_minus = float(np.max(us - ecdf_lo))
    z = ndtri(u)
    i = np.arange(1, n + 1)
    ad = -n - np.mean((2 * i - 1) * (np.log(us) + np.log1p(-us[::-1])))          # Anderson-Darling A^2
    cvm = 1.0 / (12 * n) + np.sum((us - (2 * i - 1) / (2 * n)) ** 2)            # Cramer-von Mises W^2
    return {
        "ks": np.sqrt(n) * max(d_plus, d_minus),
        "ad": float(ad),
        "cvm": float(cvm),
        "ks_signed": np.sqrt(n) * (d_plus - d_minus),
        "z_loc": -np.sqrt(n) * float(np.mean(z)),
        "z_med": -np.sqrt(2 * n / np.pi) * float(np.median(z)),   # robust location (asymptotic N(0,1) null)
        "z_disp": -np.sqrt(n / 2.0) * float(np.log(np.var(z) + 1e-12)),
        "nll": float(np.mean(nll)),
        "n_pp": n,
    }
