"""Small symmetric matrix operations for the Gaussian embedding."""
from __future__ import annotations

from typing import Callable
import numpy as np


def eigfun(p: np.ndarray, f: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply a scalar function to symmetric eigenvalues."""
    w, v = np.linalg.eigh((p + p.T) / 2)
    return (v * f(w)) @ v.T


def invsqrt(p: np.ndarray) -> np.ndarray:
    """Inverse square root of an SPD matrix."""
    return eigfun(p, lambda w: 1 / np.sqrt(np.maximum(w, 1e-15)))


def embedding(x: np.ndarray, min_rows: int = 8, shrink: float | None = None) -> np.ndarray | None:
    """Mean and unbiased shrinkage covariance embedded in SPD(m+1)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x).all(1)]
    n, m = x.shape
    if n < min_rows:
        return None
    alpha = min(1.0, max(0.1, m / n)) if shrink is None else shrink
    mu = x.mean(0)
    c = np.atleast_2d(np.cov(x, rowvar=False, ddof=1)) if n > 1 else np.zeros((m, m))
    tr = np.trace(c) / m if np.trace(c) > 0 else 1.0
    c = (1 - alpha) * c + alpha * np.eye(m) * tr + 1e-10 * np.eye(m)
    return gaussian_matrix(mu, c)


def gaussian_matrix(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Pack a Gaussian mean and SPD covariance into one SPD matrix."""
    m = len(mu)
    p = np.empty((m + 1, m + 1))
    p[:m, :m] = cov + np.outer(mu, mu)
    p[:m, m] = p[m, :m] = mu
    p[m, m] = 1.0
    return p


def distance(reference: np.ndarray, p: np.ndarray) -> float:
    """Affine-invariant Riemannian distance between two SPD matrices."""
    h = invsqrt(reference)
    a = h @ p @ h
    lw = np.log(np.maximum(np.linalg.eigvalsh((a + a.T) / 2), 1e-15))
    return float(np.linalg.norm(lw))


def karcher_mean(matrices: list[np.ndarray], iters: int = 50, tol: float = 1e-9) -> np.ndarray:
    """Karcher mean, with the reference's 50-step fixed-point iteration."""
    if not matrices:
        raise ValueError("At least one SPD matrix is required")
    mean = np.mean(matrices, axis=0)
    for _ in range(iters):
        h = eigfun(mean, lambda w: np.sqrt(np.maximum(w, 1e-15)))
        ih = invsqrt(mean)
        tangent = np.mean([eigfun(ih @ p @ ih, lambda w: np.log(np.maximum(w, 1e-15)))
                           for p in matrices], axis=0)
        mean = h @ eigfun(tangent, np.exp) @ h
        if np.linalg.norm(tangent) < tol:
            break
    return mean
