"""Sequential (beat-by-beat) change detection on time-rescaled residuals.

Under the person's resting model the history-model residuals z_k = -Phi^-1(u_k) are iid N(0, 1) (time-rescaling
theorem + probability integral transform), so likelihood-ratio e-values against simple alternatives are valid
per beat and their CUSUM has the classical guarantee: with threshold h the average run length to a false alarm
is >= exp(h) beats for each alternative (Lorden 1971); a max over A alternatives is guarded by h + log A.
Alternatives (e-detector mixture, Shin, Ramdas & Rinaldo 2024):
    level  delta in {+0.5, +1, -0.5, -1}:   log e = delta z - delta^2 / 2        (faster / slower beats)
    spread sigma in {0.5, 2}:               log e = -log sigma - z^2 (1/sigma^2 - 1) / 2   (more regular / erratic)
C_a,k = max(0, C_a,k-1 + log e_a,k); S_k = max_a C_a,k; alarm when S_k >= h (then restart).
The same detector applied to the raw standardised intervals x_k = -(RR_k - mean_rest) / sd_rest is the naive
comparator: serially correlated, so its nominal guarantee does not hold.
"""
from __future__ import annotations

import numpy as np

ALTS = [("up", 0.5), ("up", 1.0), ("down", 0.5), ("down", 1.0), ("reg", 0.5), ("err", 2.0)]


def log_evalues(z: np.ndarray) -> np.ndarray:
    """(n, A) per-beat log e-values; NaN z (invalid beats) -> 0 (no update)."""
    z = np.clip(z, -6, 6)
    cols = []
    for kind, p in ALTS:
        if kind == "up":
            cols.append(p * z - p * p / 2)
        elif kind == "down":
            cols.append(-p * z - p * p / 2)
        else:
            cols.append(-np.log(p) - z * z * (1 / p ** 2 - 1) / 2)
    L = np.stack(cols, 1)
    return np.where(np.isfinite(L), L, 0.0)


def cusum_alarms(L: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Run the max-CUSUM with restart after each alarm. Returns (alarm beat indices, alternative index)."""
    n, A = L.shape
    C = np.zeros(A)
    alarms, which = [], []
    for k in range(n):
        C = np.maximum(0.0, C + L[k])
        if C.max() >= h:
            alarms.append(k)
            which.append(int(np.argmax(C)))
            C[:] = 0.0
    return np.asarray(alarms, int), np.asarray(which, int)


def first_alarm(L: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """For a grid of thresholds, the beat index of the first alarm (or -1) starting from C = 0."""
    n, A = L.shape
    C = np.zeros(A)
    out = np.full(len(hs), -1)
    for k in range(n):
        C = np.maximum(0.0, C + L[k])
        m = C.max()
        hit = (out < 0) & (m >= hs)
        out[hit] = k
        if (out >= 0).all():
            break
    return out


def alarm_counts(L: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """Number of alarms (with restart) for each threshold in `hs` (all thresholds in one pass)."""
    C = np.zeros((len(hs), L.shape[1]))
    cnt = np.zeros(len(hs), int)
    for k in range(len(L)):
        C = np.maximum(0.0, C + L[k])
        hit = C.max(1) >= hs
        if hit.any():
            cnt[hit] += 1
            C[hit] = 0.0
    return cnt
