"""Exploratory candidate family v3 (iteration 2026-09-26). Chosen only through leave-one-dataset-out.

Called on the FULL standardised frame (calibration rows included) so label-free fusion weights can be estimated
from calibration windows only:
    I_NLL      pp8_nll                                   mean per-beat surprise under the resting model
    I_KSAN     (K + D + L + NLL)/2
    I_KSAw{w}  (K + D)/sqrt(2) + w * L, w in {0.5, 1.5, 2}  (level weight family; w = sqrt(2)/sqrt(3)... ~ I_KSA)
    I_MAX      max(K, D, L)                              union-intersection fusion
    I_GLS      1' S^-1 z / sqrt(1' S^-1 1), S = corpus-pooled correlation of (K, D, L) on calibration windows
               (generalised-least-squares estimate of a common departure; label-free)
    I_KDZ      (K + D + z_loc8)/sqrt(3)                  plain per-beat level instead of residual-vector level
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMP = ["pp0_ks", "rg4_dist", "pp8_rlevel"]


def _g(z, c):
    return z[c].to_numpy(dtype=float) if c in z else np.full(len(z), np.nan)


def candidates_v3(z: pd.DataFrame) -> dict[str, np.ndarray]:
    K, D, L = (_g(z, c) for c in COMP)
    out = {
        "I_NLL": _g(z, "pp8_nll"),
        "I_KSAN": (K + D + L + _g(z, "pp8_nll")) / 2,
        "I_MAX": np.fmax(np.fmax(K, D), L),
        "I_KDZ": (K + D + _g(z, "pp8_z_loc")) / np.sqrt(3),
    }
    OP, DP = _g(z, "op3_g"), _g(z, "rgp4_dist")
    out["I_OP"] = OP
    out["I_KSAO"] = (K + D + L + OP) / 2
    out["I_KSpA"] = (K + DP + L) / np.sqrt(3)
    out["I_KSpAO"] = (K + DP + L + OP) / 2
    for w in (0.5, 1.5, 2.0):
        out[f"I_KSAw{w}"] = (K + D) / np.sqrt(2) + w * L
    # iteration 4: D replaced by longer-memory / rest-weighted geometry (geom2), and 4-term additions
    for d in ("tm_dist", "tk_dist", "tk_rdist", "t4_mah", "t4_mahP", "t4_mahD", "tm_mah", "tk_mah", "tk_mahP"):
        if d in z:
            out[f"I_KSA[{d}]"] = (K + _g(z, d) + L) / np.sqrt(3)
            out[f"D[{d}]"] = _g(z, d)
    if "tk_rdist" in z:
        out["I_KSA+tkr"] = (K + D + L + _g(z, "tk_rdist")) / 2
        out["I_KSA+tkm"] = (K + D + L + _g(z, "tk_mah")) / 2
        out["I_KSA+t4m"] = (K + D + L + _g(z, "t4_mah")) / 2
        for v in ("t4_vel", "tk_vel"):
            if v in z:
                out[f"V[{v}]"] = _g(z, v)
                out[f"I_KSA+{v}"] = (K + D + L + _g(z, v)) / 2
        for v in ("tk_r2", "tk_r14"):
            if v in z:
                out[f"I_KSA+{v}"] = (K + D + L + _g(z, v)) / 2
        # quality gate: the long-lag term only when the window is clean (no artefacts, full coverage)
        if "art_frac" in z and "coverage" in z:
            for thr in (0.0, 0.05):
                clean = (z.art_frac.to_numpy(float) <= thr) & (z.coverage.to_numpy(float) >= 0.9)
                q = np.where(clean, (K + D + L + _g(z, "tk_rdist")) / 2, (K + D + L) / np.sqrt(3))
                out[f"I_KSA+tkr|q{thr}"] = q
    if "role" in z and all(c in z for c in COMP):
        cal = z[z.role == "calib_fit"][COMP].dropna()
        if len(cal) > 10:
            S = np.corrcoef(np.clip(cal.to_numpy(), -10, 10), rowvar=False)
            a = np.linalg.solve(S + 1e-3 * np.eye(3), np.ones(3))
            a = a / np.sqrt(a.sum())
            out["I_GLS"] = np.stack([K, D, L], 1) @ a
    return out
