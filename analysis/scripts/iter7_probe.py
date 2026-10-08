"""Iteration 7 (corrected after review): personalisation with one short probe (a supervised extension, outside the
training-free index).

Within each unit and cross-fitting fold: the probe is the first 60 s of the person's first primary task block
(windows that end within 60 s of its onset); the test set is every LATER block of the primary construct (onset after
the probe block ends) against the fold's held-out resting windows. The personal direction uses the fold's
calibration windows only (never the held-out rest): w = (Σ_cal + λI)^-1 (μ_probe - μ_cal), λ = trace(Σ_cal)/dim;
score = x·w. All methods are evaluated on one joint window mask per unit-fold.

Methods: fixed index I, fixed ΔHR, fixed ‖ΔHRV‖₄; probe sign only: sign(mean probe ΔHR)·ΔHR and sign(mean probe S)·S;
nearest-centroid projection (no whitening) and whitened projection in the index components (K, D, S), in HRV
(ΔHR, ΔRMSSD, ΔSDNN) and in both.

    python scripts/iter7_probe.py --window 30
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

SPACES = {"P_index": ["K", "D", "S"], "P_hrv": ["H_HR", "H_RMSSD", "H_SDNN"],
          "P_both": ["K", "D", "S", "H_HR", "H_RMSSD", "H_SDNN"]}
FIXED = ["I", "H_HR", "H_dep4"]
ALL = sorted(set(FIXED + [f for v in SPACES.values() for f in v]))


def direction(cal: np.ndarray, probe: np.ndarray, whiten: bool) -> np.ndarray:
    mu = probe.mean(0) - cal.mean(0)
    if not whiten or len(cal) < 5:
        return mu / (np.linalg.norm(mu) + 1e-12)
    Cm = np.atleast_2d(np.cov(cal, rowvar=False))
    wv = np.linalg.solve(Cm + np.trace(Cm) / len(Cm) * np.eye(len(Cm)), mu)
    return wv / (np.linalg.norm(wv) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--probe-s", type=float, default=60.0)
    a = ap.parse_args()
    W, P = a.window, a.probe_s
    w = C.windows(W)
    t = C.attach(C.primary(w), C.spans(), W)
    rows = []
    for (c, u, f), tu in t.groupby(["corpus", "unit", "fold"]):
        blocks = tu.groupby("span_id").agg(rec=("rec", "first"), t0=("span_t0", "first"), t1=("span_t1", "first"))
        blocks = blocks.sort_values(["rec", "t0"])
        if len(blocks) < 2:
            continue
        b0 = blocks.iloc[0]
        probe = tu[(tu.span_id == blocks.index[0]) & (tu.t_on + W <= P + 1e-6)]
        later = blocks[(blocks.rec != b0.rec) | (blocks.t0 >= b0.t1)]
        test = tu[tu.span_id.isin(later.index)]
        gu = w[(w.corpus == c) & (w.unit == u) & (w.fold == f)]
        cal = gu[gu.role == "calib_fit"]
        rest = gu[(gu.role == "rest")]
        d = pd.concat([rest.assign(y=0), test.assign(y=1)])
        d = d[np.isfinite(d[ALL].to_numpy(float)).all(1)]                         # joint window mask
        probe = probe[np.isfinite(probe[ALL].to_numpy(float)).all(1)]
        cal = cal[np.isfinite(cal[ALL].to_numpy(float)).all(1)]
        if len(probe) < 2 or len(cal) < 3 or d.y.nunique() < 2 or (d.y == 0).sum() < 2:
            continue
        y = d.y.to_numpy()
        r = {"corpus": c, "construct": tu.construct.iloc[0], "unit": u, "participant": str(tu.participant.iloc[0]),
             "fold": f, "n_test": int((y == 1).sum()), "n_rest": int((y == 0).sum()), "n_probe": len(probe)}
        for s in FIXED:
            r[s] = M._auc(y, d[s].to_numpy(float))
        r["sign_HR"] = M._auc(y, np.sign(probe.H_HR.mean()) * d.H_HR.to_numpy(float))
        r["sign_S"] = M._auc(y, np.sign(probe.S.mean()) * d.S.to_numpy(float))
        for name, feats in SPACES.items():
            for wh in (False, True):
                v = direction(cal[feats].to_numpy(float), probe[feats].to_numpy(float), wh)
                r[f"{name}{'_w' if wh else ''}"] = M._auc(y, d[feats].to_numpy(float) @ v)
        rows.append(r)
    t = pd.DataFrame(rows)
    cols = FIXED + ["sign_HR", "sign_S"] + [f"{k}{s}" for k in SPACES for s in ("", "_w")]
    pu = t.groupby(["construct", "corpus", "participant", "unit"])[cols].mean().reset_index()
    out = {}
    for con, g in pu.groupby("construct"):
        n = g.groupby("corpus").size()
        g = g[g.corpus.isin(n[n >= 5].index)]
        cb = C.corpus_boot(g, cols, B=1000)
        _, pt, dr = C.corpus_boot(g, cols, B=1000, draws=True)
        diff = {k: {"diff": float(pt[cols.index(k)] - pt[0]),
                    "lo": float(np.nanquantile(dr[:, cols.index(k)] - dr[:, 0], 0.025)),
                    "hi": float(np.nanquantile(dr[:, cols.index(k)] - dr[:, 0], 0.975))} for k in cols[1:]}
        out[con] = {"datasets": int(g.corpus.nunique()), "persons": int(g.participant.nunique()),
                    "auc": cb.to_dict("index"), "minus_I": diff,
                    "per_corpus": g.groupby("corpus")[cols].mean().round(3).reset_index().to_dict("records")}
        print(f"\n== probe ({P:.0f} s of the first block) -> later blocks, {con}: {out[con]['datasets']} datasets, "
              f"{out[con]['persons']} persons; per-unit AUROC vs held-out rest, joint windows")
        print(pd.concat([cb, pd.DataFrame(diff).T.add_prefix("vs_I_")], axis=1).round(3).to_string())
        print(g.groupby("corpus")[cols].mean().round(3).to_string())
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"probe_W{W}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
