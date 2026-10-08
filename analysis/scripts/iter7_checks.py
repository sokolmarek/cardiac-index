"""Iteration 7 checks: (1) validity horizon of the resting reference, (2) beat-count amplification of K and S.

1. Rest windows by their distance in time from the calibration baseline (both halves): rest-centred level and the
   share of windows in the High / Medium+ bands (iter7_scoring.pct_scores), datasets and persons weighted equally.
2. K and S carry sqrt(n) and n (beats per window) rises with heart rate: K' = K sqrt(n_cal / n), S' likewise, with
   n_cal the median beat count of the unit-fold's calibration windows; per-unit AUROC of I vs I'.

    python scripts/iter7_checks.py
"""
from __future__ import annotations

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
import iter7_scoring as S  # noqa: E402
import xeval as X  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

SC = ["I", "H_HR", "H_absHR", "H_dep4", "S", "D", "K"]


def horizon(W: int) -> pd.DataFrame:
    w = C.windows(W)
    w = w[w.role.isin(["rest", "cond"]) & w.corpus.map(X.headline)].dropna(subset=SC).copy()
    ref = C.reference(W).dropna(subset=SC)                      # population references exist for headline datasets
    for s in SC:
        w[f"p_{s}"] = S.pct_scores(w, s, ref)
    w = C.rest_centre(w, SC)
    sp = C.spans()
    cal = sp[sp.role == "calib_fit"].groupby(["corpus", "unit", "rec"]).agg(c0=("span_t0", "min"), c1=("span_t1", "max"))
    oh = sp[(sp.role == "rest") & (sp.name == "calib_other_half")].groupby(["corpus", "unit", "rec"]) \
        .agg(o0=("span_t0", "min"), o1=("span_t1", "max"))
    base = cal.join(oh, how="outer")
    base["b0"], base["b1"] = base[["c0", "o0"]].min(axis=1), base[["c1", "o1"]].max(axis=1)
    r = w[w.role == "rest"].merge(base[["b0", "b1"]].reset_index(), on=["corpus", "unit", "rec"], how="left")
    mid = r.t0 + W / 2
    r["dist_min"] = np.where(mid < r.b0, (r.b0 - mid) / 60, np.where(mid > r.b1, (mid - r.b1) / 60, 0.0))
    r["bin"] = pd.cut(r.dist_min, [-0.01, 0.01, 10, 30, 60, 120, 600],
                      labels=["baseline", "0-10", "10-30", "30-60", "60-120", ">120"])
    rows = []
    for b, g in r[r.bin.notna()].groupby("bin"):
        if g.empty:
            continue
        row = {"bin": b, "datasets": g.corpus.nunique(), "persons": g.participant.nunique(),
               "which": ",".join(sorted(g.corpus.unique()))}
        per = g.groupby(["corpus", "participant"])
        for s in ["I", "H_HR", "H_dep4"]:
            row[f"e_{s}"] = per[f"e_{s}"].mean().groupby(level=0).mean().mean()
            row[f"high_{s}"] = per[f"p_{s}"].apply(lambda v: (v >= 99).mean()).groupby(level=0).mean().mean()
            row[f"med+_{s}"] = per[f"p_{s}"].apply(lambda v: (v >= 90).mean()).groupby(level=0).mean().mean()
        rows.append(row)
    return pd.DataFrame(rows)


def sqrt_n(W: int) -> pd.DataFrame:
    w = C.windows(W)
    ncal = w[w.role == "calib_fit"].groupby(["corpus", "unit", "fold"]).n_beats.median()
    f = np.sqrt(ncal.reindex(pd.MultiIndex.from_frame(w[["corpus", "unit", "fold"]])).to_numpy() / w.n_beats.to_numpy())
    w["Kn"], w["Sn"] = w.K * f, w.S * f
    w["In"] = (w.Kn + w.D + w.Sn) / np.sqrt(3)
    sc = ["I", "In", "K", "Kn", "S", "Sn", "H_HR"]
    rows = []
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        con = cfg["primary"][0]
        d = w[(w.corpus == c) & ((w.role == "rest") | ((w.role == "cond") & (w.construct == con)))].dropna(subset=sc)
        d = d.assign(y=(d.role == "cond").astype(int))
        for (u, fo), du in d.groupby(["unit", "fold"]):
            if du.y.nunique() == 2:
                rows.append({"construct": con, "corpus": c, "unit": u,
                             **{s: M._auc(du.y.to_numpy(), du[s].to_numpy(float)) for s in sc}})
    t = pd.DataFrame(rows).groupby(["construct", "corpus", "unit"]).mean().groupby(level=[0, 1]).mean()
    out = t.groupby(level=0).mean()
    out["median_sqrt_n_task_over_cal"] = float(np.nanmedian(1 / f[((w.role == "cond")).to_numpy()]))
    return out


def main():
    res = {}
    for W in (30, 60, 120):
        h = horizon(W)
        print(f"\n=== W{W}: rest windows by distance from the calibration baseline")
        print(h.drop(columns="which").round(3).to_string(index=False))
        res[f"horizon_W{W}"] = h.to_dict("records")
    for W in (30, 60):
        s = sqrt_n(W)
        print(f"\n=== W{W}: beat-count amplification (I vs In, K vs Kn, S vs Sn)")
        print(s.round(3).to_string())
        res[f"sqrt_n_W{W}"] = s.reset_index().to_dict("records")
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "checks.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
