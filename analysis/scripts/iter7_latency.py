"""Iteration 7: how fast does each score flag a task, at matched false alarms?

Per unit and fold, each score's alarm threshold is the 95th percentile of that fold's held-out resting windows
(`calib_other_half`), so every score has about 5 % false alarms per resting window for every person. For each primary
task block (windows fully inside the labelled span), the detection latency is the end time (from onset) of the first
window above threshold; a persistent alarm needs two consecutive windows above threshold (adjacent in time: one
configured window step (W/2) apart, so a missing window breaks the pair). Reported: share of blocks
detected within 30, 60, 120 and 300 s (blocks at least 300 s long, fixed cohort), datasets and persons weighted
equally, 95 % intervals from resampling persons, and the paired difference index minus comparator.

    python scripts/iter7_latency.py --windows 10 30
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
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402

SC = ["I", "H_HR", "H_absHR", "H_dep4"]
HOR = [30, 60, 120, 300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 30])
    a = ap.parse_args()
    res = {}
    sp = C.spans()
    for W in a.windows:
        w = C.windows(W).dropna(subset=SC)                                        # joint window mask
        thr = w[(w.role == "rest") & (w.name == "calib_other_half")].groupby(["corpus", "unit", "fold"])[SC] \
            .quantile(0.95)
        t = C.attach(C.primary(w), sp, W)
        t = t[(t.span_t1 - t.span_t0) >= 300]
        step = W / 2.0             # configured task-window step (iter6_windows.window_rows, step_frac 0.5)
        th = thr.reindex(pd.MultiIndex.from_frame(t[["corpus", "unit", "fold"]])).to_numpy()
        rows = []
        for j, s in enumerate(SC):
            t[f"hit_{s}"] = t[s].to_numpy() > th[:, j]
        for (c, p, u, f, sid), g in t.groupby(["corpus", "participant", "unit", "fold", "span_id"]):
            g = g.sort_values("t_on")
            g = g[g.t_on + W <= 300 + 1e-6]
            if g.empty or not np.isfinite(th[t.index.get_indexer(g.index[:1])[0]]).all():
                continue
            r = {"corpus": c, "participant": p, "unit": u, "fold": f, "span_id": sid,
                 "construct": g.construct.iloc[0]}
            tend = (g.t_on + W).to_numpy()
            adj = np.r_[False, np.abs(np.diff(g.t_on.to_numpy()) - step) <= 1e-6]   # previous window one step back
            for s in SC:
                h = g[f"hit_{s}"].to_numpy()
                h2 = h & np.r_[False, h[:-1]] & adj
                for lab, hh in (("1", h), ("2", h2)):
                    first = tend[hh][0] if hh.any() else np.inf
                    for H in HOR:
                        r[f"{s}|{lab}|{H}"] = float(first <= H + 1e-6)
            rows.append(r)
        d = pd.DataFrame(rows)
        d = d.groupby(["corpus", "participant", "unit", "span_id", "construct"]).mean(numeric_only=True).reset_index()
        out = {}
        for con, g in d.groupby("construct"):
            n = g.groupby("corpus").participant.nunique()
            g = g[g.corpus.isin(n[n >= 5].index)]
            cols = [f"{s}|{lab}|{H}" for s in SC for lab in ("1", "2") for H in HOR]
            tb, pt, dr = C.corpus_boot(g, cols, B=1000, draws=True)
            diff = {}
            for s in SC[1:]:
                for lab in ("1", "2"):
                    for H in HOR:
                        i, k = cols.index(f"I|{lab}|{H}"), cols.index(f"{s}|{lab}|{H}")
                        dd = dr[:, i] - dr[:, k]
                        diff[f"I-{s}|{lab}|{H}"] = {"diff": float(pt[i] - pt[k]), "lo": float(np.nanquantile(dd, 0.025)),
                                                     "hi": float(np.nanquantile(dd, 0.975))}
            out[con] = {"datasets": int(g.corpus.nunique()), "persons": int(g.participant.nunique()),
                        "blocks": int(len(g)), "share": tb.to_dict("index"), "diff": diff}
            print(f"\n=== W{W} {con}: {out[con]['blocks']} blocks, {out[con]['persons']} persons, "
                  f"{out[con]['datasets']} datasets; share of blocks flagged within H s (5 % rest alarms per window)")
            for lab, name in (("1", "first window above threshold"), ("2", "two consecutive windows")):
                tab = pd.DataFrame({s: [tb.loc[f"{s}|{lab}|{H}", "est"] for H in HOR] for s in SC}, index=HOR)
                print(f"-- {name}\n{tab.round(3).to_string()}")
            print("-- index minus comparator (first window):")
            print(pd.DataFrame({k: v for k, v in diff.items() if "|1|" in k}).T.round(3).to_string())
        res[W] = out
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "latency.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
