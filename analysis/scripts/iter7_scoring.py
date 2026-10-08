"""Iteration 7 (corrected after review): 0-100 score and Low / Medium / High bands, and graded dose-response.

Percentile = 100 x (1 - p), p = weighted share of the population's held-out resting windows at or above the window's
score. The population is the donor datasets outside the held-out dataset's family, scored in the held-out dataset's
frame (iter7_data.reference_windows: its leave-one-family-out constants), so that no data of the family enter the
reference; rest windows only, never task labels. Every donor dataset weighs the same, every person within a dataset
the same, every window within a person the same (so long recordings and large datasets do not dominate). Bands: Low
< 90, Medium 90-99, High >= 99 (nominal per-window rest rates 10 % and 1 %), identical to the 0-100 "surprise" score
min(100, (100/3) log10(1 / max(p, 0.001))) at 33.3 and 66.7 (surprise()). Fold-specific scores are used throughout (a
rest window counts in the fold in which it is held out).

Reported per construct (datasets and persons weighted equally): rest share in Medium+ and in High for the resting
windows next to the calibration (`calib_other_half`) and for other resting spans (hours away or between tasks, where
drift appears); High alarm episodes per hour of rest (runs of consecutive High windows; every person's rate first,
then persons averaged); task share in Medium+ and
High; within-person Spearman of the designed difficulty level (rest = 0) with the level-mean score, on the unbounded
scores (no percentile ties).

    python scripts/iter7_scoring.py --windows 30 60 120
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402
import xeval as X  # noqa: E402

SC = ["I", "I_old", "H_HR", "H_absHR", "H_dep4", "S"]


def weights(df: pd.DataFrame) -> np.ndarray:
    """1 per dataset, split equally over persons, then equally over each person's windows."""
    n_pw = df.groupby(["corpus", "participant"]).t0.transform("size").to_numpy(float)
    n_p = df.groupby("corpus").participant.transform("nunique").to_numpy(float)
    return 1.0 / (n_pw * n_p)


def pct_scores(w: pd.DataFrame, s: str, ref: pd.DataFrame) -> pd.Series:
    """100 x (1 - p), p = weighted share of the target's population reference (ref rows with target == corpus: donor
    resting windows in the target's frame, already restricted to the joint window mask) at or above the score."""
    out = pd.Series(np.nan, index=w.index)
    for c, g in w.groupby("corpus"):
        r = ref[ref.target == c].dropna(subset=[s])
        if r.corpus.nunique() < 5:
            continue
        r = r.assign(wt=weights(r))
        o = np.argsort(r[s].to_numpy())
        xs, cw = r[s].to_numpy()[o], np.cumsum(r.wt.to_numpy()[o])
        cw /= cw[-1]
        v = g[s].to_numpy(float)
        k = np.searchsorted(xs, v, side="left")                          # reference values below v
        below = np.where(k > 0, cw[np.maximum(k - 1, 0)], 0.0)
        out.loc[g.index] = np.where(np.isfinite(v), 100.0 * below, np.nan)
    return out


def surprise(pct) -> np.ndarray:
    """0-100 score from the percentile: min(100, (100/3) log10(1 / max(p, 0.001))), p = 1 - pct/100."""
    p = 1.0 - np.asarray(pct, float) / 100.0
    with np.errstate(invalid="ignore"):
        return np.minimum(100.0, (100.0 / 3.0) * np.log10(1.0 / np.maximum(p, 1e-3)))


def episodes_per_hour(r: pd.DataFrame, col: str, step: float) -> float:
    """High-band onsets per hour of resting time (runs of consecutive windows at the window step). Every person's
    rate is computed over that person's resting exposure, then the persons are averaged (each person weighs the
    same)."""
    rates = []
    for _, gp in r.groupby("participant"):
        n_on, secs = 0, 0.0
        for _, g in gp.groupby(["unit", "fold", "rec", "name"]):
            g = g.sort_values("t0")
            hi = (g[col] >= 99).to_numpy()
            gap = np.r_[True, np.diff(g.t0.to_numpy()) > step * 1.5]
            n_on += int((hi & (gap | ~np.r_[False, hi[:-1]])).sum())
            secs += len(g) * step
        if secs:
            rates.append(3600.0 * n_on / secs)
    return float(np.mean(rates)) if rates else np.nan


def pw_mean(df: pd.DataFrame, col: str) -> float:
    """Person-weighted mean within one dataset."""
    return float(df.groupby("participant")[col].mean().mean()) if len(df) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[30, 60, 120])
    ap.add_argument("--paper", action="store_true",
                    help="manuscript version: the earlier index I_old is left out of the joint window mask "
                         "(output reports/paper/scoring_paper.json)")
    a = ap.parse_args()
    out = C.OUT / "scoring.json"
    if a.paper:
        SC.remove("I_old")
        out = REPO / "reports/paper/scoring_paper.json"
    res = {}
    for W in a.windows:
        w = C.windows(W)
        w = w[w.role.isin(["rest", "cond"])].dropna(subset=SC).copy()           # joint window mask
        ref = C.reference(W).dropna(subset=SC)                                  # the same mask on the reference
        head = [c for c in X.CONDS if X.headline(c)]
        prim = {c: X.CONDS[c]["primary"][0] for c in head}
        ws = w[(w.corpus == "WESAD") & (w.fold == 0) & (w.role == "cond")]
        step = float(ws.groupby(["unit", "rec", "name"]).t0.apply(lambda v: np.median(np.diff(np.sort(v)))).median())
        for s in SC:
            w[f"p_{s}"] = pct_scores(w, s, ref)
        w = w[w.corpus.isin(head)]
        rows = []
        for c, g in w.groupby("corpus"):
            con = prim[c]
            near = g[(g.role == "rest") & (g.name == "calib_other_half")]
            far = g[(g.role == "rest") & (g.name != "calib_other_half")]
            task = g[(g.role == "cond") & (g.construct == con)]
            r = {"corpus": c, "construct": con, "has_far_rest": len(far) > 0}
            for s in SC:
                p = f"p_{s}"
                for lab, d in (("rest", near), ("far_rest", far), ("task", task)):
                    r[f"{s}|{lab}_med+"] = pw_mean(d.assign(x=(d[p] >= 90).astype(float)), "x")
                    r[f"{s}|{lab}_high"] = pw_mean(d.assign(x=(d[p] >= 99).astype(float)), "x")
                r[f"{s}|rest_high_per_h"] = episodes_per_hour(pd.concat([near, far]), p, step)
            rows.append(r)
        t = pd.DataFrame(rows)
        summ = []
        for s in SC:
            for con, g in t.groupby("construct"):
                fr = g[g.has_far_rest]
                summ.append({"score": s, "construct": con,
                             "rest_med+": g[f"{s}|rest_med+"].mean(), "rest_high": g[f"{s}|rest_high"].mean(),
                             "rest_high_max": g[f"{s}|rest_high"].max(),
                             "far_rest_high": fr[f"{s}|far_rest_high"].mean() if len(fr) else np.nan,
                             "far_rest_high_max": fr[f"{s}|far_rest_high"].max() if len(fr) else np.nan,
                             "alarms_per_h": g[f"{s}|rest_high_per_h"].mean(),
                             "task_med+": g[f"{s}|task_med+"].mean(), "task_high": g[f"{s}|task_high"].mean()})
        sm = pd.DataFrame(summ)
        print(f"\n=== W{W}: bands from the weighted population percentile of donor rest (step {step:g} s)")
        print(sm.round(3).to_string(index=False))
        print("datasets with far rest spans:", t[t.has_far_rest].corpus.tolist())

        gr = []
        for c, g in w.groupby("corpus"):
            con = prim[c]
            gg = g[((g.role == "rest") & (g.name == "calib_other_half")) | ((g.construct == con) & g.level.notna()
                                                                            & (g.role == "cond"))].copy()
            gg["lvl"] = np.where(gg.role == "rest", 0.0, gg.level.astype(float))
            for s in SC:
                rw, rt = [], []
                for (u, f), h in gg.groupby(["unit", "fold"]):
                    m = h.groupby("lvl")[s].mean()
                    if len(m) >= 3:
                        rw.append((u, stats.spearmanr(m.index, m.to_numpy())[0]))
                    mt = m.drop(index=0.0, errors="ignore")
                    if len(mt) >= 2 and mt.nunique() > 1:
                        rt.append((u, stats.spearmanr(mt.index, mt.to_numpy())[0]))
                if rw:
                    uw = pd.DataFrame(rw, columns=["u", "r"]).groupby("u").r.mean()
                    ut = pd.DataFrame(rt, columns=["u", "r"]).groupby("u").r.mean() if rt else pd.Series(dtype=float)
                    gr.append({"corpus": c, "construct": con, "score": s, "units": len(uw),
                               "rho_with_rest": float(uw.mean()), "rho_task_only": float(ut.mean()) if len(ut) else np.nan})
        gr = pd.DataFrame(gr)
        if len(gr):
            gr = gr[gr.units >= 5]
            print(f"--- graded levels ({gr.corpus.nunique()} datasets): within-unit Spearman of the level-mean score "
                  f"with the designed level, mean over datasets")
            print(gr.groupby("score")[["rho_with_rest", "rho_task_only"]].mean().round(3).to_string())
        res[W] = {"bands_per_corpus": t.to_dict("records"), "bands": sm.to_dict("records"),
                  "graded": gr.to_dict("records")}
    C.OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
