"""Iteration 7: does the index follow how overwhelming a task feels?

1. Task level, within person: per unit, Spearman between the task-mean score and the task's rating across that
   person's rated tasks (units with >= 3 rated tasks); mean over units, per corpus and item.
2. Task level, between persons: per corpus and item, Spearman between the person's mean score over rated tasks and the
   person's mean rating.
3. Continuous self-report: CL-Drive and CLARE rate mental effort (Paas, 1-9) every 10 s while driving; within each
   unit, Spearman between the score of each task window and the mean rating inside the window.

Corrected after review: a window is attached to a rated span only if it lies entirely inside it; every score is
evaluated on one joint window mask; correlations are computed within each unit and fold, averaged over folds, then
over units; several items of one dataset are averaged before datasets are averaged (datasets weighted equally).

    python scripts/iter7_selfreport.py --window 30
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import selfreport as SR  # noqa: E402
from src.cardiac_index import benchmark as B  # noqa: E402

RUNS = Path("runs")
OUT = REPO / "reports/benchmark/iter7"
SC = ["I", "I_old", "H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4", "H_HRV", "K", "D", "S"]
SR.ITEMS.update({
    "StressID": (r"stress|arousal", "after"),
    "MAUS": (r"Mental Demand|Effort|weighted_global|Frustration", "after"),
    "ADABASE": (r"MENTAL|EFFORT|FRUSTRATION", "after"),
    "WESAD": (r"dim:Arousal|panas:Stressed|panas:Nervous", "after"),
    "UNIVERSE": (r"nasa\.weighted_nasa_score|nasa\.mental_demand|likert\.stress|likert\.mental_effort", "direct"),
    "WAUC_MULES": (r"Mental Demand|Effort", "direct"),
    "DMDT_EXP3": (r"nasa_mental_demand", "direct"),
    "CLAS": (r"arousal", "direct"),        # ratings hang on the rated block (protocol_element)
    "VitaStress": (r"arousal", "after"),
    "WDDFIS": (r"stress_level", "direct"),  # ratings hang on the rated block (protocol_element)
})


def safe_ratings(corpus: str, rel: str, cfg: dict) -> pd.DataFrame:
    try:
        return SR.ratings(corpus, rel, cfg)
    except KeyError:                                 # recordings whose label table has no rating items
        return pd.DataFrame()


def task_level(w: pd.DataFrame, conds: dict, W: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    within, between = [], []
    for corpus in SR.ITEMS:
        z = w[(w.corpus == corpus) & (w.role == "cond")].dropna(subset=SC)             # joint window mask
        if z.empty:
            continue
        R = pd.concat([safe_ratings(corpus, rel, conds[corpus]) for rel in z.rec.unique()] or [pd.DataFrame()])
        if R.empty:
            continue
        z = SR.attach_rated(z, R, W)
        agg = z.groupby(["unit", "participant", "fold", "rec", "t0_span"])[SC].mean().reset_index()
        for item, g in R.groupby("item"):
            j = agg.merge(g, on=["rec", "t0_span"])
            if j.empty:
                continue
            row = {"corpus": corpus, "item": item}
            per = []
            for (u, f), uu in j.groupby(["unit", "fold"]):
                if len(uu) >= 3 and uu.value.nunique() > 1:
                    per.append({"unit": u, **{k: stats.spearmanr(uu[k], uu.value)[0] if uu[k].nunique() > 1
                                              else np.nan for k in SC}})
            if len({r["unit"] for r in per}) < 5:
                continue
            pu = pd.DataFrame(per).groupby("unit")[SC].mean()
            row.update(pu.mean().to_dict())
            row["units"] = len(pu)
            within.append(row)
            pp = j.groupby("participant")[SC + ["value"]].mean()
            if len(pp) >= 10 and pp.value.nunique() > 2:
                rb = {"corpus": corpus, "item": item, "persons": len(pp)}
                for k in SC:
                    rb[k] = stats.spearmanr(pp[k], pp.value, nan_policy="omit")[0]
                between.append(rb)
    return pd.DataFrame(within), pd.DataFrame(between)


def paas_series(corpus: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(B.STORE / corpus / "signals/*/*/*/labels.parquet")):
        rel = f.split("/signals/")[1].rsplit("/labels.parquet", 1)[0]
        lab = pd.read_parquet(f)
        if "item" not in lab:
            continue
        lab = lab[lab["item"] == "paas"]
        if lab.empty:
            continue
        ev = pd.read_parquet(f.replace("labels.parquet", "events.parquet"))
        x = lab.merge(ev[["event_id", "onset_s", "offset_s"]], on="event_id")
        rows.append(pd.DataFrame({"rec": rel, "t0": x.onset_s.to_numpy(float), "t1": x.offset_s.to_numpy(float),
                                  "paas": pd.to_numeric(x.value, errors="coerce").to_numpy(float)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def continuous(w: pd.DataFrame, W: int) -> pd.DataFrame:
    out = []
    for corpus in ("CL-Drive", "CLARE"):
        ps = paas_series(corpus)
        if ps.empty:
            continue
        z = w[(w.corpus == corpus) & (w.role.isin(["cond", "rest"]))].dropna(subset=SC).copy()
        z["t0"] = z.t0.astype(float)
        vals = []
        for rec, g in z.groupby("rec"):
            p = ps[ps.rec == rec]
            if p.empty:
                vals.append(pd.Series(np.nan, index=g.index))
                continue
            mid = (p.t0.to_numpy() + p.t1.to_numpy()) / 2
            v = [np.nanmean(p.paas.to_numpy()[(mid >= t) & (mid < t + W)]) if ((mid >= t) & (mid < t + W)).any()
                 else np.nan for t in g.t0.to_numpy()]
            vals.append(pd.Series(v, index=g.index))
        z["paas"] = pd.concat(vals)
        z = z.dropna(subset=["paas"])
        for scope, zz in (("task windows", z[z.role == "cond"]),):
            row = {"corpus": corpus, "scope": scope, "windows": len(zz)}
            n = 0
            for k in SC:
                rhos = []
                for (uu, _f), u in zz.groupby(["unit", "fold"]):
                    if len(u) >= 8 and u.paas.nunique() > 1 and u[k].nunique() > 1:
                        rhos.append((uu, stats.spearmanr(u[k], u.paas, nan_policy="omit")[0]))
                rr = pd.DataFrame(rhos, columns=["unit", "rho"]).groupby("unit").rho.mean() if rhos else pd.Series()
                row[k] = float(rr.mean()) if len(rr) else np.nan
                rhos = list(rr)
                n = max(n, len(rhos))
            row["units"] = n
            out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--paper", action="store_true",
                    help="manuscript version: the earlier index I_old is left out of the joint window mask "
                         "(output reports/paper/selfreport_paper_W{W}.json)")
    a = ap.parse_args()
    W = a.window
    out = OUT / f"selfreport_W{W}.json"
    if a.paper:
        SC.remove("I_old")
        out = REPO / "reports/paper" / f"selfreport_paper_W{W}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    w = pd.read_parquet(RUNS / "iter7" / f"win_W{W}.parquet")
    w["participant"] = w.participant.astype(str)
    conds = B.load_conditions()
    wi, be = task_level(w, conds, W)
    show = [x for x in ["I", "I_old", "H_HR", "H_HRmed", "H_absHR", "H_dep4", "H_HRV", "K", "D", "S"] if x in SC]
    print("\n== 1. within person: Spearman between task-mean score and the task's rating (mean over units)")
    print(wi[["corpus", "item", "units"] + show].round(3).to_string(index=False))
    wc = wi.groupby("corpus")[show].mean()
    print(f"mean over {len(wc)} datasets (items averaged within dataset):", wc.mean().round(3).to_dict())
    print("\n== 2. between persons: person's mean score vs person's mean rating")
    print(be[["corpus", "item", "persons"] + show].round(3).to_string(index=False))
    print("mean over datasets:", be.groupby("corpus")[show].mean().mean().round(3).to_dict())
    co = continuous(w, W)
    print("\n== 3. continuous self-rated effort (Paas every 10 s): within-unit Spearman over windows")
    print(co[["corpus", "scope", "units"] + show].round(3).to_string(index=False))
    out.write_text(json.dumps({"within": wi.to_dict("records"),
                                                           "between": be.to_dict("records"),
                                                           "continuous": co.to_dict("records")},
                                                          indent=1, default=float))


if __name__ == "__main__":
    main()
