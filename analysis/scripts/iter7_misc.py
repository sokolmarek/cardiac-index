"""Iteration 7 (corrected after review): responders that one score misses, and sleep deprivation.

1. Hidden responders: per person (units averaged), detected = per-unit AUROC >= 0.8, missed = AUROC < 0.6, from the
   reactivity table of iter7_predict.py (one joint window mask for all scores, folds kept apart); share of persons
   detected by one score and missed by the other, datasets weighted equally, 95 % intervals from resampling persons.
   Descriptive thresholds, not estimates of reliable individual detection.
2. DMDT Exp4 sleep condition (alert >= 7 h vs drowsy < 6 h, between persons): resting descriptors (first calibration
   half) and reactivity. Exploratory between-person associations among many tests.
(Recovery after stress moved to iter7_traj.py, rest-centred and with a drift control.)

    python scripts/iter7_misc.py --window 30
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
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402

RUNS = Path("runs")
OUT = REPO / "reports/benchmark/iter7"
SC = ["I", "H_HR", "H_absHR", "H_dep4", "K", "D", "S"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    a = ap.parse_args()
    W = a.window
    res = {}

    # 2. hidden responders
    rx = pd.read_parquet(RUNS / "iter7" / f"reactivity_W{W}.parquet")
    rx = rx.groupby(["construct", "corpus", "participant"]).mean(numeric_only=True).reset_index()
    out = {}
    for con, g in rx.groupby("construct"):
        n = g.groupby("corpus").size()
        g = g[g.corpus.isin(n[n >= 5].index)].copy()
        cols = []
        for a_, b_ in [("I", "H_HR"), ("I", "H_dep4"), ("I", "H_absHR")]:
            ga, gb = g[f"{a_}_auc"], g[f"{b_}_auc"]
            g[f"{a_}_only|{b_}"] = ((ga >= 0.8) & (gb < 0.6)).astype(float).where(ga.notna() & gb.notna())
            g[f"{b_}_only|{a_}"] = ((gb >= 0.8) & (ga < 0.6)).astype(float).where(ga.notna() & gb.notna())
            cols += [f"{a_}_only|{b_}", f"{b_}_only|{a_}"]
        cb = C.corpus_boot(g, cols, B=1000)
        out[con] = {"datasets": int(g.corpus.nunique()), "persons": int(len(g)), **cb.to_dict("index")}
        print(f"\n== 1. {con}: persons detected (AUROC >= 0.8) by one score and missed (< 0.6) by the other "
              f"({out[con]['persons']} persons, {out[con]['datasets']} datasets)")
        print(cb.round(3).to_string())
    res["hidden_responders"] = out

    # 3. sleep deprivation (DMDT Exp4)
    labs = []
    for f in glob.glob(str(REPO / "data/processed/DMDT_EXP4/signals/*/*/*/labels.parquet")):
        rel = f.split("/signals/")[1].rsplit("/labels.parquet", 1)[0]
        l = pd.read_parquet(f)
        if "item" not in l:
            continue
        v = l[l["item"].isin(["participant_sleep_condition", "participant_time_sleep_hours", "KSS_0"])]
        for it, g in v.groupby("item"):
            labs.append({"participant": rel.split("/")[0], "item": it, "value": float(g.value.iloc[0])})
    lb = pd.DataFrame(labs).groupby(["participant", "item"]).value.first().unstack()
    units = pd.read_parquet(RUNS / "iter7" / "units.parquet")
    u = units[units.corpus == "DMDT_EXP4"].merge(lb, left_on="participant", right_index=True, how="inner")
    r4 = rx[rx.corpus == "DMDT_EXP4"].merge(lb, left_on="participant", right_index=True, how="inner")
    print(f"\n== 2. DMDT Exp4 sleep condition: {u.participant.nunique()} persons")
    srows = []
    for df, cols in ((u, ["rest_hr", "rest_rmssd", "rest_sdnn", "rest_ig_cv", "rest_ar_persistence"]),
                     (r4, ["I_resp", "H_HR_resp", "H_dep4_resp", "S_resp", "D_resp", "I_auc", "H_HR_auc"])):
        for col in cols:
            a1 = df[df.participant_sleep_condition == 1][col].dropna()
            a2 = df[df.participant_sleep_condition == 2][col].dropna()
            if len(a1) >= 5 and len(a2) >= 5:
                srows.append({"variable": col, "alert_median": a1.median(), "drowsy_median": a2.median(),
                              "n_alert": len(a1), "n_drowsy": len(a2),
                              "p_mannwhitney": stats.mannwhitneyu(a1, a2).pvalue})
            if "KSS_0" in df and df.KSS_0.notna().sum() > 10:
                rr = stats.spearmanr(df[col], df.KSS_0, nan_policy="omit")
                srows[-1]["rho_KSS"] = rr[0]
                srows[-1]["p_KSS"] = rr[1]
    sl = pd.DataFrame(srows)
    print(sl.round(3).to_string(index=False))
    res["sleep"] = sl.to_dict("records")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"misc_W{W}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
