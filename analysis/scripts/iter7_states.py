"""Iteration 7: what kind of departure is it? Component signatures of stress, load, physical effort, breathing,
emotion, anticipation and recovery, and within-person discrimination between them.

Per unit and construct: mean component vector (K~, D~, S~, L; ΔHR, ΔRMSSD) over the construct's windows. ΔRMSSD is
signed as measured (positive = higher RMSSD than at rest; H_RMSSD itself is direction-signed, lower = positive).
Every feature is evaluated on one joint window mask; pairwise AUROCs are computed within each unit and fold and
averaged over folds.
Signatures: median over units within a corpus, then mean over corpora (equal weight).
Discrimination: for every pair of constructs present in the same unit, per-unit AUROC of windows of construct A vs B
using one feature (e.g. S~ - D~, the 'direction' of the departure), averaged over units and corpora.

    python scripts/iter7_states.py --window 30
"""
from __future__ import annotations

import argparse
import itertools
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
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs")
OUT = REPO / "reports/benchmark/iter7"
CON = ["rest", "stress", "load", "physical", "breathing", "emotion", "anticipation", "recovery", "other"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    a = ap.parse_args()
    W = a.window
    w = pd.read_parquet(RUNS / "iter7" / f"win_W{W}.parquet")
    w = w[w.role.isin(["rest", "cond"])].copy()
    w["con"] = np.where(w.role == "rest", "rest", w.construct)
    w = w[w.con.isin(CON)]
    w["S_minus_D"] = (w.S - w.D) / np.sqrt(2)
    w["theta"] = np.degrees(np.arctan2(w.S, w.D))
    w["dRMSSD"] = -w.H_RMSSD                     # H_RMSSD is direction-signed (lower RMSSD = positive)
    feats = ["I", "K", "D", "S", "L", "H_HR", "dRMSSD", "S_minus_D"]
    w = w.dropna(subset=feats + ["theta"])       # joint window mask
    per_unit = w.groupby(["corpus", "unit", "con"])[feats].mean()
    sig = per_unit.groupby(level=["corpus", "con"]).median()
    n_units = per_unit.groupby(level=["corpus", "con"]).size().rename("units")
    sig = sig.join(n_units)
    sig = sig[sig.units >= 5]
    table = sig.groupby(level="con")[feats].mean().join(sig.groupby(level="con").size().rename("corpora"))
    print("\n== component signature per construct (median over units, mean over corpora; z units)")
    print(table.loc[[c for c in CON if c in table.index]].round(2).to_string())

    rows = []
    for (corpus, unit, fold), g in w.groupby(["corpus", "unit", "fold"]):
        present = [c for c in CON if (g.con == c).sum() >= 3]
        for a_, b_ in itertools.combinations(present, 2):
            ga, gb = g[g.con == a_], g[g.con == b_]
            y = np.r_[np.ones(len(ga)), np.zeros(len(gb))]
            r = {"corpus": corpus, "unit": unit, "pair": f"{a_} vs {b_}"}
            for f in feats + ["theta"]:
                r[f] = M._auc(y, np.r_[ga[f].to_numpy(float), gb[f].to_numpy(float)])
            rows.append(r)
    d = pd.DataFrame(rows).groupby(["pair", "corpus", "unit"])[feats + ["theta"]].mean().reset_index()
    pc = d.groupby(["pair", "corpus"])[feats + ["theta"]].mean()
    npc = d.groupby(["pair", "corpus"]).size().rename("units")
    pc = pc.join(npc)
    pc = pc[pc.units >= 5]
    pairs = pc.groupby(level="pair")[feats + ["theta"]].mean().join(pc.groupby(level="pair").size().rename("corpora"))
    print("\n== within-person AUROC, construct A (first) vs B, one feature at a time (0.5 = no separation; "
          "< 0.5 = B higher)")
    print(pairs.round(2).to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"states_W{W}.json").write_text(json.dumps({"signature": table.reset_index().to_dict("records"),
                                                       "pairs": pairs.reset_index().to_dict("records"),
                                                       "per_corpus": pc.reset_index().to_dict("records")},
                                                      indent=1, default=float))


if __name__ == "__main__":
    main()
