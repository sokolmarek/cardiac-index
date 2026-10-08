"""Iteration 6: what the index offers beyond HR and HRV scores (per-unit AUROC tables from iter6_eval).

For each window length and each score:
- construct means and their average (one score for both constructs);
- worst dataset (minimum per-dataset AUROC over all 18 headline datasets) and number of datasets below 0.6;
- persons: share of units detected (AUROC >= 0.8) and share with a reversed response (AUROC < 0.4), both constructs
  pooled with each dataset weighted equally;
- rank of the score among all scores in each dataset (how often it is first or second).

    python scripts/iter6_advantages.py --index "rs|stouffer:K+D+S" --windows 30 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import iter6_cands  # noqa: E402
import iter6_eval as E  # noqa: E402

SCORES = ["H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4", "H_HRV", "H_RMSSD", "H_SDNN", "H_SD1SD2", "H_BAE"]


def battery(p: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    cm = p.groupby(["construct", "corpus"])[names].mean()
    mm = cm.groupby(level=0).mean()
    out = pd.DataFrame(index=names)
    out["stress"] = mm.loc["stress", names]
    out["load"] = mm.loc["load", names]
    out["mean_both"] = (out.stress + out.load) / 2
    out["worst_dataset"] = cm.min()
    out["n_below_0.6"] = (cm < 0.6).sum()
    ranks = cm.rank(axis=1, ascending=False)
    out["first_in"] = (ranks <= 1).sum()
    out["top2_in"] = (ranks <= 2).sum()
    # persons, each dataset weighted equally
    det = p.groupby(["construct", "corpus"])[names].agg(lambda v: np.mean(v.dropna() >= 0.8))
    rev = p.groupby(["construct", "corpus"])[names].agg(lambda v: np.mean(v.dropna() < 0.4))
    out["persons_detected"] = det.mean()
    out["persons_reversed"] = rev.mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", nargs="+", default=["rs|stouffer:K+D+S", "I_KSA"])
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 30, 60, 90, 120])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="advantages")
    a = ap.parse_args()
    iter6_cands.register_all()
    if a.tag:
        E.TAG = a.tag
    res = {}
    for W in a.windows:
        p = E.unit_table(W, a.index)
        t = battery(p, a.index + SCORES)
        print(f"\n=== W{W}")
        print(t.round(3).to_string())
        res[W] = t.to_dict("index")
    E.OUT.mkdir(parents=True, exist_ok=True)
    (E.OUT / f"{a.out}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
