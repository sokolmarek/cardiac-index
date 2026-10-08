"""Learned (but target-blind) fusion: leave-one-dataset-out L2 logistic regression per feature family.

The index family and the HRV family get identical treatment: calibration-standardised features plus their
absolute values (so both can express unsigned departures), class- and corpus-balanced weights, fitted on all
OTHER headline corpora (stress and load pooled: positives = either construct), evaluated as per-unit AUROC on the
held-out corpus. Answers: "with the same learning budget, does the index family carry more transportable
information than the HRV family?"

    python scripts/lodo_learned.py --tag v1 --window 60 [--C 0.1]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs/benchmark")
FAMILIES = {
    "index": ["pp0_ks", "pp0_z_med", "pp0_ks_signed", "pp0_z_disp", "pp8_ks", "pp8_ks_signed", "pp8_rdist",
              "pp8_rlevel", "pp8_rlogdet", "rg4_dist", "rg4_level", "rg4_logdet"],
    "hrv": ["hrv_hr", "hrv_hr_med", "hrv_rmssd", "hrv_sdnn", "hrv_sd1_sd2", "hrv_sd2", "hrv_baevsky"],
}


def design(d: pd.DataFrame, feats: list[str]) -> np.ndarray:
    X = d[feats].to_numpy(dtype=float)
    X = np.nan_to_num(np.clip(X, -20, 20), nan=0.0)
    return np.concatenate([X, np.abs(X)], axis=1)


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--C", type=float, default=0.1)
    a = ap.parse_args()
    conds = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
    data = {}
    for f in sorted((RUNS / a.tag / f"W{a.window}").glob("*.parquet")):
        cfg = conds[f.stem]
        if cfg.get("no_rest") or cfg.get("short_baseline") or not cfg.get("primary"):
            continue
        df = pd.read_parquet(f)
        df = df[df.channel == list(dict.fromkeys(df.channel))[0]]
        z = M.standardise(df)
        con = cfg["primary"][0]
        d = pd.concat([z[z.role == "rest"].assign(y=0), z[(z.role == "cond") & (z.construct == con)].assign(y=1)])
        if d.y.nunique() == 2 and M.unit_aucs(d, d.hrv_hr.to_numpy(float)).notna().any():
            data[f.stem] = (con, d)
    rows = []
    for held, (con, dt) in data.items():
        row = {"corpus": held, "construct": con}
        for fam, feats in FAMILIES.items():
            Xs, ys, ws = [], [], []
            for c, (_, d) in data.items():
                if c == held:
                    continue
                X, y = design(d, feats), d.y.to_numpy()
                w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
                Xs.append(X), ys.append(y), ws.append(w)
            clf = LogisticRegression(C=a.C, max_iter=2000)
            clf.fit(np.concatenate(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
            s = clf.decision_function(design(dt, feats))
            row[fam] = float(np.nanmean(M.unit_aucs(dt, s)))
        rows.append(row)
    r = pd.DataFrame(rows)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for con, g in r.groupby("construct"):
        print(f"{con}: index {g['index'].mean():.3f} vs hrv {g['hrv'].mean():.3f}; index better on "
              f"{int((g['index'] > g['hrv']).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
