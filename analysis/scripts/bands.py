"""0-100 score and Low / Medium / High bands for a closed-form index, cut-points chosen leave-one-dataset-out.

Score map (monotone, piecewise linear in the index value I, calibration z units):
    I <= 0 -> 0;  c1 -> 33.3;  c2 -> 66.7;  c3 = c2 + (c2 - c1) -> 100 (saturates).
Bands: Low < 33.3 <= Medium < 66.7 <= High, i.e. thresholds c1 < c2 on I.
Target categories: rest windows = Low (0), load windows = Medium (1), stress windows = High (2); graded corpora
also contribute their top designed level as High and lower levels as Medium when --graded-high is set.
For each held-out corpus, (c1, c2) maximise the mean (over the other corpora) quadratically weighted kappa;
reported: held-out kappa, band confusion, and per-unit monotonicity of median score over designed levels.

    python scripts/bands.py --tag v1 --window 60 --index I_KSA
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import metrics as M  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from eval_suite import candidates  # noqa: E402

RUNS = Path("runs/benchmark")


def score(I: np.ndarray, c1: float, c2: float) -> np.ndarray:
    c3 = c2 + (c2 - c1)
    x = np.asarray(I, float)
    return np.interp(x, [0.0, c1, c2, c3], [0.0, 100 / 3, 200 / 3, 100.0], left=0.0, right=100.0)


def band(I, c1, c2):
    return np.where(I < c1, 0, np.where(I < c2, 1, 2))


def kappa(y, b):
    ok = np.isfinite(y)
    if len(np.unique(y[ok])) < 2:
        return np.nan
    # balance classes: sample-weighted kappa
    w = np.zeros(len(y))
    for c in np.unique(y[ok]):
        w[y == c] = 1.0 / (y == c).sum()
    return cohen_kappa_score(y[ok], b[ok], weights="quadratic", sample_weight=w[ok])


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--index", default="I_KSA")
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
        d = z[(z.role == "rest") | ((z.role == "cond") & (z.construct == con))].copy()
        d["target"] = np.where(d.role == "rest", 0, 1 if con == "load" else 2)
        d["I"] = candidates(d)[a.index]
        d = d[np.isfinite(d.I)]
        if d.target.nunique() == 2:
            data[f.stem] = d
    grid = np.round(np.arange(0.25, 20.01, 0.25), 2)
    pairs = [(c1, c2) for c1 in grid for c2 in grid if c2 > c1 + 0.2]
    K = {c: np.array([kappa(d.target.to_numpy(float), band(d.I.to_numpy(), c1, c2)) for c1, c2 in pairs])
         for c, d in data.items()}
    rows = []
    for held, d in data.items():
        others = np.nanmean(np.stack([K[c] for c in data if c != held]), axis=0)
        c1, c2 = pairs[int(np.nanargmax(others))]
        b = band(d.I.to_numpy(), c1, c2)
        y = d.target.to_numpy()
        conf = pd.crosstab(pd.Series(y, name="target"), pd.Series(b, name="band"), normalize="index")
        mono = np.nan
        if d.level.notna().any() and d.level.nunique() >= 2:
            s = score(d.I.to_numpy(), c1, c2)
            lv = np.where(d.role == "rest", 0, d.level)
            per = pd.DataFrame({"u": d.unit.to_numpy(), "lv": lv, "s": s}).dropna().groupby(["u", "lv"]).s.median()
            mono = float(np.mean([np.all(np.diff(g.to_numpy()) >= 0) for _, g in per.groupby(level=0) if len(g) > 2]))
        rows.append({"corpus": held, "c1": c1, "c2": c2, "kappa": kappa(y.astype(float), b),
                     "rest_low": conf.loc[0, 0] if 0 in conf.index and 0 in conf.columns else 0.0,
                     "task_in_target": conf.loc[y.max(), y.max()] if y.max() in conf.columns else 0.0,
                     "task_not_low": 1 - (conf.loc[y.max(), 0] if 0 in conf.columns else 0.0),
                     "monotone_units": mono})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"mean kappa {r.kappa.mean():.3f}; rest->Low {r.rest_low.mean():.2f}; task->target band "
          f"{r.task_in_target.mean():.2f}; task not Low {r.task_not_low.mean():.2f}; "
          f"median cut-points c1={r.c1.median()} c2={r.c2.median()}")


if __name__ == "__main__":
    main()
