"""HISTORICAL (iteration 5), not used by the manuscript and not a deployable score. Its population thresholds pool
raw donor windows excluding only the held-out corpus (not its family) and weigh datasets by their window counts. The
manuscript's 0-100 score and bands are computed by iter7_scoring.py (family-aware donors scored in the held-out
dataset's frame, datasets and persons weighted equally); the toolkit (toolkit/) implements the deployable version.

Scoring system v2: person-referenced departure evidence (0-100) + direction axis + two-axis state readout.

For every (unit, channel, fold) the scores are re-referenced to the unit's calibration windows (median / robust SD
of the score itself, so held-out rest is ~ N(0, 1)):
    E   = 100 * Phi(I~)                      departure evidence, I~ = calibration-referenced index
          bands (label-free, nominal rates): Low I~ < 1.2816 (< 90th rest percentile), Medium < 2.3263 (< 99th),
          High >= 2.3263
    A   = signed level S (rest-scaled signed Kolmogorov statistic)  > 0 accelerating ("activated"), < 0 decelerating
    readout: Rest-like if I~ < t1; else Activated (stress-like) if A >= t2; else Engaged / intake (load-like).
The same construction is applied to the heart-rate comparators (departure |dHR|, direction dHR).

Evaluations (headline corpora, primary construct + rest windows):
 1. Band calibration: share of held-out rest windows in Low / Medium / High (nominal 90 / 9 / 1 %) and share of task
    windows outside Low.
 2. Three-state readout: rest -> 0, load -> 1, stress -> 2; per-corpus balanced accuracy over the classes present,
    (t1, t2) chosen leave-one-dataset-out; compared with the single-axis bands (c1 < c2 on I~) and with the HR
    readout.
 3. Dose-response: per-unit Spearman of E with designed level (graded corpora).

    python scripts/scoring_v2.py --tag final --window 60 [--out reports/benchmark/scoring_v2_W60.md]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from xeval import CONDS, headline, load_z  # noqa: E402
import rest_scale as RS  # noqa: E402
from eval_suite import md_table  # noqa: E402

KEYS = ["unit", "channel", "fold"]
Z90, Z99 = stats.norm.ppf(0.90), stats.norm.ppf(0.99)


def reref(z: pd.DataFrame, col: str) -> np.ndarray:
    """Re-reference a score to the unit's calibration windows: (x - median_cal) / robust SD_cal."""
    x = z[col].astype(float)
    cal = z.role == "calib_fit"
    g = x[cal].groupby([z.loc[cal, k] for k in KEYS])
    med = g.median()
    sd = ((g.quantile(0.75) - g.quantile(0.25)) / 1.349).clip(lower=0.25)    # floor: at least 1/4 calibration unit
    idx = pd.MultiIndex.from_frame(z[KEYS])
    return ((x.to_numpy() - med.reindex(idx).to_numpy()) / sd.reindex(idx).to_numpy())


def prepare(tag: str, W: int, mode: str = "global") -> dict[str, pd.DataFrame]:
    data = {}
    for c, cfg in CONDS.items():
        if not headline(c):
            continue
        z = load_z(tag, W, c, scale_mode=mode)
        if z is None:
            continue
        con = cfg["primary"][0]
        z = z.copy()
        # manuscript index: rest-calibrated components (rest_scale.py; constants of the same tag, outside the family)
        rc = RS.rest_components(z, tag, W, c)
        z["I"], z["S"] = ((rc.K + rc.D + rc.S) / np.sqrt(3)).to_numpy(float), rc.S.to_numpy(float)
        if mode == "reref":
            z["dep_I"], z["dir_I"] = reref(z, "I"), reref(z, "S")
            z["absHR"] = z.hrv_hr.abs()
            z["dep_HR"], z["dir_HR"] = reref(z, "absHR"), reref(z, "hrv_hr")
        else:                     # components already on fixed (LODO) scales: use them directly
            z["dep_I"], z["dir_I"] = z.I, z.S
            z["dep_HR"], z["dir_HR"] = z.hrv_hr.abs(), z.hrv_hr
        d = z[(z.role == "rest") | ((z.role == "cond") & (z.construct == con))].copy()
        d["target"] = np.where(d.role == "rest", 0, 1 if con == "load" else 2)
        data[c] = d
    return data


def bal_acc(y, p):
    cl = np.unique(y)
    return float(np.mean([np.mean(p[y == c] == c) for c in cl]))


def two_axis(dep, dirn, t1, t2):
    return np.where(dep < t1, 0, np.where(dirn >= t2, 2, 1))


def one_axis(dep, c1, c2):
    return np.where(dep < c1, 0, np.where(dep < c2, 1, 2))


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out")
    ap.add_argument("--scale-mode", default="global")
    a = ap.parse_args()
    data = prepare(a.tag, a.window, a.scale_mode)
    L = [f"# Scoring v2 — tag {a.tag}, W = {a.window} s\n"]
    # 1. band calibration: (a) person-only (nominal Gaussian cut-points), (b) population-conformal: cut-points =
    #    90th / 99th percentiles of held-out rest of the OTHER corpora (leave-one-dataset-out, label-free for the
    #    test person: only their own calibration windows are used)
    rows = []
    for c, d in data.items():
        r = {"corpus": c, "construct": d.construct[d.role == "cond"].iloc[0]}
        for s in ("I", "HR"):
            others = np.concatenate([o[f"dep_{s}"].to_numpy()[o.target.to_numpy() == 0] for k, o in data.items() if k != c])
            q90, q99 = np.nanquantile(others, [0.90, 0.99])
            dep = d[f"dep_{s}"].to_numpy()
            rest, task = dep[d.target == 0], dep[d.target > 0]
            r[f"rest_high_nom_{s}"] = np.nanmean(rest >= Z99)
            r[f"rest_low_{s}"] = np.nanmean(rest < q90)
            r[f"rest_high_{s}"] = np.nanmean(rest >= q99)
            r[f"task_notlow_{s}"] = np.nanmean(task >= q90)
            r[f"task_high_{s}"] = np.nanmean(task >= q99)
            r[f"q90_{s}"], r[f"q99_{s}"] = q90, q99
        rows.append(r)
    t = pd.DataFrame(rows)
    L += ["## 1. Bands: person-only nominal vs population-conformal cut-points (LODO; nominal rest 90 % Low, 1 % High)\n",
          md_table(t), "\n" + md_table(t.groupby("construct").mean(numeric_only=True).reset_index())]
    # 2. three-state readout, LODO thresholds
    grid1 = np.round(np.r_[np.arange(0.0, 12, 0.5), np.arange(12, 40.01, 2.0)], 2)
    grid2 = np.round(np.r_[np.arange(-6.0, 12, 0.5), np.arange(12, 40.01, 2.0)], 2)
    res = []
    for s in ("I", "HR"):
        dep = {c: d[f"dep_{s}"].to_numpy() for c, d in data.items()}
        dirn = {c: d[f"dir_{s}"].to_numpy() for c, d in data.items()}
        y = {c: d.target.to_numpy() for c, d in data.items()}
        ok = {c: np.isfinite(dep[c]) & np.isfinite(dirn[c]) for c in data}
        S2 = {c: np.array([[bal_acc(y[c][ok[c]], two_axis(dep[c][ok[c]], dirn[c][ok[c]], t1, t2)) for t2 in grid2]
                           for t1 in grid1]) for c in data}
        S1 = {c: np.array([[bal_acc(y[c][ok[c]], one_axis(dep[c][ok[c]], c1, c2)) if c2 > c1 else np.nan
                            for c2 in grid1] for c1 in grid1]) for c in data}
        for held in data:
            o2 = np.nanmean(np.stack([S2[c] for c in data if c != held]), 0)
            i, j = np.unravel_index(np.nanargmax(o2), o2.shape)
            o1 = np.nanmean(np.stack([S1[c] for c in data if c != held]), 0)
            k, l_ = np.unravel_index(np.nanargmax(o1), o1.shape)
            res.append({"corpus": held, "score": s, "two_axis": S2[held][i, j], "t1": grid1[i], "t2": grid2[j],
                        "one_axis": S1[held][k, l_], "c1": grid1[k], "c2": grid1[l_]})
    r = pd.DataFrame(res)
    r["construct"] = r.corpus.map(lambda c: CONDS[c]["primary"][0])
    wide = r.pivot_table(index=["corpus", "construct"], columns="score", values=["two_axis", "one_axis"]).reset_index()
    wide.columns = [" ".join(x).strip() if isinstance(x, tuple) else x for x in wide.columns]
    L += ["\n## 2. Three-state readout (rest / load / stress), LODO thresholds, balanced accuracy over present classes\n",
          md_table(wide), "\n" + md_table(wide.groupby("construct").mean(numeric_only=True).reset_index()),
          f"\nMean over corpora: " + ", ".join(f"{k} {wide[k].mean():.3f}" for k in wide.columns if k not in ("corpus", "construct")),
          "\nMedian LODO thresholds: " + ", ".join(
              f"{s}: t1={r[r.score == s].t1.median()}, t2={r[r.score == s].t2.median()}; c1={r[r.score == s].c1.median()}, "
              f"c2={r[r.score == s].c2.median()}" for s in ("I", "HR"))]
    # 3. dose-response of E
    rows = []
    for c, d in data.items():
        if d.level.notna().sum() == 0:
            continue
        lv = np.where(d.target == 0, 0.0, d.level.to_numpy(float))
        for s in ("I", "HR"):
            rh = []
            for _, g in d.assign(_lv=lv, _e=d[f"dep_{s}"]).groupby(KEYS):
                okk = np.isfinite(g._lv) & np.isfinite(g._e)
                if okk.sum() > 5 and g._lv[okk].nunique() > 2:
                    rh.append(stats.spearmanr(g._lv[okk], g._e[okk])[0])
            if rh:
                rows.append({"corpus": c, "score": s, "rho": np.nanmean(rh), "units": len(rh)})
    if rows:
        t3 = pd.DataFrame(rows).pivot_table(index="corpus", columns="score", values="rho").reset_index()
        L += ["\n## 3. Dose-response: per-unit Spearman of departure evidence with designed level (rest = 0)\n",
              md_table(t3), f"\nmean: " + ", ".join(f"{k} {t3[k].mean():.3f}" for k in ("I", "HR") if k in t3)]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
