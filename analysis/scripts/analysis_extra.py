"""Reviewer analyses on scored windows.

1. beyond-HR: within each unit, the index is regressed (label-free, all windows of the unit) on dHR and |dHR|;
   the per-unit AUROC of the residual says whether the index carries information beyond heart rate.
   The unsigned HRV departure H_dep4 gets the same treatment.
2. modality: per-unit AUROC per beat channel (chest ECG / finger PPG / wrist PPG) in corpora recorded with more
   than one, same people and windows' calibration protocol.

    python scripts/analysis_extra.py --tag v1 --window 60 --index I_KSA [--out FILE]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.cardiac_index import metrics as M  # noqa: E402
from eval_suite import candidates, md_table  # noqa: E402

RUNS = Path("runs/benchmark")


def residualise(d: pd.DataFrame, s: np.ndarray, quad: bool = False) -> np.ndarray:
    """Within-unit OLS residual of s on (1, dHR, |dHR|), or with quad=True also dHR^2 (a non-linear adjustment)."""
    out = np.full(len(d), np.nan)
    hr = d.hrv_hr.to_numpy(dtype=float)
    for _, idx in d.groupby(M.KEYS).indices.items():
        X = np.c_[np.ones(len(idx)), hr[idx], np.abs(hr[idx])]
        if quad:
            X = np.c_[X, hr[idx] ** 2]
        y = s[idx]
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        if ok.sum() < 6:
            continue
        beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        out[idx[ok]] = y[ok] - X[ok] @ beta
    return out


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--index", default="I_KSA")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    conds = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
    beyond, modal = [], []
    for f in sorted((RUNS / a.tag / f"W{a.window}").glob("*.parquet")):
        cfg = conds[f.stem]
        if not cfg.get("primary"):
            continue
        con = cfg["primary"][0]
        df = pd.read_parquet(f)
        for col in ("rg4_dist", "rg4_level", "rg4_logdet"):
            if col not in df:
                df[col] = np.nan
        chans = list(dict.fromkeys(df.channel))
        for j, ch in enumerate(chans):
            z = M.standardise(df[df.channel == ch]).reset_index(drop=True)
            d = pd.concat([z[z.role == "rest"].assign(y=0), z[(z.role == "cond") & (z.construct == con)].assign(y=1)]
                          ).reset_index(drop=True)
            if d.y.nunique() < 2:
                continue
            cs = candidates(d)
            auc = lambda s: float(np.nanmean(M.unit_aucs(d, np.asarray(s, float))))  # noqa: E731
            if j == 0 and not cfg.get("no_rest"):
                beyond.append({"corpus": f.stem, "construct": con, "index": auc(cs[a.index]),
                               "index_resid_HR": auc(residualise(d, cs[a.index])),
                               "H_dep4": auc(cs["H_dep4"]), "H_dep4_resid_HR": auc(residualise(d, cs["H_dep4"]))})
            if len(chans) > 1:
                modal.append({"corpus": f.stem, "construct": con, "channel": ch,
                              "modality": df[df.channel == ch].modality.iloc[0], "site": df[df.channel == ch].site.iloc[0],
                              "units": d.unit.nunique(), a.index: auc(cs[a.index]), "H_HR": auc(cs["H_HR"]),
                              "H_absHR": auc(cs["H_absHR"]), "H_dep4": auc(cs["H_dep4"])})
    b, m = pd.DataFrame(beyond), pd.DataFrame(modal)
    lines = [f"# Extra analyses — {a.index}, tag {a.tag}, W = {a.window} s", "",
             "## Information beyond heart rate (per-unit AUROC of the residual after regressing on dHR, |dHR|)", "",
             md_table(b), ""]
    for con, g in b.groupby("construct"):
        lines.append(f"- {con}: index {g['index'].mean():.3f} -> residual {g.index_resid_HR.mean():.3f}; "
                     f"H_dep4 {g.H_dep4.mean():.3f} -> residual {g.H_dep4_resid_HR.mean():.3f}")
    lines += ["", "## Modality (same corpora, several beat sources)", "", md_table(m) if len(m) else "none", ""]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
