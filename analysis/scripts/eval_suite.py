"""Evaluation suite: pre-declared candidate indices vs HRV comparators, per corpus and leave-one-dataset-out.

Candidates are fixed formulas on standardised components (metrics.standardise; arousal-positive directions):
    I_A  pp8_rlevel                         point-process residual level (signed arousal)
    I_D  pp8_rdist                          residual Riemannian departure (unsigned)
    I_AD pp8_rlevel + pp8_rdist             arousal + departure
    I_KS pp0_ks + rg4_dist                  the proposal read literally: KS misfit + AIRM distance (unsigned)
    I_KSs pp0_ks_signed + rg4_level         signed version of the proposal
    I_Dv pp8_rdist - max(0, -pp8_rlevel)    departure, discounting strong deceleration (vagal guard)
    I_KSA pp0_ks + rg4_dist + pp8_rlevel    unsigned proposal + signed level
    v2 variants: I_ADA / I_CVA (Anderson-Darling / Cramer-von Mises instead of KS), I_KS8A / I_AD8A (m = 8)
    EDA complement (never in the cardiac LODO pools): E_EDA, I_KSA_E, H_HR_E, H_absHR_E
    ablations: I_PP (pp0_ks + pp8_rlevel), I_RG (rg4_dist + rg4_level), I_KSonly, I_RGdist
Comparators: H_HR (dHR), H_HRmed, H_HRV (dHR + dRMSSD composite), H_BAE (Baevsky), H_SD2; unsigned HRV departures
H_absHR |dHR|, H_dep2 ||(dHR, dRMSSD)||, H_dep4 ||(dHR, dRMSSD, dSDNN, dSD1/SD2)|| (all in calibration z units).
Sums are divided by sqrt(k) (unit-variance under independence).

Per corpus: detection AUROC (per-unit mean) for its primary construct, grading Spearman, and specificity AUROCs
(recovery / breathing / physical / emotion windows vs rest; for rest-like states lower is better).
LODO: for each headline corpus the candidate with the best mean detection AUROC over the OTHER headline corpora
(same construct pooled across stress and load) is evaluated on the held-out corpus.

    python scripts/eval_suite.py --tag v1 --window 60 [--still] [--out reports/benchmark/<name>.md]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs/benchmark")
ABLATIONS = {"I_PP", "I_RG", "I_KSonly", "I_RGdist", "I_KSA_E", "E_EDA", "H_HR_E", "H_absHR_E"}


def candidates(z: pd.DataFrame) -> dict[str, np.ndarray]:
    g = lambda c: z[c].to_numpy(dtype=float) if c in z else np.full(len(z), np.nan)  # noqa: E731
    r2 = np.sqrt(2)
    return {
        "I_A": g("pp8_rlevel"),
        "I_D": g("pp8_rdist"),
        "I_AD": (g("pp8_rlevel") + g("pp8_rdist")) / r2,
        "I_KS": (g("pp0_ks") + g("rg4_dist")) / r2,
        "I_KSs": (g("pp0_ks_signed") + g("rg4_level")) / r2,
        "I_Dv": g("pp8_rdist") - np.maximum(0, -g("pp8_rlevel")),
        "H_HR": g("hrv_hr"),
        "H_HRmed": g("hrv_hr_med"),
        "H_HRV": (g("hrv_hr") + g("hrv_rmssd")) / r2,
        "H_BAE": g("hrv_baevsky"),
        "H_SD2": g("hrv_sd2"),
        # unsigned HRV departures: the fair comparators for an unsigned misfit
        "H_absHR": np.abs(g("hrv_hr")),
        "H_dep2": np.sqrt(g("hrv_hr") ** 2 + g("hrv_rmssd") ** 2),
        "H_dep4": np.sqrt(g("hrv_hr") ** 2 + g("hrv_rmssd") ** 2 + g("hrv_sdnn") ** 2 + g("hrv_sd1_sd2") ** 2),
        # index combinations: unsigned departure + signed level
        "I_KSA": (g("pp0_ks") + g("rg4_dist") + g("pp8_rlevel")) / np.sqrt(3),
        # v2 variants (declared before the v2 scores were seen): whole-distribution misfits, longer embedding
        "I_ADA": (g("pp0_ad") + g("rg4_dist") + g("pp8_rlevel")) / np.sqrt(3),
        "I_CVA": (g("pp0_cvm") + g("rg4_dist") + g("pp8_rlevel")) / np.sqrt(3),
        "I_KS8A": (g("pp0_ks") + g("rg8_dist") + g("pp8_rlevel")) / np.sqrt(3),
        "I_AD8A": (g("pp0_ad") + g("rg8_dist") + g("pp8_rlevel")) / np.sqrt(3),
        # optional EDA complement (tonic level + SCR rate, standardised like everything else); HRV gets the same
        "E_EDA": (g("eda_level") + g("eda_scr")) / r2,
        "I_KSA_E": (g("pp0_ks") + g("rg4_dist") + g("pp8_rlevel") + g("eda_level") + g("eda_scr")) / np.sqrt(5),
        "H_HR_E": (g("hrv_hr") + g("eda_level") + g("eda_scr")) / np.sqrt(3),
        "H_absHR_E": (np.abs(g("hrv_hr")) + g("eda_level") + g("eda_scr")) / np.sqrt(3),
        # ablations of I_KSA
        "I_PP": (g("pp0_ks") + g("pp8_rlevel")) / r2,          # point-process channel only
        "I_RG": (g("rg4_dist") + g("rg4_level")) / r2,         # Riemannian channel only
        "I_KSonly": g("pp0_ks"),
        "I_RGdist": g("rg4_dist"),
    }


def unit_auc(d: pd.DataFrame, s: np.ndarray) -> float:
    return float(np.nanmean(M.unit_aucs(d, s)))


def grade_rho(d: pd.DataFrame, s: np.ndarray) -> float:
    d = d.assign(_s=s, _lv=np.where(d.y == 0, 0.0, d.level.to_numpy(dtype=float)))
    rhos = []
    for _, g in d.groupby(M.KEYS):
        ok = np.isfinite(g._lv) & np.isfinite(g._s)
        if ok.sum() > 5 and g._lv[ok].nunique() > 2:
            rhos.append(stats.spearmanr(g._lv[ok], g._s[ok])[0])
    return float(np.nanmean(rhos)) if rhos else np.nan


def md_table(t: pd.DataFrame) -> str:
    cell = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "|".join("---" for _ in t.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(cell(v) for v in r) + " |" for r in t.itertuples(index=False)])


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--all-channels", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    conds = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
    det, spec, grade = [], [], []
    names = None
    for f in sorted((RUNS / a.tag / f"W{a.window}").glob("*.parquet")):
        corpus = f.stem
        cfg = conds.get(corpus, {})
        df = pd.read_parquet(f)
        chans = list(dict.fromkeys(df.channel)) if a.all_channels else list(dict.fromkeys(df.channel))[:1]
        for ch in chans:
            z = M.standardise(df[df.channel == ch])
            if a.still:
                z = z[M.still_mask(z)]
            rest = z[z.role == "rest"].assign(y=0)
            if rest.empty:
                continue
            for con in sorted(set(z.construct) - {"rest"}):
                pos = z[(z.role == "cond") & (z.construct == con)].assign(y=1)
                if pos.empty:
                    continue
                d = pd.concat([rest, pos])
                cs = candidates(d)
                names = list(cs)
                row = {"corpus": corpus, "channel": ch, "modality": df[df.channel == ch].modality.iloc[0],
                       "construct": con, "units": d.unit.nunique(),
                       "headline": con in cfg.get("primary", []) and not cfg.get("no_rest", False)
                       and not cfg.get("short_baseline", False)}
                aucs = {k: unit_auc(d, v) for k, v in cs.items()}
                if con in ("stress", "load"):
                    det.append(row | aucs)
                    if d.level.notna().any():
                        grade.append(row | {k: grade_rho(d, v) for k, v in cs.items()})
                else:
                    spec.append(row | aucs)
    det, spec, grade = pd.DataFrame(det), pd.DataFrame(spec), pd.DataFrame(grade)
    lines = [f"# Evaluation suite — tag {a.tag}, W = {a.window} s{' (still windows)' if a.still else ''}", ""]
    fmt = md_table
    for con in ("stress", "load"):
        t = det[det.construct == con]
        if t.empty:
            continue
        lines += [f"## Detection AUROC (per-unit mean): {con}", "", fmt(t.drop(columns=["construct"])), ""]
        h = t[t.headline]
        lines += [f"Headline mean ({len(h)} corpora): " + ", ".join(f"{k} {h[k].mean():.3f}" for k in names), ""]
    # LODO over headline corpora of both constructs
    h = det[det.headline].reset_index(drop=True)
    lodo = []
    for i, r in h.iterrows():
        others = h.drop(index=i)
        pick_i = max((k for k in names if k.startswith("I_") and k not in ABLATIONS), key=lambda k: others[k].mean())
        pick_h = max((k for k in names if k.startswith("H_") and k not in ABLATIONS), key=lambda k: others[k].mean())
        lodo.append({"corpus": r.corpus, "construct": r.construct, "index_pick": pick_i, "index_auc": r[pick_i],
                     "hrv_pick": pick_h, "hrv_auc": r[pick_h]})
    lodo = pd.DataFrame(lodo)
    lines += ["## Leave-one-dataset-out (candidate chosen on the other headline corpora)", "", fmt(lodo), ""]
    for con in ("stress", "load"):
        t = lodo[lodo.construct == con]
        if len(t):
            wins = int((t.index_auc > t.hrv_auc).sum())
            lines.append(f"- {con}: index {t.index_auc.mean():.3f} (median {t.index_auc.median():.3f}) vs HRV "
                         f"{t.hrv_auc.mean():.3f} (median {t.hrv_auc.median():.3f}); index better on {wins}/{len(t)}")
    lines += ["", "## Grading (per-unit Spearman, rest = level 0)", "", fmt(grade.drop(columns=["headline"])) if len(grade) else "none", ""]
    lines += ["## Specificity (AUROC of non-target states vs rest; for recovery/breathing lower = more specific)", "",
              fmt(spec.drop(columns=["headline"])) if len(spec) else "none", ""]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
