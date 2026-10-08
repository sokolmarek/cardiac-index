"""Test-retest reliability of reactivity across sessions of the same person.

Reactivity of a session (calibration unit) = median score over its primary-construct windows minus median over its
held-out rest windows (both in calibration units; folds averaged). For participants with >= 2 sessions, ICC(2,1)
(two-way random, absolute agreement, Shrout & Fleiss) on the first two sessions and ICC(3,1) (consistency), per
corpus, for the index and the HRV comparators.

    python scripts/reliability.py --tag stream --window 30 [--scale-mode global] [--out FILE]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X  # noqa: E402
from eval_suite import md_table  # noqa: E402

SCORES = ["I_KSA", "I_PP", "I_RG", "H_HR", "H_absHR", "H_dep4", "H_HRV"]


def icc(Y: np.ndarray) -> tuple[float, float]:
    """Y: n subjects x k sessions. Returns (ICC(2,1), ICC(3,1))."""
    n, k = Y.shape
    gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(0) - gm) ** 2).sum()
    sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc2 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc3 = (msr - mse) / (msr + (k - 1) * mse)
    return float(icc2), float(icc3)


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--scale-mode", default="global")
    ap.add_argument("--out")
    a = ap.parse_args()
    X.M.SCALE_MODE = a.scale_mode
    rows = []
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        z = X.load_z(a.tag, a.window, c)
        if z is None:
            continue
        con = cfg["primary"][0]
        cs = X.all_cands(z)
        z = z.assign(**{k: cs[k] for k in SCORES})
        z = z[(z.role == "rest") | ((z.role == "cond") & (z.construct == con))]
        med = z.groupby(["participant", "unit", "fold", "role"])[SCORES].median()
        react = (med.xs("cond", level="role") - med.xs("rest", level="role")).groupby(["participant", "unit"]).mean()
        react = react.dropna()
        per = react.groupby(level="participant").size()
        multi = per[per >= 2].index
        if len(multi) < 5:
            continue
        r = {"corpus": c, "construct": con, "persons": len(multi)}
        for s in SCORES:
            Y = np.array([react.loc[p][s].to_numpy()[:2] for p in multi])
            r[f"{s}"] = icc(Y)[0]
        rows.append(r)
    t = pd.DataFrame(rows)
    txt = "\n".join([f"# Test-retest reliability of reactivity (ICC(2,1), first two sessions; tag {a.tag}, W {a.window}, "
                     f"{a.scale_mode} scale)\n", md_table(t) if len(t) else "no corpus with >= 5 multi-session persons"])
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
