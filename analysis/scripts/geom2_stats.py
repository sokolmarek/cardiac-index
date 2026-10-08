"""Iteration 4 geometry: paired bootstrap of candidate - I_KSA (corpora fixed and resampled), per construct.

    python scripts/geom2_stats.py --window 60 [--out FILE]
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
import stats_ci as SC  # noqa: E402
import xeval as X  # noqa: E402
from eval_suite import md_table  # noqa: E402

NEW = ["I_KSA+tkr", "I_KSA+tkm", "I_KSA[t4_mah]", "I_KSA[tm_dist]", "I_KSA[tk_rdist]"]
REF = ["I_KSA", "H_HR", "H_absHR"]


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out")
    a = ap.parse_args()
    X.M.SCALE_MODE = "global"
    p = SC.person_aucs("geom2", a.window, scores=REF + NEW)
    rows = []
    for con, g in p.groupby("construct"):
        for fixed in (True, False):
            pt, dr = SC.hier_boot(g, REF + NEW, B=2000, fixed_corpora=fixed)
            for j, s in enumerate(NEW):
                for i, r in enumerate(REF):
                    d = dr[:, len(REF) + j] - dr[:, i]
                    rows.append({"construct": con, "corpora": "fixed" if fixed else "resampled", "candidate": s,
                                 "vs": r, "cand": pt[len(REF) + j], "diff": pt[len(REF) + j] - pt[i],
                                 "lo": np.quantile(d, 0.025), "hi": np.quantile(d, 0.975),
                                 "P(diff<=0)": float(np.mean(d <= 0))})
    t = pd.DataFrame(rows)
    txt = f"# Iteration 4 geometry, W = {a.window} s: paired hierarchical bootstrap (B = 2000)\n\n" + md_table(t)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
