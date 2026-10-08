"""Anticipation (pre-task preparation) vs rest: per-person AUROC for the index and HRV comparators.

    python scripts/anticipation.py [--tag stream] [--window 30] [--scale-mode global]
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

SHOW = ["I_KSA", "I_A", "I_KS", "H_HR", "H_absHR", "H_dep4", "H_HRV"]


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--scale-mode", default="global")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for c in X.CONDS:
        z = X.load_z(a.tag, a.window, c, scale_mode=a.scale_mode)
        if z is None or not (z.construct == "anticipation").any():
            continue
        full = X.all_cands(z)
        d = X.detection(z, "anticipation")
        if d.y.nunique() < 2:
            continue
        pos = z.index.get_indexer(d.index)
        r = {"corpus": c, "units": d.unit.nunique()}
        for k in SHOW:
            r[k] = float(np.nanmean(X.M.unit_aucs(d, np.asarray(full[k])[pos])))
        rows.append(r)
    t = pd.DataFrame(rows)
    txt = "\n".join([f"# Anticipation vs rest (tag {a.tag}, W {a.window}, {a.scale_mode} scale)\n", md_table(t),
                     "\nmean: " + ", ".join(f"{k} {t[k].mean():.3f}" for k in SHOW)])
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
