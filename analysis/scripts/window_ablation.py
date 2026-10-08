"""Window-length ablation on the stream tag: 5 / 10 / 15 / 30 / 60 s, per-person and pooled AUROC, person-scaled
("unit") and LODO-constant-scaled ("global") standardisation.

    python scripts/window_ablation.py [--tag stream] [--out reports/benchmark/window_ablation.md]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X  # noqa: E402
from eval_suite import md_table  # noqa: E402

CANDS = ["I_KSA", "I_PP", "I_RG", "I_KSAw1.5", "H_HR", "H_HRmed", "H_absHR", "H_dep4", "H_HRV"]


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--windows", type=int, nargs="+", default=[5, 10, 15, 30, 60])
    ap.add_argument("--out")
    a = ap.parse_args()
    L = [f"# Window-length ablation (tag {a.tag})\n",
         "Per-person AUROC (rest vs primary construct), mean over headline corpora; 'pooled' = AUROC over all "
         "persons' standardised windows. unit = person's own calibration spread; global = per-feature constants from "
         "the other corpora (LODO).\n"]
    per = []
    for mode in ("unit", "global"):
        for pooled in (False, True):
            X.POOLED = pooled
            X.M.SCALE_MODE = mode
            rows = []
            for W in a.windows:
                t = X.evaluate(a.tag, W, CANDS)
                if mode == "global" and not pooled:
                    per.append(t.assign(W=W))
                s = X.summary(t).reset_index()
                rows.append(s.assign(W=W))
            r = pd.concat(rows)
            r = r[["construct", "W", "n"] + CANDS].sort_values(["construct", "W"])
            L += [f"\n## {mode} scale, {'pooled' if pooled else 'per-person'} AUROC\n", md_table(r)]
    X.POOLED = False
    p = pd.concat(per)
    L += ["\n## Per corpus (global scale, per-person AUROC): I_KSA vs H_HR / H_dep4 by window\n",
          md_table(p.pivot_table(index=["corpus", "construct"], columns="W", values="I_KSA").reset_index()
                   .rename(columns=lambda c: f"I_KSA W{c}" if isinstance(c, int) else c)),
          "\n" + md_table(p.pivot_table(index=["corpus", "construct"], columns="W", values="H_HR").reset_index()
                          .rename(columns=lambda c: f"H_HR W{c}" if isinstance(c, int) else c))]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
