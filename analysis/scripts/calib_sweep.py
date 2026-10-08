"""Minimum resting baseline: per-unit AUROC vs calibration length (tags calib60/calib120/v1 (=180 s)/calib300).

    python scripts/calib_sweep.py [--out FILE]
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
TAGS = {60: "calib60", 120: "calib120", 180: "v1", 300: "calib300"}
SHOW = ["I_KSA", "I_A", "I_KS", "H_HR", "H_absHR", "H_dep4"]


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    conds = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
    rows = []
    corpora = sorted(p.stem for p in (RUNS / "calib60" / f"W{a.window}").glob("*.parquet"))
    for cs, tag in TAGS.items():
        for c in corpora:
            f = RUNS / tag / f"W{a.window}" / f"{c}.parquet"
            if not f.exists():
                continue
            df = pd.read_parquet(f)
            df = df[df.channel == list(dict.fromkeys(df.channel))[0]]
            con = conds[c]["primary"][0]
            z = M.standardise(df)
            d = pd.concat([z[z.role == "rest"].assign(y=0), z[(z.role == "cond") & (z.construct == con)].assign(y=1)])
            if d.y.nunique() < 2:
                continue
            cand = candidates(d)
            rows.append({"calib_s": cs, "corpus": c, "construct": con, "calib_used_med": float(d.calib_s_used.median())}
                        | {k: float(np.nanmean(M.unit_aucs(d, cand[k]))) for k in SHOW})
    r = pd.DataFrame(rows)
    # only corpora present at every calibration length
    full = r.groupby("corpus").calib_s.nunique()
    r = r[r.corpus.isin(full[full == len(TAGS)].index)]
    summ = r.groupby(["construct", "calib_s"])[SHOW + ["calib_used_med"]].mean().reset_index()
    text = "\n".join([f"# Baseline length sweep (W = {a.window} s)", "", md_table(summ), "", "## Per corpus", "",
                      md_table(r.sort_values(["corpus", "calib_s"]))])
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
