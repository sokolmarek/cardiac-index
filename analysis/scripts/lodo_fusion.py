"""Leave-one-dataset-out selection of the closed-form fusion (equal-weight sum of <= k signed components).

For each held-out corpus, every subset (size 1..k) of the candidate components is scored by its mean per-unit
AUROC over the OTHER corpora (each corpus weighted equally); the best subset is then evaluated on the held-out
corpus. The same procedure is run on the HRV comparator pool, so both sides get identical selection freedom.

    python scripts/lodo_fusion.py --tag dev --window 30 --construct stress [--k 3] [--still]
"""
from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs/benchmark")
INDEX_POOL = ["pp0_z_loc", "pp0_z_med", "pp0_z_disp", "pp0_ks", "pp0_ks_signed", "pp8_ks", "pp8_ks_signed",
              "pp8_z_med", "pp8_z_disp", "pp8_nll", "rg4_dist", "rg4_level", "rg4_logdet",
              "pp0_rdist", "pp0_rlogdet", "pp0_rlevel", "pp8_rdist", "pp8_rlogdet", "pp8_rlevel"]
HRV_POOL = ["hrv_hr", "hrv_hr_med", "hrv_rmssd", "hrv_sdnn", "hrv_sd1_sd2", "hrv_sd2", "hrv_baevsky"]


def per_unit_auc(z: pd.DataFrame, cols: list[str]) -> float:
    s = z[cols].sum(axis=1, skipna=False).to_numpy(dtype=float) / np.sqrt(len(cols))
    return float(np.nanmean(M.unit_aucs(z, s)))


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--construct", default="stress")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--channel", default="primary", help="primary | all")
    a = ap.parse_args()
    conds = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
    data = {}
    for f in sorted((RUNS / a.tag / f"W{a.window}").glob("*.parquet")):
        if a.construct not in conds[f.stem].get("primary", []):
            continue
        df = pd.read_parquet(f)
        if a.channel == "primary":
            df = df[df.channel == df.channel.iloc[0]] if False else df[df.channel == _primary(df)]
        z = M.standardise(df)
        if a.still:
            z = z[M.still_mask(z)]
        neg = z[z.role == "rest"].assign(y=0)
        pos = z[(z.role == "cond") & (z.construct == a.construct)].assign(y=1)
        if len(neg) and len(pos):
            data[f.stem] = pd.concat([neg, pos])
    corpora = list(data)
    out = []
    for pool_name, pool in (("index", INDEX_POOL), ("hrv", HRV_POOL)):
        pool = [c for c in pool if all(c in data[k].columns for k in corpora)]
        subsets = [list(s) for k in range(1, a.k + 1) for s in itertools.combinations(pool, k)]
        table = np.array([[per_unit_auc(data[c], s) for c in corpora] for s in subsets])  # subsets x corpora
        for j, held in enumerate(corpora):
            train = np.delete(table, j, axis=1)
            best = int(np.nanargmax(np.nanmean(train, axis=1)))
            out.append({"pool": pool_name, "held_out": held, "subset": "+".join(subsets[best]),
                        "auc_train": np.nanmean(train[best]), "auc_test": table[best, j]})
    r = pd.DataFrame(out)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(r.groupby("pool").auc_test.agg(["mean", "median", "min"]).round(3).to_string())


def _primary(df: pd.DataFrame) -> str:
    chans = list(dict.fromkeys(df.channel))
    return chans[0]


if __name__ == "__main__":
    main()
