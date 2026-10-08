"""Summarise scored windows: per corpus x channel x construct, AUROC / grading for chosen features.

    python scripts/report_benchmark.py --tag dev --window 60 [--construct stress] [--feats a,b,...]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs/benchmark")
DEFAULT = ["hrv_hr", "hrv_rmssd", "hrv_sdnn", "hrv_baevsky", "hrv_composite",
           "pp0_ks", "pp0_z_loc", "pp8_ks", "pp8_ks_signed", "rg4_dist", "rg4_level", "rg4_logdet",
           "idx_unsigned", "idx_signed", "idx_full"]


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--construct", default=None)
    ap.add_argument("--metric", default="auc_subj")
    ap.add_argument("--feats", default=",".join(DEFAULT))
    ap.add_argument("--all-channels", action="store_true")
    ap.add_argument("--still", action="store_true", help="only windows as still as calibration and <=10%% artefacts")
    a = ap.parse_args()
    conds = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
    feats = a.feats.split(",")
    rows = []
    for f in sorted((RUNS / a.tag / f"W{a.window}").glob("*.parquet")):
        corpus = f.stem
        df = pd.read_parquet(f)
        z = M.add_composites(M.standardise(df))
        if a.still:
            z = z[M.still_mask(z)]
        constructs = [a.construct] if a.construct else conds[corpus].get("primary", [])
        chans = df.channel.unique() if a.all_channels else df.channel.unique()[:1]
        for con in constructs:
            for ch in chans:
                g = z[z.channel == ch]
                if not ((g.role == "cond") & (g.construct == con)).any() or not (g.role == "rest").any():
                    continue
                r = M.evaluate(g, con, feats)
                rows.append({"corpus": corpus, "channel": ch, "construct": con, "units": int(r.n_units.iloc[0])}
                            | r[a.metric].round(3).to_dict())
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for con, g in t.groupby("construct"):
        print(f"\n### {con}  ({a.metric}, W={a.window}s)")
        print(g.drop(columns="construct").to_string(index=False))
        print("mean:", g[feats].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
