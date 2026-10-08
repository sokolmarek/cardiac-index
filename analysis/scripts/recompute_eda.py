"""Recompute eda_level / eda_scr on already-scored windows (after an EDA-only fix), in place per tag/window.

    python scripts/recompute_eda.py --tag final --workers 4
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import benchmark as B  # noqa: E402

RUNS = Path("runs/benchmark")


def job(corpus, rec, ch, windows):
    warnings.simplefilter("ignore")
    eda = B.load_eda(corpus, rec, ch)
    return [(i,) + B._eda_window(eda, t0, t0 + W) for i, t0, W in windows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / "configs/benchmark/beat_channels.yaml").read_text())
    for wdir in sorted((RUNS / a.tag).glob("W*")):
        W = float(wdir.name[1:])
        for f in sorted(wdir.glob("*.parquet")):
            ch = cfg.get(f"{f.stem}__eda")
            if not ch:
                continue
            df = pd.read_parquet(f)
            tasks = [(f.stem, rec, ch, [(i, t0, W) for i, t0 in zip(g.index, g.t0)]) for rec, g in df.groupby("rec")]
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(job, *zip(*tasks)))
            vals = pd.DataFrame([r for rr in res for r in rr], columns=["i", "eda_level", "eda_scr"]).set_index("i")
            df["eda_level"] = vals.eda_level.reindex(df.index)
            df["eda_scr"] = vals.eda_scr.reindex(df.index)
            df.to_parquet(f, index=False)
            print(f"{wdir.name} {f.stem}: {df.eda_level.notna().mean():.2f} with EDA", flush=True)


if __name__ == "__main__":
    main()
