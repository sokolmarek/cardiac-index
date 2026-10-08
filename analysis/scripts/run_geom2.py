"""Geometry coordinates of iteration 4 (src/cardiac_index/geom2.py) on the stored stream beat tables.

    TMPDIR=runs/tmp nice -n 15 python scripts/run_geom2.py \
        --windows 10 30 60 [--workers 4] [CORPUS ...]

Output: RUNS/geom2/W<W>/<corpus>.parquet with keys (unit, channel, fold, rec, t0, role, name) and coordinates
t4_* (m = 4 tangent vector), tm_* (spaced-lag tangent vector), tk_* (Toeplitz-Kahler coordinates minus reference).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import geom2 as G  # noqa: E402

RUNS = Path("runs")
KEYS = ["unit", "channel", "fold"]


def _job(args):
    key, b, s, Ws = args
    warnings.simplefilter("ignore")
    out = {}
    for W in Ws:
        rows = G.geom_rows(b, s, W)
        out[W] = pd.DataFrame(rows).assign(**dict(zip(KEYS, key))) if rows else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*")
    ap.add_argument("--windows", nargs="+", type=int, default=[10, 30, 60])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    bdir = RUNS / "stream_beats"
    corpora = a.corpora or sorted(f.stem for f in bdir.glob("*.parquet") if "__" not in f.stem)
    for c in corpora:
        t = time.time()
        b = pd.read_parquet(bdir / f"{c}.parquet")
        s = pd.read_parquet(bdir / f"{c}__spans.parquet")
        sg = {k: g for k, g in s.groupby(KEYS)}
        jobs = [(k, g, sg[k], a.windows) for k, g in b.groupby(KEYS) if k in sg]
        res = {W: [] for W in a.windows}
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(_job, jobs, chunksize=2):
                for W, d in r.items():
                    if d is not None:
                        res[W].append(d)
        for W, ds in res.items():
            if ds:
                od = RUNS / "geom2" / f"W{W}"
                od.mkdir(parents=True, exist_ok=True)
                pd.concat(ds, ignore_index=True).to_parquet(od / f"{c}.parquet")
        print(f"{c}: {len(jobs)} unit-folds, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
