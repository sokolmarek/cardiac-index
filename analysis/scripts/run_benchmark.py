"""Score benchmark windows (index features + HRV comparators).

    TMPDIR=runs/tmp python scripts/run_benchmark.py --tag v1 --window 60 \
        [--calib-s 180] [--workers 4] [CORPUS ...]

Output: runs/benchmark/<tag>/W<window>/<corpus>.parquet
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one BLAS thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import benchmark as B  # noqa: E402

RUNS = Path("runs/benchmark")


def _job(corpus, participant, recs, chans, cfg, W, calib_s, eda_ch=None):
    warnings.simplefilter("ignore")
    rows = B.score_participant(corpus, recs, chans, cfg, W, calib_s, eda_ch)
    return [r | {"corpus": corpus, "participant": participant,
                 "unit": f"{participant}/{r['unit_session']}"} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--calib-s", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    conds = B.load_conditions()
    chans_cfg = yaml.safe_load((REPO / "configs/benchmark/beat_channels.yaml").read_text())
    out_dir = RUNS / a.tag / f"W{int(a.window)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for corpus in a.corpora or list(conds):
        cfg = conds[corpus]
        recs = sorted(p.parent.relative_to(B.STORE / corpus / "signals")
                      for p in (B.STORE / corpus / "signals").glob("*/*/*/recording.json"))
        units: dict[str, list[str]] = {}
        for r in recs:
            units.setdefault(r.parts[0], []).append(str(r))
        t0 = time.time()
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(_job, corpus, u, rs, chans_cfg[corpus], cfg, a.window, a.calib_s,
                              chans_cfg.get(f"{corpus}__eda")) for u, rs in units.items()]
            for f in as_completed(futs):
                try:
                    rows += f.result()
                except Exception as exc:
                    print(f"  {corpus}: unit failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        df = pd.DataFrame(rows)
        if len(df):
            df["level"] = pd.to_numeric(df["level"], errors="coerce")
            df.to_parquet(out_dir / f"{corpus}.parquet", index=False)
        n_units = df.unit.nunique() if len(df) else 0
        n_p = df.participant.nunique() if len(df) else 0
        print(f"{corpus}: {len(df)} windows, {n_units} units, {n_p}/{len(units)} participants, {time.time() - t0:.0f}s "
              f"roles {df.role.value_counts().to_dict() if len(df) else {}}", flush=True)


if __name__ == "__main__":
    main()
