"""TILES-2018 beat extraction for the chronic-load analysis (Iteration 8).

The OMsignal garment stores 15-s ECG snippets every 5 min during work shifts; the standard extractor drops runs shorter
than 20 s (beats.MIN_RUN_S), so this wrapper lowers the minimum run to 12 s and writes to its own directory
(data/derived/beats_tiles_v1/TILES-2018/...), leaving beats_v1 untouched.

    TMPDIR=runs/tmp python scripts/iter8_tiles_beats.py --workers 6
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import extract_beats as EB  # noqa: E402
from src.cardiac_index import beats  # noqa: E402

CORPUS = "TILES-2018"
CH = [{"ch": "om_ecg", "modality": "ecg", "site": "chest"}]
OUT = REPO / "data/derived/beats_tiles_v1"


def job(rec_dir: str) -> list[dict]:
    beats.MIN_RUN_S = 12.0
    EB.OUT = OUT
    return EB.job(CORPUS, rec_dir, CH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    recs = sorted(p.parent for p in (EB.STORE / CORPUS / "signals").glob("*/*/*/recording.json"))
    if a.limit:
        recs = recs[:a.limit]
    t0, rows = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, str(r)) for r in recs]
        for i, f in enumerate(as_completed(futs)):
            try:
                rows += f.result()
            except Exception:
                traceback.print_exc()
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(recs)} recordings, {time.time() - t0:.0f}s", flush=True)
    man = OUT / CORPUS / "_manifest.parquet"
    df = pd.DataFrame(rows)
    if man.exists():
        df = pd.concat([pd.read_parquet(man), df]).drop_duplicates(["rec", "ch"], keep="last")
    if len(df):
        man.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(man, index=False)
        ok = df[df.status == "ok"]
        print(f"{len(recs)} recs, {len(ok)} ok / {len(df)}; status {df.status.value_counts().to_dict()}; "
              f"median beats {ok.n_beats.median() if len(ok) else 0}; plausible RR {ok.frac_rr_plausible.median():.3f}",
              flush=True)


if __name__ == "__main__":
    main()
