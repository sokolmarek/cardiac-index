"""Extract beat series (beats_v2) for the benchmark corpora.

    TMPDIR=runs/tmp python scripts/extract_beats.py [CORPUS ...] [--workers 4]

Writes data/derived/beats_v2/<corpus>/<p>/<s>/<r>/<channel>.parquet (columns t, run_id) plus a per-corpus
_runs.parquet and _manifest.parquet (one row per recording x channel). Resumable: existing outputs are skipped.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one BLAS thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import beats  # noqa: E402
from src.data import tier_s  # noqa: E402

STORE = REPO / "data/processed"
OUT = REPO / "data/derived" / beats.BEATS_VERSION


def job(corpus: str, rec_dir: str, chans: list[dict]) -> list[dict]:
    rec_dir = Path(rec_dir)
    rel = rec_dir.relative_to(STORE / corpus / "signals")
    out_dir = OUT / corpus / rel
    todo = [c for c in chans if not (out_dir / f"{c['ch']}.parquet").exists()]
    if not todo:
        return []
    rows = []
    try:
        rec = tier_s.read_recording(rec_dir)
    except Exception as exc:
        return [{"corpus": corpus, "rec": str(rel), "ch": c["ch"], "status": f"read_error:{type(exc).__name__}"} for c in todo]
    have = {r.channel_id for r in rec.channels}
    for c in todo:
        row = {"corpus": corpus, "rec": str(rel), "ch": c["ch"], "modality": c["modality"], "site": c["site"]}
        if c["ch"] not in have:
            rows.append(row | {"status": "absent"})
            continue
        t0 = time.time()
        try:
            b = beats.extract(rec, c["ch"], c["modality"])
        except Exception as exc:
            rows.append(row | {"status": f"error:{type(exc).__name__}:{str(exc)[:120]}"})
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f".{c['ch']}.parquet.tmp"
        pd.DataFrame({"t": b.t, "run_id": b.run_id}).to_parquet(tmp, index=False)
        tmp.replace(out_dir / f"{c['ch']}.parquet")
        pd.DataFrame(b.runs, columns=["t0", "t1"]).to_parquet(out_dir / f"{c['ch']}.runs.parquet", index=False)
        rr = np.diff(b.t)[np.diff(b.run_id) == 0] if len(b.t) > 1 else np.empty(0)
        dur = float(sum(t1 - t0 for t0, t1 in b.runs))
        rows.append(row | {"status": "ok", "n_beats": int(len(b.t)), "n_runs": len(b.runs), "covered_s": dur,
                           "fs_detect": b.fs_detect, "rr_median": float(np.median(rr)) if len(rr) else np.nan,
                           "frac_rr_plausible": float(np.mean((rr > 0.3) & (rr < 2.0))) if len(rr) else np.nan,
                           "sec": round(time.time() - t0, 2)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / "configs/benchmark/beat_channels.yaml").read_text())
    corpora = a.corpora or [k for k in cfg if "__" not in k]
    for corpus in corpora:
        recs = sorted(p.parent for p in (STORE / corpus / "signals").glob("*/*/*/recording.json"))
        t0 = time.time()
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job, corpus, str(r), cfg[corpus]) for r in recs]
            for f in as_completed(futs):
                try:
                    rows += f.result()
                except Exception:
                    traceback.print_exc()
        man = OUT / corpus / "_manifest.parquet"
        df = pd.DataFrame(rows)
        if man.exists():
            df = pd.concat([pd.read_parquet(man), df]).drop_duplicates(["rec", "ch"], keep="last")
        if len(df):
            man.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(man, index=False)
            ok = df[df.status == "ok"]
            print(f"{corpus}: {len(recs)} recs, {len(ok)} ok / {len(df)} rows, "
                  f"{time.time() - t0:.0f}s; status {df.status.value_counts().to_dict()}; "
                  f"plausible RR {ok.frac_rr_plausible.median() if len(ok) else float('nan'):.3f}", flush=True)
        else:
            print(f"{corpus}: nothing to do", flush=True)


if __name__ == "__main__":
    main()
