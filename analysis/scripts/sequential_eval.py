"""Sequential detection benchmark: CUSUM / e-detector on time-rescaled residuals vs on raw standardised intervals.

Inputs: stream beat tables (runs/stream_beats). Per unit and fold (first channel):
    resid8  z = -Phi^-1(u8)   history-dependent IG residuals (whitened: iid N(0,1) under the resting model)
    resid0  z = -Phi^-1(u0)   renewal IG residuals (level/shape rescaled, serial dependence kept)
    raw     x = -(RR - mean_rest) / sd_rest   (the naive dHR detector, serially correlated)
Held-out rest spans give false alarms per hour (restart after each alarm); primary-construct spans give the first
alarm from onset (C = 0 at onset): detected within the span and delay.
Reports (a) false alarms at the nominal threshold h = log(ARL = 1 h of beats) + log(6 alternatives),
(b) detection and delay with each method's threshold set so that pooled held-out rest has 1 false alarm per hour.

    python scripts/sequential_eval.py [--out reports/benchmark/sequential.md]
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
from scipy.special import ndtri  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.cardiac_index import sequential as SQ  # noqa: E402
from xeval import CONDS, headline  # noqa: E402
from eval_suite import md_table  # noqa: E402

RUNS = Path("runs")
HS = np.round(np.geomspace(4.0, 600.0, 70), 2)
METHODS = ["resid8", "resid0", "raw"]


def _inputs(b: pd.DataFrame) -> dict:
    v = b.valid.to_numpy(bool)
    out = {}
    for p in (8, 0):
        u = b[f"u{p}"].to_numpy()
        out[f"resid{p}"] = np.where(v & np.isfinite(u), -ndtri(np.clip(u, 1e-9, 1 - 1e-9)), np.nan)
    out["raw"] = np.where(v, -(b.rr.to_numpy() - b.center.iloc[0]) / b.scale.iloc[0], np.nan)
    return out


def _unit(args):
    beats, spans, con = args
    warnings.simplefilter("ignore")
    rest = {m: np.zeros(len(HS), int) for m in METHODS}
    rest_h = 0.0
    tasks = []
    byrec = {rec: g.sort_values("t") for rec, g in beats.groupby("rec")}
    for sp in spans.itertuples():
        if sp.role not in ("rest", "cond") or (sp.role == "cond" and sp.construct != con):
            continue
        b = byrec.get(sp.rec)
        if b is None:
            continue
        b = b[(b.t >= sp.t0) & (b.t < sp.t1)]
        if len(b) < 30:
            continue
        X = _inputs(b)
        if sp.role == "rest":
            rest_h += (b.t.iloc[-1] - b.t.iloc[0]) / 3600
            for m in METHODS:
                rest[m] += SQ.alarm_counts(SQ.log_evalues(X[m]), HS)
        else:
            row = {"dur": sp.t1 - sp.t0}
            t = b.t.to_numpy() - sp.t0
            for m in METHODS:
                k = SQ.first_alarm(SQ.log_evalues(X[m]), HS)
                row[m] = np.where(k >= 0, t[np.maximum(k, 0)], np.nan)
            tasks.append(row)
    return rest, rest_h, tasks


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    per_corpus = {}
    for c, cfg in CONDS.items():
        f = RUNS / "stream_beats" / f"{c}.parquet"
        if not headline(c) or not f.exists():
            continue
        con = cfg["primary"][0]
        b = pd.read_parquet(f)
        s = pd.read_parquet(RUNS / "stream_beats" / f"{c}__spans.parquet")
        ch = b.channel.iloc[0]
        b, s = b[b.channel == ch], s[s.channel == ch]
        sg = {k: g for k, g in s.groupby(["unit", "fold"])}
        jobs = [(g, sg[k], con) for k, g in b.groupby(["unit", "fold"]) if k in sg]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_unit, jobs, chunksize=2))
        fa = {m: sum(r[0][m] for r in res) for m in METHODS}
        hours = sum(r[1] for r in res)
        tasks = [t for r in res for t in r[2]]
        per_corpus[c] = {"con": con, "fa": fa, "hours": hours, "tasks": tasks}
        print(f"{c}: rest {hours:.1f} h, {len(tasks)} task spans", flush=True)
    # (a) nominal threshold
    h_nom = np.log(3600 / 0.8) + np.log(len(SQ.ALTS))
    i_nom = int(np.argmin(np.abs(HS - h_nom)))
    # (b) matched: pooled FA/h = 1
    tot_h = sum(v["hours"] for v in per_corpus.values())
    i_match = {}
    for m in METHODS:
        rate = sum(v["fa"][m] for v in per_corpus.values()) / tot_h
        ok = np.flatnonzero(rate <= 1.0)
        i_match[m] = int(ok[0]) if len(ok) else len(HS) - 1
    rows = []
    for c, v in per_corpus.items():
        r = {"corpus": c, "construct": v["con"], "rest_h": v["hours"], "spans": len(v["tasks"])}
        for m in METHODS:
            r[f"FAnom_{m}"] = v["fa"][m][i_nom] / max(v["hours"], 1e-9)
        for m in METHODS:
            i = i_match[m]
            d = np.array([t[m][i] for t in v["tasks"]]) if v["tasks"] else np.array([])
            dur = np.array([t["dur"] for t in v["tasks"]]) if v["tasks"] else np.array([])
            r[f"det_{m}"] = float(np.mean(np.isfinite(d))) if len(d) else np.nan
            r[f"det60_{m}"] = float(np.mean(np.isfinite(d) & (d <= 60))) if len(d) else np.nan
            r[f"delay_{m}"] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
            r[f"FAm_{m}"] = v["fa"][m][i] / max(v["hours"], 1e-9)
        rows.append(r)
    t = pd.DataFrame(rows)
    L = ["# Sequential detection: CUSUM on time-rescaled residuals vs raw intervals\n",
         f"Nominal threshold h = {HS[i_nom]} (ARL >= 1 h of beats per alternative, 6 alternatives). "
         f"Matched thresholds (pooled held-out rest = 1 false alarm/h): " +
         ", ".join(f"{m} h={HS[i_match[m]]}" for m in METHODS) + ".\n",
         "## False alarms per hour of held-out rest at the nominal threshold\n",
         md_table(t[["corpus", "construct", "rest_h"] + [f"FAnom_{m}" for m in METHODS]]),
         "\n## Detection at matched false-alarm rate (1/h pooled)\n",
         md_table(t[["corpus", "construct", "spans"] + [f"det_{m}" for m in METHODS] + [f"det60_{m}" for m in METHODS]
                    + [f"delay_{m}" for m in METHODS] + [f"FAm_{m}" for m in METHODS]]),
         "\n" + md_table(t.groupby("construct")[[f"det_{m}" for m in METHODS] + [f"det60_{m}" for m in METHODS]
                                                  + [f"delay_{m}" for m in METHODS] + [f"FAnom_{m}" for m in METHODS]]
                         .mean().reset_index())]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
