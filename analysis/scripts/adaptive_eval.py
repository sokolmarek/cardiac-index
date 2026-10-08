"""Sequential detection with a two-timescale adaptive reference (src/cardiac_index/adaptive.py) vs the frozen one.

1. Empirical Bayes: for every headline corpus, the local-level log-likelihood of held-out rest residuals on a grid of
   (q, p0); each corpus gets the (q, p0) maximising the summed likelihood of the OTHER corpora (LODO).
2. The filter runs continuously over every recording (first channel, all folds), as it would on a device.
3. Same protocol as scripts/sequential_eval.py: held-out rest spans -> false alarms/h (CUSUM restarted at span start
   and after each alarm); primary-construct spans -> first alarm from onset (C = 0 at onset). Thresholds: nominal
   (ARL 1 h of beats x 6 alternatives) and matched (pooled rest = 1 false alarm/h).
Methods: resid8 (frozen reference = sequential.md), KL (adaptive, never frozen), KLg (adaptive, frozen while the
internal evidence exceeds a Bayes factor of 20, released after 15 min).

    python scripts/adaptive_eval.py [--out reports/benchmark/adaptive_sequential.md]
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
from src.cardiac_index import adaptive as AD, sequential as SQ  # noqa: E402
from xeval import CONDS, headline  # noqa: E402
from eval_suite import md_table  # noqa: E402

RUNS = Path("runs")
HS = np.round(np.geomspace(4.0, 600.0, 70), 2)
QS = np.r_[0.0, np.geomspace(1e-6, 1e-1, 16)]          # level diffusion per second (residual SD units^2 / s)
P0S = np.array([0.0, 0.01, 0.03, 0.1, 0.3])             # initial offset variance at span start
METHODS = ["resid8", "KL", "KLg"]
GATE = np.log(20.0)


def _z(b):
    u = b.u8.to_numpy()
    return np.where(b.valid.to_numpy(bool) & np.isfinite(u), -ndtri(np.clip(u, 1e-9, 1 - 1e-9)), np.nan)


def loglik_grid(z, t):
    """Vectorised local-level log-likelihood over the (q, p0) grid for one span (s = 1)."""
    Q, P0 = np.meshgrid(QS, P0S, indexing="ij")
    Q, P = Q.ravel(), P0.ravel().copy()
    mu = np.zeros_like(P)
    ll = np.zeros_like(P)
    tp = t[0]
    for k in range(len(z)):
        dt = max(t[k] - tp, 0.0)
        tp = t[k]
        if not np.isfinite(z[k]):
            continue
        P += Q * dt
        S = P + 1.0
        e = z[k] - mu
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        K = P / S
        mu += K * e
        P *= 1 - K
    return ll


def _grid_unit(args):
    beats, spans = args
    warnings.simplefilter("ignore")
    tot = np.zeros(len(QS) * len(P0S))
    byrec = {rec: g.sort_values("t") for rec, g in beats.groupby("rec")}
    for sp in spans[spans.role == "rest"].itertuples():
        b = byrec.get(sp.rec)
        if b is None:
            continue
        b = b[(b.t >= sp.t0) & (b.t < sp.t1)]
        if len(b) >= 30:
            tot += loglik_grid(_z(b), b.t.to_numpy())
    return tot


def _eval_unit(args):
    beats, spans, con, q, p0, gate = args
    warnings.simplefilter("ignore")
    rest = {m: np.zeros(len(HS), int) for m in METHODS}
    rest_h = 0.0
    tasks = []
    for rec, b in beats.groupby("rec"):
        b = b.sort_values("t")
        t = b.t.to_numpy()
        z = _z(b)
        streams = {"resid8": z, "KL": AD.filter_residuals(z, t, q, p0, gate=None),
                   "KLg": AD.filter_residuals(z, t, q, p0, gate=gate)}
        for sp in spans[spans.rec == rec].itertuples():
            if sp.role not in ("rest", "cond") or (sp.role == "cond" and sp.construct != con):
                continue
            sel = (t >= sp.t0) & (t < sp.t1)
            if sel.sum() < 30:
                continue
            ts = t[sel]
            if sp.role == "rest":
                rest_h += (ts[-1] - ts[0]) / 3600
                for m in METHODS:
                    rest[m] += SQ.alarm_counts(SQ.log_evalues(streams[m][sel]), HS)
            else:
                row = {"dur": sp.t1 - sp.t0}
                for m in METHODS:
                    k = SQ.first_alarm(SQ.log_evalues(streams[m][sel]), HS)
                    row[m] = np.where(k >= 0, ts[np.maximum(k, 0)] - sp.t0, np.nan)
                tasks.append(row)
    return rest, rest_h, tasks


def _load(c):
    b = pd.read_parquet(RUNS / "stream_beats" / f"{c}.parquet")
    s = pd.read_parquet(RUNS / "stream_beats" / f"{c}__spans.parquet")
    ch = b.channel.iloc[0]
    b, s = b[b.channel == ch], s[s.channel == ch]
    sg = {k: g for k, g in s.groupby(["unit", "fold"])}
    return [(g, sg[k]) for k, g in b.groupby(["unit", "fold"]) if k in sg]


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--qmult", type=float, default=1.0, help="multiply the empirical-Bayes q (slower tracker < 1)")
    ap.add_argument("--gate", type=float, default=20.0, help="Bayes-factor gate for freezing the reference")
    a = ap.parse_args()
    global GATE
    GATE = np.log(a.gate)
    corpora = [c for c in CONDS if headline(c) and (RUNS / "stream_beats" / f"{c}.parquet").exists()]
    grids = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for c in corpora:
            grids[c] = sum(ex.map(_grid_unit, _load(c), chunksize=2))
            print(f"grid {c}", flush=True)
    params = {}
    for c in corpora:
        g = sum(v for o, v in grids.items() if o != c)
        i = int(np.argmax(g))
        params[c] = (a.qmult * float(np.repeat(QS, len(P0S))[i]), float(np.tile(P0S, len(QS))[i]))
    per_corpus = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for c in corpora:
            con = CONDS[c]["primary"][0]
            q, p0 = params[c]
            res = list(ex.map(_eval_unit, [(b, s, con, q, p0, GATE) for b, s in _load(c)], chunksize=2))
            per_corpus[c] = {"con": con, "fa": {m: sum(r[0][m] for r in res) for m in METHODS},
                             "hours": sum(r[1] for r in res), "tasks": [t for r in res for t in r[2]]}
            print(f"eval {c}: q={q:.2g} p0={p0}", flush=True)
    h_nom = np.log(3600 / 0.8) + np.log(len(SQ.ALTS))
    i_nom = int(np.argmin(np.abs(HS - h_nom)))
    tot_h = sum(v["hours"] for v in per_corpus.values())
    i_match = {}
    for m in METHODS:
        rate = sum(v["fa"][m] for v in per_corpus.values()) / tot_h
        ok = np.flatnonzero(rate <= 1.0)
        i_match[m] = int(ok[0]) if len(ok) else len(HS) - 1
    rows = []
    for c, v in per_corpus.items():
        r = {"corpus": c, "construct": v["con"], "q": params[c][0], "p0": params[c][1], "rest_h": v["hours"],
             "spans": len(v["tasks"])}
        for m in METHODS:
            r[f"FAnom_{m}"] = v["fa"][m][i_nom] / max(v["hours"], 1e-9)
        for m in METHODS:
            i = i_match[m]
            d = np.array([t[m][i] for t in v["tasks"]]) if v["tasks"] else np.array([])
            r[f"det_{m}"] = float(np.mean(np.isfinite(d))) if len(d) else np.nan
            r[f"det60_{m}"] = float(np.mean(np.isfinite(d) & (d <= 60))) if len(d) else np.nan
            r[f"delay_{m}"] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    cols = [f"FAnom_{m}" for m in METHODS] + [f"det_{m}" for m in METHODS] + [f"det60_{m}" for m in METHODS] + \
        [f"delay_{m}" for m in METHODS]
    L = [f"# Sequential detection with a two-timescale adaptive reference (q x {a.qmult}, gate BF {a.gate})\n",
         f"Nominal h = {HS[i_nom]}; matched (pooled rest 1 FA/h): " +
         ", ".join(f"{m} h={HS[i_match[m]]}" for m in METHODS) + ".\n",
         md_table(t), "\n## Means by construct\n", md_table(t.groupby("construct")[cols].mean().reset_index())]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
