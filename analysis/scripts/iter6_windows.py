"""Iteration 6: window features of any length from the saved beat streams (no model refitting), plus
experimental label-free statistics.

The point-process models of every (unit, channel, fold) were fitted once by `run_stream.py` and every beat's
time-rescaled residual is stored in `stream_beats/<corpus>.parquet`. This script aggregates those beats into windows
of length W exactly as `stream.window_rows` does (same spans, steps, references and minimum counts) and adds the
iteration-6 candidate statistics:

- pp0_ks_pos:      one-sided Kolmogorov statistic sqrt(n) * D+ (beats earlier than the resting model predicts)
- pp0_ks_neg:      sqrt(n) * D- (beats later than predicted)
- rg4h_*:          Riemannian distance / level / logdet from a robust (Huber-winsorised) window covariance
- rg4s_dist:       shape-only AIRM distance between centred covariances (level removed)
- pp0_rq_*:        rescaled-interval quantile shifts (10th / 50th / 90th percentile of Phi^-1(u), times sqrt(n))
- rg2_*, rg3_*:     the Riemannian statistics with a 2- or 3-interval delay embedding (fewer parameters)

    TMPDIR=runs/tmp nice -n 10 python scripts/iter6_windows.py \
        --tag iter6 --windows 90 120 [--workers 8] [CORPUS ...]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtri  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import benchmark as B, riemann as R, stream as S  # noqa: E402

RUNS = Path("runs")
MS_EXTRA = (2, 3)
IDENT = ["corpus", "participant", "unit", "calib_borrowed", "channel", "modality", "site", "fold", "n_folds",
         "calib_s_used"]


def _winsor(X: np.ndarray, c: float = 2.5) -> np.ndarray:
    """Huber-type winsorisation of each coordinate at median +- c * 1.4826 MAD (window-internal, label-free)."""
    X = X[np.isfinite(X).all(1)]
    if len(X) < 2:
        return X
    med = np.median(X, 0)
    mad = 1.4826 * np.median(np.abs(X - med), 0) + 1e-9
    return np.clip(X, med - c * mad, med + c * mad)


def _shape(P: np.ndarray) -> np.ndarray:
    m = P.shape[0] - 1
    mu = P[:m, m]
    return P[:m, :m] - np.outer(mu, mu)


def _extra(rs: S.RecStream, idx: np.ndarray, refs: dict, min_n: int, floor: float | None = None) -> dict:
    out = {}
    u = rs.u[0][idx]
    u = np.clip(u[np.isfinite(u)], 1e-9, 1 - 1e-9)
    n = len(u)
    if n >= min_n:
        us = np.sort(u)
        out["pp0_ks_pos"] = float(np.sqrt(n) * np.max(np.arange(1, n + 1) / n - us))
        out["pp0_ks_neg"] = float(np.sqrt(n) * np.max(us - np.arange(0, n) / n))
        z = ndtri(u)
        for q in (10, 50, 90):
            out[f"pp0_rq{q}"] = float(-np.sqrt(n) * np.percentile(z, q))
    for m in MS_EXTRA:
        if refs.get(m) is not None:
            P = S._spd(rs.vec(m, idx, floor), min_n)
            if P is not None:
                out |= {f"rg{m}_{k}": v for k, v in R.compare(refs[m], P).items()}
    X = rs.vec(4, idx, floor)
    if refs.get("h4") is not None:
        Xw = _winsor(X)
        P = S._spd(Xw, min_n) if len(Xw) else None
        if P is not None:
            out |= {f"rg4h_{k}": v for k, v in R.compare(refs["h4"], P).items()}
    if refs.get(4) is not None:
        P = S._spd(X, min_n)
        if P is not None:
            out["rg4s_dist"] = float(R.compare(refs["s4"], _shape(P))["dist"])
    return out


def window_rows(beats: pd.DataFrame, spans: pd.DataFrame, W: float, step_frac: float = 0.5) -> list[dict]:
    """stream.window_rows plus the iteration-6 statistics (identical spans, steps and minimum counts)."""
    min_n = 4 if W < 20 else 8
    center, scale = float(beats.center.iloc[0]), float(beats.scale.iloc[0])
    rss = {}
    for rec, g in beats.groupby("rec"):
        rs = S.RecStream(g, center, scale)
        g = g.sort_values("t")
        x = np.where(g.valid.to_numpy(bool), (g.rr.to_numpy() - center) / scale, np.nan)
        for m in MS_EXTRA:
            rs.X[m] = S._vectors(x, g.seg.to_numpy(), m)
        rss[rec] = rs
    refs = {}
    cal = spans[spans.role == "calib_fit"]
    Pw = {m: [] for m in S.MS + MS_EXTRA}
    Ph = []
    for r in cal.itertuples():
        rs = rss.get(r.rec)
        if rs is None:
            continue
        for s in np.arange(r.t0, r.t1 - W + 1e-9, W / 4):
            sel = rs.sel(s, s + W)
            for m in S.MS + MS_EXTRA:
                P = S._spd(rs.vec(m, sel, r.t0), min_n)
                if P is not None:
                    Pw[m].append(P)
            Xw = _winsor(rs.vec(4, sel, r.t0))
            P = S._spd(Xw, min_n) if len(Xw) else None
            if P is not None:
                Ph.append(P)
    for m in S.MS + MS_EXTRA:
        refs[m] = R.karcher_mean(Pw[m]) if len(Pw[m]) >= 2 else None
    if refs[4] is not None:
        refs["s4"] = R.karcher_mean([_shape(P) for P in Pw[4]])
    refs["h4"] = R.karcher_mean(Ph) if len(Ph) >= 2 else None
    if refs[4] is not None and len(Pw[4]) >= 5:
        ref = refs[4]
        for _ in range(2):
            d = np.array([R.compare(ref, P)["dist"] for P in Pw[4]])
            med, mad = np.median(d), 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9
            keep = [P for P, di in zip(Pw[4], d) if (di - med) / mad <= 2.5]
            ref = R.karcher_mean(keep) if len(keep) >= 3 else ref
        refs["pot4"] = ref
    ops = np.concatenate([rss[r.rec].op[rss[r.rec].sel(r.t0, r.t1)] for r in cal.itertuples() if r.rec in rss]
                         or [np.empty(0, int)])
    ops = ops[ops >= 0]
    if len(ops) >= 30:
        pr = np.zeros(27)
        pr[S.OP_CODES] = 0.5
        refs["op"] = (np.bincount(ops, minlength=27) + pr) / (len(ops) + pr.sum())
    rows = []
    for r in spans.itertuples():
        rs = rss.get(r.rec)
        if rs is None:
            continue
        step = W / 4 if r.role == "calib_fit" else W * step_frac
        floor = r.t0 if r.role == "calib_fit" else None    # calibration windows use calibration intervals only
        for s in np.arange(r.t0, r.t1 - W + 1e-9, step):
            idx = rs.sel(s, s + W)
            f = S._window_feats(rs, idx, W, refs, min_n, floor)
            if f is None:
                continue
            f |= _extra(rs, idx, refs, min_n, floor)
            rows.append({"rec": r.rec, "t0": s, "role": r.role, "construct": r.construct, "level": r.level,
                         "name": r.name} | f)
    return rows


def _job(corpus: str, Ws: list[float]) -> dict:
    warnings.simplefilter("ignore")
    beats = pd.read_parquet(RUNS / "stream_beats" / f"{corpus}.parquet")
    # the beat tables store the valid-stretch id, which already breaks at run boundaries
    beats["run"] = beats["seg"]
    spans = pd.read_parquet(RUNS / "stream_beats" / f"{corpus}__spans.parquet")
    keys = ["unit", "channel", "fold"]
    sg = dict(list(spans.groupby(keys, sort=False)))
    out = {W: [] for W in Ws}
    for k, b in beats.groupby(keys, sort=False):
        sp = sg.get(k)
        if sp is None:
            continue
        ident = {c: b[c].iloc[0] for c in IDENT}
        for W in Ws:
            out[W] += [r | ident for r in window_rows(b, sp, W)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*")
    ap.add_argument("--tag", default="iter6")
    ap.add_argument("--windows", type=float, nargs="+", default=[90, 120])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    corpora = a.corpora or sorted(p.stem for p in (RUNS / "stream_beats").glob("*.parquet") if "__" not in p.stem)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_job, c, a.windows): c for c in corpora}
        for f in as_completed(futs):
            c = futs[f]
            try:
                res = f.result()
            except Exception as exc:
                print(f"{c}: failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                continue
            for W, rows in res.items():
                if rows:
                    od = RUNS / "benchmark" / a.tag / f"W{int(W)}"
                    od.mkdir(parents=True, exist_ok=True)
                    df = pd.DataFrame(rows)
                    df["level"] = pd.to_numeric(df["level"], errors="coerce")
                    df.to_parquet(od / f"{c}.parquet", index=False)
            print(f"{c}: " + ", ".join(f"W{int(W)}={len(r)}" for W, r in res.items()) + f"  [{time.time() - t0:.0f}s]",
                  flush=True)


if __name__ == "__main__":
    main()
