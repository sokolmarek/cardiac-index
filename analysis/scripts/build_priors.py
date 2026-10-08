"""Population priors for short-baseline calibration (per corpus, combined leave-one-dataset-out at use time).

From every unit's full protocol calibration part (fold 0 of the stream beat tables):
    phi      history coefficients of the p = 8 model in relative form, mu_k = m + sum_j phi_j (RR_{k-j} - m)
    lcv0     log dispersion of the renewal IG model, log(mu / lambda) (= log CV^2 of an IG)
    lcv8     log dispersion of the history model's residuals
    lsd      log(SD / mean) of the resting intervals
    P[W]     Karcher mean of the unit's standardised Gaussian embeddings (m = 4) of W-s windows, W in {30, 60}

    python scripts/build_priors.py        -> runs/priors.pkl
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import intervals as I, pointprocess as PP, riemann as R, stream as S  # noqa: E402

RUNS = Path("runs")
WS = (30, 60)


def unit_params(args):
    b, sp = args
    warnings.simplefilter("ignore")
    cal = sp[sp.role == "calib_fit"]
    pieces = []
    for r in cal.itertuples():
        x = b[(b.rec == r.rec) & (b.t >= r.t0) & (b.t < r.t1)].sort_values("t")
        if len(x):
            pieces.append(I.Intervals(x.t.to_numpy(), x.rr.to_numpy(), x.valid.to_numpy(bool),
                                      x.seg.to_numpy()))
    if not pieces:
        return None
    iv = S.B._concat(pieces)
    rr = iv.rr[iv.valid]
    if len(rr) < 100:
        return None
    m, sd = float(np.mean(rr)), float(np.std(rr))
    out = {"lsd": np.log(sd / m)}
    m0 = PP.fit(iv, 0)
    m8 = PP.fit(iv, 8)
    if m0 is None or m8 is None:
        return None
    out["lcv0"] = float(np.log(m0.theta[0] / m0.lam))
    out["phi"] = m8.theta[1:].copy()
    out["lcv8"] = float(np.log(m / m8.lam))
    for W in WS:
        Ps = []
        for v in pieces:
            x = np.where(v.valid, (v.rr - m) / sd, np.nan)
            X = S._vectors(x, S._seg_ids(v), 4)
            t = v.t
            for s0 in np.arange(t[0], t[-1] - W + 1e-9, W / 4):
                sel = (t >= s0) & (t < s0 + W)
                P = S._spd(X[sel], 8)
                if P is not None:
                    Ps.append(P)
        out[f"P{W}"] = R.karcher_mean(Ps) if len(Ps) >= 2 else None
    return out


def main():
    warnings.simplefilter("ignore")
    priors = {}
    for f in sorted((RUNS / "stream_beats").glob("*.parquet")):
        if "__" in f.stem:
            continue
        c = f.stem
        b = pd.read_parquet(f)
        s = pd.read_parquet(RUNS / "stream_beats" / f"{c}__spans.parquet")
        ch = b.channel.iloc[0]
        b, s = b[(b.channel == ch) & (b.fold == 0)], s[(s.channel == ch) & (s.fold == 0)]
        sg = {k: g for k, g in s.groupby("unit")}
        jobs = [(g, sg[k]) for k, g in b.groupby("unit") if k in sg]
        with ProcessPoolExecutor(4) as ex:
            res = [r for r in ex.map(unit_params, jobs, chunksize=4) if r is not None]
        if not res:
            continue
        priors[c] = {"phi": np.array([r["phi"] for r in res]), "lcv0": np.array([r["lcv0"] for r in res]),
                     "lcv8": np.array([r["lcv8"] for r in res]), "lsd": np.array([r["lsd"] for r in res])}
        for W in WS:
            priors[c][f"P{W}"] = [r[f"P{W}"] for r in res if r[f"P{W}"] is not None]
        print(f"{c}: {len(res)} units; phi sum median {np.median(priors[c]['phi'].sum(1)):.2f}, "
              f"CV0 {np.exp(np.median(priors[c]['lcv0']) / 2):.3f}", flush=True)
    with open(RUNS / "priors.pkl", "wb") as fh:
        pickle.dump(priors, fh)


if __name__ == "__main__":
    main()
