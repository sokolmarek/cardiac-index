"""Distances and rest-weighted (Mahalanobis) statistics from the iteration-4 coordinates; writes tag geom2.

For each coordinate family F (t4: m = 4 tangent vector = current D; tm: spaced-lag tangent vector; tk: Toeplitz-
Kahler coordinates):
    F_dist   Euclidean norm (t4_dist == rg4_dist; tm -> rgm; tk -> Kahler geodesic distance)
    tk_rdist Kahler distance of the reflection coefficients only (dynamics shape, power removed)
    tk_r2    ... of k_2..k_p only (drops k_1, the coefficient most distorted by PPG pulse-timing jitter)
    tk_r14   ... of k_1..k_4 only
    F_mah    sqrt(t' S^-1 t), S = (n_eff S_p + n0 S_pop) / (n_eff + n0): S_p = the unit's second moment of calibration
             coordinates (about the reference), n_eff = calibration windows / 4 (step W/4 overlap), S_pop = mean
             over the OTHER corpora of their unit S_p (leave-one-dataset-out), n0 = dim(F)
    F_mahP   population whitening only (S = S_pop)
    F_mahD   diagonal of S only (per-direction rest variance, no correlations)
Coordinates are whitened at each person's own reference (congruence-invariant), so second moments are comparable
across persons (the "re-centring" of Riemannian transfer learning).

    python scripts/geom2_finalize.py [--windows 5 10 15 30 60]
Output: RUNS/benchmark/geom2/W<W>/<corpus>.parquet  (stream rows + new feature columns)
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("runs")
K7 = ["unit", "channel", "fold", "rec", "t0", "role", "name"]
KU = ["unit", "channel", "fold"]
FAM = ("t4", "tm", "tk")


def cols(df, f):
    return sorted([c for c in df.columns if c.startswith(f + "_") and c[len(f) + 1:].isdigit()],
                  key=lambda c: int(c.split("_")[1]))


def unit_moments(g: pd.DataFrame, f: str) -> dict:
    out = {}
    cc = cols(g, f)
    for k, u in g[g.role == "calib_fit"].groupby(KU):
        X = u[cc].dropna().to_numpy()
        if len(X) >= 3:
            out[k] = (X.T @ X / len(X), len(X))
    return out


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", nargs="+", type=int, default=[5, 10, 15, 30, 60])
    a = ap.parse_args()
    for W in a.windows:
        gdir = RUNS / "geom2" / f"W{W}"
        corpora = sorted(f.stem for f in gdir.glob("*.parquet"))
        geo = {c: pd.read_parquet(gdir / f"{c}.parquet") for c in corpora}
        mom = {c: {f: unit_moments(geo[c], f) for f in FAM} for c in corpora}
        cmean = {c: {f: (np.mean([S for S, _ in mom[c][f].values()], axis=0) if mom[c][f] else None) for f in FAM}
                 for c in corpora}
        od = RUNS / "benchmark" / "geom2" / f"W{W}"
        od.mkdir(parents=True, exist_ok=True)
        for c in corpora:
            src = RUNS / "benchmark" / "stream" / f"W{W}" / f"{c}.parquet"
            if not src.exists():
                continue
            w = pd.read_parquet(src)
            g = geo[c]
            m = w.merge(g, on=K7, how="left")
            assert len(m) == len(w), c
            new = {}
            for f in FAM:
                cc = cols(m, f)
                X = m[cc].to_numpy(float)
                d = len(cc)
                new[f"{f}_dist"] = np.sqrt(np.sum(X ** 2, 1))
                if f == "tk":
                    new["tk_rdist"] = np.sqrt(np.sum(X[:, 1:] ** 2, 1))
                    new["tk_r2"] = np.sqrt(np.sum(X[:, 2:] ** 2, 1))       # lag >= 2 (PPG timing jitter hits k1)
                    new["tk_r14"] = np.sqrt(np.sum(X[:, 1:5] ** 2, 1))     # short lags only
                pops = [cmean[o][f] for o in corpora if o != c and cmean[o][f] is not None]
                Spop = np.mean(pops, axis=0)
                for s in ("mah", "mahP", "mahD"):
                    new[f"{f}_{s}"] = np.full(len(m), np.nan)
                gi = m.groupby(KU).indices
                for k, ix in gi.items():
                    Sp, n = mom[c][f].get(k, (Spop, 0))
                    ne = n / 4.0
                    Ssh = (ne * Sp + d * Spop) / (ne + d)
                    for s, Smat in (("mah", Ssh), ("mahP", Spop), ("mahD", np.diag(np.diag(Ssh)))):
                        A = np.linalg.inv(Smat + 1e-6 * np.trace(Smat) / d * np.eye(d))
                        Xi = X[ix]
                        new[f"{f}_{s}"][ix] = np.sqrt(np.einsum("ij,jk,ik->i", Xi, A, Xi))
            # geodesic velocity (Dai, Zhang & Srivastava 2019 as template): tangent-space step between consecutive
            # windows of one span (first-order approximation at the reference), per second
            order = m.sort_values(KU + ["rec", "name", "role", "t0"]).index.to_numpy()
            ms = m.loc[order]
            same = (ms[KU + ["rec", "name", "role"]].shift() == ms[KU + ["rec", "name", "role"]]).all(1).to_numpy()
            dt = ms.t0.diff().to_numpy()
            for f in ("t4", "tk"):
                Xs = ms[cols(ms, f)].to_numpy(float)
                v = np.full(len(ms), np.nan)
                v[1:] = np.sqrt(np.sum((Xs[1:] - Xs[:-1]) ** 2, 1)) / dt[1:]
                v[~same] = np.nan
                vel = np.full(len(m), np.nan)
                vel[order] = v
                new[f"{f}_vel"] = vel
            out = w.copy()
            for k2, v in new.items():
                out[k2] = v
            out.to_parquet(od / f"{c}.parquet")
        print(f"W{W}: {len(corpora)} corpora", flush=True)


if __name__ == "__main__":
    main()
