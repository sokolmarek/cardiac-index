"""Iteration 9: stability of the beat-by-beat index (Figure 5C) -- causal output smoothing.

Source: the engine without output smoothing (run_online.py --smooth 0 --root online_raw): true 1 Hz grid with the
staleness, warm-up and coverage gates of src/cardiac_index/online.py. Variants:

    raw      as stored
    ema<s>   causal exponential moving average with time constant s seconds on the 1 Hz grid (online.smooth_ema: an
             undefined second holds the state and stays undefined, and the state restarts after more than
             online.RESET_S undefined seconds), applied to the engine's raw quantities exactly as the engine's
             --smooth option does

Everything downstream is recomputed per variant as run_online.py does: z_hr, z_rmssd, z_sdnn (calibration median and
IQR), the calibration-centred K, D, S and the rest-spread constants of every dataset. The comparators (dHR, |dHR|,
||(dHR, dRMSSD, dSDNN)||) receive the same treatment, so comparisons stay paired.

0-100 score ("surprise" scale): p = weighted share of the population's held-out resting seconds at or above the
value, score = min(100, (100/3) log10(1 / max(p, 0.001))); Medium >= 33.3 (p <= 0.1), High >= 66.7 (p <= 0.01). The
population is the datasets outside the evaluated dataset's family, with the index in the evaluated dataset's frame
(its rest-spread constants), so that no data of its family enter the reference; every dataset, person and second
weighs the same.

Metrics (headline corpora, first channel, primary construct; unit-fold -> unit -> corpus -> construct means):
    auc      held-out rest seconds vs task seconds at least tau after onset (as scripts/dynamics.py), on the seconds
             at which every variant and every score is defined
    rough    median absolute 1-s change of the 0-100 score during held-out rest (consecutive defined seconds)
    flick    upward crossings of 33.3 (into Medium) per hour of held-out rest
    med, high    share of held-out rest seconds in Medium or above / in High
    det      share of task periods (>= 90 s) with the score >= 33.3 for 10 s in a row; lat median time from onset to
             the confirming second

    TMPDIR=runs/tmp python scripts/iter9_smoothing.py --tau 30
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X  # noqa: E402
from src.cardiac_index.online import RESET_S  # noqa: E402
from dynamics import auc, _sustained  # noqa: E402

RUNS = Path("runs")
TMP = RUNS / "tmp" / "iter9_smoothing"
KEYS = ["unit", "channel", "fold"]
VARIANTS = {"raw": 0, "ema5": 5, "ema10": 10, "ema20": 20, "ema30": 30}
SCORES = ["I", "HR", "absHR", "DEP3"]
COMP = ["K", "D", "S"]
MIN_REST = 4
NQ = 4001                    # points of every donor dataset's compressed weighted rest CDF
MED, HIGH = 100.0 / 3, 200.0 / 3


def _ema(x: np.ndarray, grp: np.ndarray, s: float) -> np.ndarray:
    """online.smooth_ema, vectorised over a table sorted by group (unit, channel, fold, recording) and second, with
    every second of the grid present: a defined second that starts its group or follows more than RESET_S undefined
    seconds restarts the EMA at its value; undefined seconds hold the state and stay undefined."""
    a = 1.0 - np.exp(-1.0 / s)
    y = np.full(len(x), np.nan)
    idx = np.flatnonzero(np.isfinite(x))
    if not len(idx):
        return y
    restart = np.r_[True, (grp[idx][1:] != grp[idx][:-1]) | (np.diff(idx) - 1 > RESET_S)]
    bounds = np.r_[np.flatnonzero(restart), len(idx)]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        v = x[idx[b0:b1]]
        y[idx[b0:b1]] = lfilter([a], [1.0, -(1.0 - a)], v, zi=[(1.0 - a) * v[0]])[0]
    return y


def _standardise(o: pd.DataFrame, q: dict) -> dict:
    """run_online.standardise and the centring of its post-pass for one variant, per (unit, channel, fold)."""
    gid = o.groupby(KEYS, sort=False).ngroup().to_numpy()
    cal = (o.role == "calib_fit").to_numpy()
    out = {}
    for k, d in (("hr", 1), ("rmssd", -1), ("sdnn", -1)):
        x = q[k] if k == "hr" else np.log(np.clip(q[k], 1e-4, None))
        g = pd.Series(np.where(cal, x, np.nan)).groupby(gid)
        med, iqr, sd = g.median(), (g.quantile(0.75) - g.quantile(0.25)) / 1.349, g.std()
        sc = iqr.where(iqr > 1e-6, sd.where(sd > 1e-6))
        out[f"z_{k}"] = d * (x - med.reindex(gid).to_numpy()) / sc.reindex(gid).to_numpy()
    for k in COMP:
        med = pd.Series(np.where(cal, q[k], np.nan)).groupby(gid).median()
        out[f"{k}c"] = q[k] - med.reindex(gid).to_numpy()
    return out


def _cdf(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compressed weighted CDF that keeps tie masses: unique values (at most NQ, always both extremes) with the weight
    share strictly below and at or below each."""
    k = np.argsort(x, kind="stable")
    x, w = x[k], w[k]
    ux, start = np.unique(x, return_index=True)
    cw = np.r_[0.0, np.cumsum(w)] / w.sum()
    left, right = cw[start], cw[np.r_[start[1:], len(x)]]
    if len(ux) > NQ:
        keep = np.unique(np.r_[np.searchsorted(right, np.linspace(0, 1, NQ)).clip(0, len(ux) - 1), 0, len(ux) - 1])
        ux, left, right = ux[keep], left[keep], right[keep]
    return ux, left, right


def _below(ref: tuple, v: np.ndarray) -> np.ndarray:
    """Weight share of the reference strictly below v: exact at the knots, linear between the at-or-below share of
    the lower knot and the strictly-below share of the upper knot (1 above the maximum, 0 below the minimum)."""
    ux, left, right = ref
    v = np.asarray(v, float)
    j = np.searchsorted(ux, v, side="left")                       # first knot >= v
    jc = np.minimum(j, len(ux) - 1)
    out = np.where(j >= len(ux), 1.0, 0.0)
    eq = (j < len(ux)) & (ux[jc] == v)
    out[eq] = left[jc[eq]]
    mid = (j > 0) & (j < len(ux)) & ~eq
    jm = j[mid]
    x0, x1, f0, f1 = ux[jm - 1], ux[jm], right[jm - 1], left[jm]
    out[mid] = f0 + (f1 - f0) * (v[mid] - x0) / (x1 - x0)
    return out


def _weights(part: np.ndarray) -> np.ndarray:
    """Every person of a dataset weighs the same, every second within a person the same."""
    _, inv, cnt = np.unique(part, return_inverse=True, return_counts=True)
    return 1.0 / (cnt[inv] * len(cnt))


def _corpus_pass1(args):
    """Variants of one dataset: per-second table (all rows) and resting-second table, rest spreads of K, D, S per
    variant, and the compressed rest CDFs of the comparators (frame-free: they use the unit's own calibration)."""
    f, tau = args
    warnings.simplefilter("ignore")
    c = f.stem
    o = pd.read_parquet(f, columns=KEYS + ["participant", "rec", "sec", "t", "role", "construct", "span_t0",
                                           "span_t1", "K", "D", "S", "hr", "rmssd", "sdnn"])
    o = o[o.channel == o.channel.iloc[0]].sort_values(KEYS + ["rec", "sec"]).reset_index(drop=True)
    o["participant"] = o.participant.astype(str)
    grp = o.groupby(KEYS + ["rec"], sort=False).ngroup().to_numpy()
    rest = (o.role == "rest").to_numpy()
    gid = o.groupby(KEYS, sort=False).ngroup().to_numpy()
    meta = o[KEYS + ["participant", "rec", "sec", "t", "role", "construct", "span_t0", "span_t1"]].copy()
    spreads, refs = {}, {}
    for v, s in VARIANTS.items():
        q = {k: (_ema(o[k].to_numpy(float), grp, s) if s else o[k].to_numpy(float))
             for k in ("K", "D", "S", "hr", "rmssd", "sdnn")}
        z = _standardise(o, q)
        meta[f"HR__{v}"] = z["z_hr"]
        meta[f"absHR__{v}"] = np.abs(z["z_hr"])
        meta[f"DEP3__{v}"] = np.sqrt(z["z_hr"] ** 2 + z["z_rmssd"] ** 2 + z["z_sdnn"] ** 2)
        for k in COMP:
            meta[f"{k}c__{v}"] = z[f"{k}c"]
        # rest spreads (run_online.rest_index): robust SD of the centred components over each unit-fold's held-out
        # resting seconds, median over unit-folds
        sp = {}
        for k in COMP:
            x = pd.Series(np.where(rest, z[f"{k}c"], np.nan)).groupby(gid)
            r = ((x.quantile(0.75) - x.quantile(0.25)) / 1.349).where(x.count() >= MIN_REST)
            sp[k] = float(r.where(r > 1e-9).median())
        spreads[v] = sp
        for sc in ("HR", "absHR", "DEP3"):
            col = f"{sc}__{v}"
            m = rest & np.isfinite(meta[col].to_numpy(float))
            if m.any():
                refs[col] = _cdf(meta[col].to_numpy(float)[m], _weights(meta.participant.to_numpy()[m]))
    TMP.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(TMP / f"tau{int(tau)}__{c}.parquet", index=False)
    meta[rest][["participant"] + [k for k in meta.columns if "c__" in k]].to_parquet(
        TMP / f"tau{int(tau)}__{c}__rest.parquet", index=False)
    return c, spreads, refs


def _score(refs: list, v: np.ndarray) -> np.ndarray:
    """Surprise score: p = 1 - mixture CDF (each donor dataset weighing the same), min(100, (100/3) log10(1/p))."""
    F = np.mean([_below(r, v) for r in refs], axis=0)               # share strictly below: p = at or above
    p = np.maximum(1.0 - F, 1e-3)
    return np.where(np.isfinite(v), np.minimum(100.0, (100.0 / 3.0) * np.log10(1.0 / p)), np.nan)


def _corpus_pass2(args):
    c, tau, spreads, refs = args
    warnings.simplefilter("ignore")
    con = X.CONDS[c]["primary"][0]
    donors = [d for d in spreads if X.donor(d, c)]
    o = pd.read_parquet(TMP / f"tau{int(tau)}__{c}.parquet")
    iref = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        R = pd.DataFrame([spreads[d][v] for d in donors]).median()          # the target's frame
        o[f"I__{v}"] = sum(o[f"{k}c__{v}"] / R[k] for k in COMP) / np.sqrt(3)
        for d in donors:
            r = pd.read_parquet(TMP / f"tau{int(tau)}__{d}__rest.parquet",
                                columns=["participant"] + [f"{k}c__{v}" for k in COMP])
            i = (sum(r[f"{k}c__{v}"] / R[k] for k in COMP) / np.sqrt(3)).to_numpy(float)
            m = np.isfinite(i)
            if m.any():
                iref[v].append(_cdf(i[m], _weights(r.participant.to_numpy()[m])))
    vcols = [f"{s}__{v}" for s in SCORES for v in VARIANTS]
    for col in vcols:
        s, v = col.split("__")
        rl = iref[v] if s == "I" else [refs[d][col] for d in donors if col in refs[d]]
        o[f"P_{col}"] = _score(rl, o[col].to_numpy(float))
    common = o[vcols].notna().all(axis=1)                 # the same seconds for every variant and score
    rows = []
    for key, g in o.groupby(KEYS):
        cm = common.loc[g.index]
        settled = g[(g.role.isin(["rest", "cond"])) & (g.t >= g.span_t0 + tau) & cm]
        d = settled[(settled.role == "rest") | (settled.construct == con)]
        y = (d.role == "cond").to_numpy().astype(int)
        rest = g[(g.role == "rest") & cm].sort_values(["rec", "sec"])
        if y.sum() == 0 or (1 - y).sum() == 0:
            continue
        row = {"corpus": c, "construct": con, "unit": key[0], "fold": key[2]}
        hours = len(rest) / 3600.0
        same = np.r_[False, (np.diff(rest.sec.to_numpy()) == 1) & (rest.rec.to_numpy()[1:] == rest.rec.to_numpy()[:-1])]
        for col in vcols:
            row[f"auc|{col}"] = auc(y, d[col].to_numpy(float))
            p = rest[f"P_{col}"].to_numpy(float)
            dp = np.abs(np.diff(p, prepend=np.nan))[same]
            row[f"rough|{col}"] = float(np.nanmedian(dp)) if np.isfinite(dp).any() else np.nan
            up = (p[1:] >= MED) & (p[:-1] < MED) & same[1:]
            row[f"flick|{col}"] = float(up.sum() / hours) if hours > 0.05 else np.nan
            row[f"med|{col}"] = float(np.nanmean(p >= MED)) if len(p) else np.nan
            row[f"high|{col}"] = float(np.nanmean(p >= HIGH)) if len(p) else np.nan
        # task periods: score in Medium or above for 10 s in a row (the confirming second)
        conds = g[(g.role == "cond") & (g.construct == con)][["rec", "span_t0", "span_t1"]].drop_duplicates()
        dets = {col: [] for col in vcols}
        lats = {col: [] for col in vcols}
        for sp in conds.itertuples():
            if sp.span_t1 - sp.span_t0 < 90:
                continue
            x = g[(g.rec == sp.rec) & (g.t >= sp.span_t0) & (g.t < sp.span_t1)].sort_values("sec")
            if len(x) < 60:
                continue
            for col in vcols:
                i = _sustained(x[f"P_{col}"].to_numpy(float), MED - 1e-9, 10)
                dets[col].append(i is not None)
                if i is not None:
                    lats[col].append(float(x.t.iloc[i] - sp.span_t0))
        for col in vcols:
            row[f"det|{col}"] = float(np.mean(dets[col])) if dets[col] else np.nan
            row[f"lat|{col}"] = float(np.median(lats[col])) if lats[col] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--root", default="online_raw", help="unsmoothed engine output (run_online.py --smooth 0)")
    ap.add_argument("--out", default=str(REPO / "reports/benchmark/iter9"))
    a = ap.parse_args()
    files = sorted((RUNS / a.root / f"tau{a.tau}").glob("*.parquet"))
    with ProcessPoolExecutor(a.workers) as ex:
        p1 = list(ex.map(_corpus_pass1, [(f, a.tau) for f in files]))
    spreads = {c: sp for c, sp, _ in p1}
    refs = {c: r for c, _, r in p1}
    ev = [c for c in spreads if X.CONDS.get(c, {}).get("primary") and X.headline(c)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_corpus_pass2, [(c, a.tau, spreads, refs) for c in ev]))
    t = pd.concat([r for r in res if len(r)], ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / f"smoothing_tau{a.tau}_units.parquet", index=False)
    mcols = [k for k in t.columns if "|" in k]
    u = t.groupby(["corpus", "construct", "unit"])[mcols].mean()
    cmean = u.groupby(["corpus", "construct"]).mean()
    summ = cmean.groupby("construct").mean().T
    summ.index = pd.MultiIndex.from_tuples([tuple(i.split("|")) for i in summ.index], names=["metric", "variant"])
    summ.to_csv(out / f"smoothing_tau{a.tau}_summary.csv")
    res_json = {m: {v: summ.loc[(m, v)].to_dict() for v in summ.loc[m].index} for m in summ.index.levels[0]}
    (out / f"smoothing_tau{a.tau}_summary.json").write_text(json.dumps(res_json, indent=1))
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(summ.unstack(0).swaplevel(axis=1).sort_index(axis=1))


if __name__ == "__main__":
    main()
