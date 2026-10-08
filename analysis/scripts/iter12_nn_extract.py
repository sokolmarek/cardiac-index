"""Fixed iteration 12B beat-sequence and extended HRV extraction. No source writes.

Run with the project .venv. At most three extraction processes.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["TMPDIR"] = "runs/tmp"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.signal import lombscargle
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import xeval as X
from src.cardiac_index import stream as S
from src.cardiac_index.intervals import Intervals, valid_segments

RUNS = Path("runs")
SCRATCH = RUNS / "tmp/iter12_nn"
KEYS = ["corpus", "unit", "channel", "fold", "rec", "t0", "role", "name"]
EXT = ["rr_mean", "sdnn", "rmssd", "pnn50", "pnn20", "hr_mean", "hr_sd", "hr_min", "hr_max",
       "cvrr", "sd1", "sd2", "sd1_sd2", "lf", "hf", "lf_hf", "lf_nu", "hf_nu", "total_power",
       "sampen", "dfa_alpha1"]
EXT = ["hrvx_" + f for f in EXT]


def sampen(rr, sd):
    # Distinct template pairs, Chebyshev radius, identical start positions for m and m+1.
    if len(rr) < 4 or not sd > 0:
        return np.nan
    v = np.lib.stride_tricks.sliding_window_view(rr, 3)
    n = len(v)
    b = cKDTree(v[:, :2]).count_neighbors(cKDTree(v[:, :2]), .2 * sd, p=np.inf) - n
    a = cKDTree(v).count_neighbors(cKDTree(v), .2 * sd, p=np.inf) - n
    return float(-np.log(a / b)) if a > 0 and b > 0 else np.nan


def dfa(rr):
    if len(rr) < 16:
        return np.nan
    y = np.cumsum(rr - rr.mean())
    ns, fs = [], []
    for n in range(4, 17):
        k = len(y) // n
        # Nonoverlapping boxes from both ends, linear detrending.
        boxes = np.concatenate([y[:k*n].reshape(k, n), y[-k*n:].reshape(k, n)])
        t = np.arange(n, dtype=float)
        t -= t.mean()
        z = boxes - boxes.mean(1, keepdims=True)
        residual = z - ((z @ t) / (t @ t))[:, None] * t
        f = np.sqrt(np.mean(residual**2))
        if f > 0:
            ns.append(n)
            fs.append(f)
    return float(np.polyfit(np.log(ns), np.log(fs), 1)[0]) if len(ns) >= 2 else np.nan


def extended(rs, idx, W):
    iv = Intervals(rs.t[idx], rs.rr[idx], rs.valid[idx], rs.run[idx])
    rr = iv.rr[iv.valid] * 1000
    segs = [s for s in valid_segments(iv) if len(s) >= 2]
    dif = np.concatenate([np.diff(iv.rr[s] * 1000) for s in segs]) if segs else np.empty(0)
    sd = float(np.std(rr, ddof=1)) if len(rr) >= 2 else np.nan
    rm = float(np.sqrt(np.mean(dif**2))) if len(dif) >= 2 and len(rr) >= 3 else np.nan
    sd1 = rm / np.sqrt(2)
    sd2 = np.sqrt(max(2*sd**2 - sd1**2, 1e-6))
    hr = 60000 / rr
    out = dict(rr_mean=rr.mean(), sdnn=sd if np.isfinite(rm) else np.nan, rmssd=rm,
        pnn50=np.mean(np.abs(dif) > 50) if len(dif) else np.nan,
        pnn20=np.mean(np.abs(dif) > 20) if len(dif) else np.nan,
        hr_mean=60000/rr.mean() if len(rr) >= 2 else np.nan,
        hr_sd=np.std(hr, ddof=1) if len(rr) >= 2 else np.nan, hr_min=hr.min(), hr_max=hr.max(),
        cvrr=sd/rr.mean(), sd1=sd1, sd2=sd2, sd1_sd2=sd1/sd2,
        lf=np.nan, hf=np.nan, lf_hf=np.nan, lf_nu=np.nan, hf_nu=np.nan, total_power=np.nan,
        sampen=sampen(rr, sd), dfa_alpha1=dfa(rr))
    if W >= 30 and len(rr) >= 4 and sd > 0:
        # Fixed 0.001-Hz grid. Variance-normalized LS PSD in ms²/Hz.
        # Integral over 0.0033–0.40 Hz is the RR sample variance.
        freq = np.unique(np.r_[np.arange(.0033, .4001, .001), .04, .15, .4])
        tt = iv.t[iv.valid]
        power = lombscargle(tt-tt[0], rr-rr.mean(), 2*np.pi*freq, normalize=False)
        integral = np.trapezoid(power, freq)
        if integral > 0:
            power *= sd**2 / integral
            band = lambda a, b: np.trapezoid(power[(freq >= a) & (freq <= b)], freq[(freq >= a) & (freq <= b)])
            lf, hf = band(.04, .15), band(.15, .4)
            out.update(lf=lf, hf=hf, lf_hf=lf/hf if hf > 0 else np.nan,
                       lf_nu=lf/(lf+hf), hf_nu=hf/(lf+hf), total_power=band(.0033, .4))
    return {"hrvx_"+k: float(v) for k, v in out.items()}, iv.rr[iv.valid]


def job(corpus, windows, smoke=False):
    start = time.monotonic()
    data = {W: X.raw("paper3", W, corpus).reset_index(drop=True) for W in windows}
    first = next(iter(data.values())).channel.iloc[0]
    beats = pd.read_parquet(RUNS / "stream_beats" / f"{corpus}.parquet", filters=[("channel", "==", first)])
    beats["run"] = beats.seg
    tables = {k: g for k, g in beats.groupby(["unit", "channel", "fold"], sort=False)}
    validations = []
    for W, d in data.items():
        path = SCRATCH / f"extract_W{W}_{corpus}.parquet"
        if path.exists() and not smoke:
            validations.append(json.loads(path.with_suffix(".json").read_text()))
            continue
        if smoke:
            d = d.iloc[:50].copy()
        rows = []
        for key, g in d.groupby(["unit", "channel", "fold"], sort=False):
            b = tables[key]
            center, scale = float(b.center.iloc[0]), float(b.scale.iloc[0])
            rss = {rec: S.RecStream(bb, center, scale) for rec, bb in b.groupby("rec", sort=False)}
            for row in g.itertuples():
                rs = rss[row.rec]
                idx = rs.sel(row.t0, row.t0+W)
                ext, rr = extended(rs, idx, W)
                check = S.hrv_short(Intervals(rs.t[idx], rs.rr[idx], rs.valid[idx], rs.run[idx]))
                rows.append({k: getattr(row, k) for k in KEYS} | ext | dict(rr=rr.tolist(), center=center,
                    scale=scale, extracted_n_beats=len(rr), check_rmssd=check["rmssd"],
                    check_sdnn=check["sdnn"], check_hr=check["hr"]))
        e = pd.DataFrame(rows)
        joined = d.merge(e, on=KEYS, how="left", validate="one_to_one")
        assert len(joined) == len(d) and joined.extracted_n_beats.notna().all()
        validation = dict(corpus=corpus, W=W, windows=len(d), metrics={}, truncated_sequences=int((joined.n_beats > np.ceil(2.5*W)).sum()))
        for name, stored, extracted in [("RMSSD", "hrv_rmssd", "check_rmssd"), ("SDNN", "hrv_sdnn", "check_sdnn"),
                                        ("mean_HR", "hrv_hr", "check_hr"), ("n_beats", "n_beats", "extracted_n_beats")]:
            a, b = joined[stored].to_numpy(float), joined[extracted].to_numpy(float)
            mask = np.isfinite(a) & np.isfinite(b)
            diff = np.abs(a[mask]-b[mask])
            validation["metrics"][name] = dict(paired=int(mask.sum()), median_absolute_difference=float(np.median(diff)),
                share_within_one_percent=float(np.mean(diff <= .01*np.maximum(np.abs(a[mask]), 1e-12))),
                max_absolute_difference=float(diff.max()), missingness_agrees=bool(np.array_equal(np.isfinite(a), np.isfinite(b))))
            assert np.allclose(a, b, rtol=1e-10, atol=1e-8, equal_nan=True), (corpus, W, name)
        for stored, ext in [("hrv_rmssd", "hrvx_rmssd"), ("hrv_sdnn", "hrvx_sdnn"), ("hrv_hr", "hrvx_hr_mean")]:
            assert np.allclose(joined[stored], joined[ext], rtol=1e-10, atol=1e-8, equal_nan=True)
        assert not e.duplicated(KEYS).any()
        if not smoke:
            e.drop(columns=["check_rmssd", "check_sdnn", "check_hr"]).to_parquet(path, index=False)
            path.with_suffix(".json").write_text(json.dumps(validation, indent=2)+"\n")
        validations.append(validation)
    print(f"extracted {corpus}: {sum(v['windows'] for v in validations)} windows, {time.monotonic()-start:.1f}s", flush=True)
    return validations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 30, 60])
    ap.add_argument("--corpora", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    assert 1 <= args.workers <= 3
    SCRATCH.mkdir(parents=True, exist_ok=True)
    corpora = args.corpora or [c for c in X.CONDS if X.headline(c) and X.raw("paper3", args.windows[0], c) is not None]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(job, c, args.windows, args.smoke) for c in corpora]
        for f in as_completed(futures):
            results.extend(f.result())
    if not args.smoke:
        (SCRATCH / "extraction_validation.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
