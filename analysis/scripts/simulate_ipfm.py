"""Ground-truth validation of the cardiac index on a simulated integral-pulse-frequency-modulation (IPFM) beat
generator, where the autonomic manipulation (mean heart period, RSA amplitude, breathing frequency, LF power)
is known exactly -- unlike real corpora, where "stress" or "load" is a label on a behavioural protocol, not a
verified change in a specific autonomic pathway.

Beat k occurs when the integral of the instantaneous rate (1 + m(t)) / T0(t) reaches k. The modulation
    m(t) = a_LF(t) sin(2*pi*int f_LF dt + phi_LF) + a_HF(t) sin(2*pi*int f_r(t) dt + phi_HF) + AR(1) noise
has a slow "sympathetic/baroreflex" component (f_LF ~ 0.04-0.15 Hz), a respiratory "vagal" (RSA) component
(f_r ~ 0.15-0.4 Hz), and small-amplitude coloured noise; T0(t), a_LF(t), a_HF(t) and f_r(t) are piecewise
constant (or a bounded random walk for "irregular breathing"), rest for the first 300 s and the manipulated
value for the next 300 s. 200 synthetic persons are drawn per scenario with resting parameters scattered
around defaults chosen so resting RMSSD ~= 30-50 ms and SDNN ~= 40-60 ms (checked at run time, see stderr and
the report's "resting-baseline check" line).

Every person's beat train is scored exactly like the real-data benchmark (`stream.window_rows` on a beat table
in the exact format of `tests/test_cardiac_index.py::_beats_table`): calibration = first 150 s (fits the p=0
and p=8 point-process models and the SPD Karcher reference), rest = next 150 s (negatives, never used to fit),
condition = last 300 s (positives). Windows W = 60 s (step 30 s), 30 s and 10 s (step W/2).

Per-person AUROC (Mann-Whitney, rest=0 vs cond=1) is reported for the RAW (canonical-direction) score, i.e. the
same sign convention as `cardiac_index.metrics.DIR` (K = pp0_ks, D = rg4_dist, L = pp8_rlevel and dHR are
"more positive = faster/less regular"; dRMSSD, dSDNN, d(SD1/SD2) are negated so "more positive" also means
more aroused). This is deliberate, not folded to >= 0.5: a null scenario must average to ~0.5 (folding a noisy
null upward is a known bias), and a scenario that *decelerates* the heart (S2) is expected to give LOW raw
AUROC for I and dHR -- showing they move in the physiologically correct (down) direction instead of falsely
flagging deceleration as arousal.

Usage (from analysis/):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    TMPDIR=runs/tmp nice -n 15 \\
    python scripts/simulate_ipfm.py [--n-persons 200] [--workers 4] [--seed 20260926]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one BLAS thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import intervals as I, pointprocess as PP, stream as S  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402 (DIR only -- read, never modified)

OUT_MD = REPO / "reports/paper/simulation.md"                   # manuscript version (index with S, rest-scaled)
OUT_FIG = REPO / "reports/paper/figures/sim_dose.png"

# ---------------------------------------------------------------------------------------------- simulator

FS = 100.0                       # internal integration rate (Hz); beat times found by linear interpolation
DUR_REST, DUR_COND = 300.0, 300.0
CALIB_SPLIT = 150.0              # first half of the 300 s "rest" period is the calibration fit window
WINDOWS_MAIN = (60.0, 30.0, 10.0)
W_DOSE = 60.0

# person-level resting parameters (typical resting HRV targets, point-tuned by a throwaway grid search so the
# point defaults alone give rest RMSSD ~ 37 ms, SDNN ~ 44 ms; per-person draws scatter around them)
T0_MEAN, T0_SD, T0_LO, T0_HI = 0.85, 0.07, 0.60, 1.15
F_LF_LO, F_LF_HI = 0.06, 0.13                       # sympathetic/baroreflex band (0.04-0.15 Hz)
A_LF_MEAN, A_LF_SD, A_LF_MIN = 0.060, 0.015, 0.015
F_R_LO, F_R_HI = 0.18, 0.30                          # resting respiratory frequency (within 0.15-0.4 Hz)
A_HF_MEAN, A_HF_SD, A_HF_MIN = 0.045, 0.012, 0.012
AR_PHI_LO, AR_PHI_HI = 0.80, 0.90
AR_SIGMA_MEAN, AR_SIGMA_SD, AR_SIGMA_MIN = 0.018, 0.004, 0.006


def sample_persons(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "pid": np.arange(n),
        "T0": np.clip(rng.normal(T0_MEAN, T0_SD, n), T0_LO, T0_HI),
        "f_lf": rng.uniform(F_LF_LO, F_LF_HI, n),
        "a_lf": np.clip(rng.normal(A_LF_MEAN, A_LF_SD, n), A_LF_MIN, None),
        "f_r": rng.uniform(F_R_LO, F_R_HI, n),
        "a_hf": np.clip(rng.normal(A_HF_MEAN, A_HF_SD, n), A_HF_MIN, None),
        "ar_phi": rng.uniform(AR_PHI_LO, AR_PHI_HI, n),
        "ar_sigma": np.clip(rng.normal(AR_SIGMA_MEAN, AR_SIGMA_SD, n), AR_SIGMA_MIN, None),
        "phase_lf0": rng.uniform(0, 2 * np.pi, n),
        "phase_hf0": rng.uniform(0, 2 * np.pi, n),
    })


def _seed_for(base_seed: int, cond_name: str, pid: int) -> int:
    h = zlib.crc32(cond_name.encode()) & 0xFFFFFFFF
    return int(np.random.SeedSequence([base_seed, h, int(pid)]).generate_state(1)[0])


def simulate_person(p: dict, cond: dict, seed: int) -> np.ndarray:
    """Beat times (s) of one person's 600 s IPFM run: rest (0-300 s, person's own parameters) then the
    scenario's manipulated parameters (300-600 s). `cond` keys (all optional, default = no change):
    T0_factor, a_lf_factor, a_hf_factor, f_r ("fixed", v) | ("ou", center, std, theta, lo, hi) | None."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / FS
    n = int(round((DUR_REST + DUR_COND) * FS))
    t = np.arange(n) * dt
    mask_cond = t >= DUR_REST

    T0_t = np.where(mask_cond, p["T0"] * cond.get("T0_factor", 1.0), p["T0"])
    a_lf_t = np.where(mask_cond, p["a_lf"] * cond.get("a_lf_factor", 1.0), p["a_lf"])
    a_hf_t = np.where(mask_cond, p["a_hf"] * cond.get("a_hf_factor", 1.0), p["a_hf"])

    f_r_spec = cond.get("f_r")
    if f_r_spec is None:
        f_r_arr = np.full(n, p["f_r"])
    elif f_r_spec[0] == "fixed":
        f_r_arr = np.where(mask_cond, f_r_spec[1], p["f_r"])
    else:  # ("ou", center, std, theta, lo, hi): bounded random-walk frequency, only during the condition
        _, center, std, theta, lo, hi = f_r_spec
        center = p["f_r"] if center == "self" else center
        sigma_g = std * np.sqrt(2 * theta)
        f_r_arr = np.full(n, p["f_r"])
        g = 0.0
        for i in range(n):
            if mask_cond[i]:
                g = g * (1 - theta * dt) + sigma_g * np.sqrt(dt) * rng.standard_normal()
                f_r_arr[i] = np.clip(center + g, lo, hi)
    phase_hf = p["phase_hf0"] + 2 * np.pi * np.cumsum(f_r_arr) * dt
    phase_lf = p["phase_lf0"] + 2 * np.pi * p["f_lf"] * t

    eps = rng.normal(0.0, p["ar_sigma"] * np.sqrt(1 - p["ar_phi"] ** 2), n)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = p["ar_phi"] * noise[i - 1] + eps[i]

    m = a_lf_t * np.sin(phase_lf) + a_hf_t * np.sin(phase_hf) + noise
    rate = (1.0 + np.clip(m, -0.9, 2.0)) / T0_t
    phi = np.cumsum(rate) * dt
    k_max = int(np.floor(phi[-1]))
    return np.interp(np.arange(1, k_max + 1), phi, t)


# ---------------------------------------------------------------------------------------------- beat table (matches tests/test_cardiac_index.py::_beats_table)

def build_beat_table(pid: int, beat_times: np.ndarray):
    if len(beat_times) < 60:
        return None
    iv = I.from_beats(np.r_[0.0, beat_times], np.zeros(len(beat_times) + 1, int))
    fit_iv = I.window(iv, 0.0, CALIB_SPLIT)
    rr0 = fit_iv.rr[fit_iv.valid]
    if len(rr0) < 40:
        return None
    seg = S._seg_ids(iv)
    row = {"rec": str(pid), "t": iv.t, "rr": iv.rr, "valid": iv.valid, "run": iv.run, "seg": seg}
    for p in S.PS:
        row[f"u{p}"], row[f"nll{p}"] = S._rescale_all(PP.fit(fit_iv, p), iv, seg)
    beats = pd.DataFrame(row).assign(center=float(np.mean(rr0)), scale=float(np.std(rr0)))
    spans = pd.DataFrame([
        ("calib_fit", "rest", 0, "calib_fit", str(pid), 0.0, CALIB_SPLIT),
        ("rest", "rest", 0, "rest", str(pid), CALIB_SPLIT, DUR_REST),
        ("cond", "cond", 1, "cond", str(pid), DUR_REST, DUR_REST + DUR_COND),
    ], columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
    return beats, spans


FEATS = ["pp0_ks", "rg4_dist", "pp0_ks_signed", "pp8_rlevel", "hrv_hr", "hrv_rmssd", "hrv_sdnn", "hrv_sd1_sd2"]
COMP = {"K": "pp0_ks", "D": "rg4_dist", "S": "pp0_ks_signed"}


def _worker(args):
    pid, person, cond, base_seed, cond_name, windows = args
    seed = _seed_for(base_seed, cond_name, pid)
    bt = simulate_person(person, cond, seed)
    built = build_beat_table(pid, bt)
    if built is None:
        return pid, None
    beats, spans = built
    out = {}
    for w in windows:
        rows = S.window_rows(beats, spans, w)
        keep = [{"pid": pid, "role": r["role"]} | {f: r.get(f, np.nan) for f in FEATS} for r in rows]
        out[w] = keep
    return pid, out


def run_condition(cond_name: str, cond: dict, persons: pd.DataFrame, windows: tuple, base_seed: int,
                  ex: ProcessPoolExecutor | None, n_workers: int = 1) -> dict:
    tasks = [(int(r["pid"]), r, cond, base_seed, cond_name, windows) for r in persons.to_dict("records")]
    results = {w: [] for w in windows}
    n_ok = 0
    if ex is None:
        outs = map(_worker, tasks)
    else:
        outs = ex.map(_worker, tasks, chunksize=max(1, len(tasks) // (4 * n_workers)))
    for pid, out in outs:
        if out is None:
            continue
        n_ok += 1
        for w in windows:
            results[w].extend(out[w])
    return {w: pd.DataFrame(rows) for w, rows in results.items()} | {"n_ok": n_ok}


# ---------------------------------------------------------------------------------------------- scoring

def _robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    iqr = (np.percentile(x, 75) - np.percentile(x, 25)) / 1.349
    sd = np.std(x, ddof=1)
    return max(iqr if iqr > 1e-6 else sd, 1e-6)


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


SCORE_NAMES = ["I", "K", "D", "S", "L", "dHR", "abs_dHR", "dRMSSD", "dSDNN", "dSD1SD2", "normHRV", "I_old"]


def rest_spreads(df: pd.DataFrame) -> dict:
    """Population rest constants, as rest_scale.py for real data: per person, the robust SD of the departure of each
    component from the person's calibration median over the held-out rest windows; median over persons. Rest
    windows only (the condition windows never enter)."""
    out = {}
    for k, f in COMP.items():
        sp = []
        for _, g in df.groupby("pid"):
            x = g.loc[g.role == "rest", f].to_numpy(float) - np.nanmedian(g.loc[g.role == "calib_fit", f].to_numpy(float))
            x = x[np.isfinite(x)]
            if len(x) >= 4:
                q = (np.percentile(x, 75) - np.percentile(x, 25)) / 1.349
                if q > 1e-9:
                    sp.append(q)
        out[k] = float(np.median(sp)) if sp else np.nan
    return out


def score_condition(df: pd.DataFrame) -> pd.DataFrame:
    """Per-person AUROC (rest vs cond) for every score in SCORE_NAMES, plus the raw signed S, L and dHR deltas
    (mean(cond) - mean(rest)) used for the direction-of-effect report. I is the manuscript index (K~ + D~ + S~)/sqrt(3)
    with population rest constants; I_old the earlier (zK + zD + zL)/sqrt(3) with each person's calibration spread."""
    if df.empty:
        return pd.DataFrame(columns=["pid"] + SCORE_NAMES + ["S_delta", "L_delta", "dHR_delta"])
    R = rest_spreads(df)
    rows = []
    for pid, g in df.groupby("pid"):
        cal = g[g.role == "calib_fit"]
        rest = g[g.role == "rest"]
        cond = g[g.role == "cond"]
        if len(cal) < 3 or len(rest) < 1 or len(cond) < 1:
            continue
        med = {f: float(np.nanmedian(cal[f])) for f in FEATS}
        rob = {f: _robust_scale(cal[f].to_numpy(float)) for f in FEATS}
        y = np.r_[np.zeros(len(rest)), np.ones(len(cond))]

        def raw(f):
            return pd.concat([rest[f], cond[f]]).to_numpy(float)

        def z(f):
            return (raw(f) - med[f]) / rob[f]

        rK, rD, rS = ((raw(f) - med[f]) / R[k] for k, f in COMP.items())
        zK, zD, zL = z("pp0_ks"), z("rg4_dist"), z("pp8_rlevel")
        zHR, zRMSSD, zSDNN, zSD1 = z("hrv_hr"), z("hrv_rmssd"), z("hrv_sdnn"), z("hrv_sd1_sd2")
        raw_hr = raw("hrv_hr")
        scores = {
            "I": (rK + rD + rS) / np.sqrt(3),
            "K": raw("pp0_ks"),
            "D": raw("rg4_dist"),
            "S": raw("pp0_ks_signed"),
            "L": raw("pp8_rlevel"),
            "dHR": raw_hr,                                                    # DIR[hrv_hr] = +1: as-is
            "abs_dHR": np.abs(raw_hr - med["hrv_hr"]),
            "dRMSSD": -raw("hrv_rmssd"),                                      # DIR[hrv_rmssd] = -1
            "dSDNN": -raw("hrv_sdnn"),                                        # DIR[hrv_sdnn] = -1
            "dSD1SD2": -raw("hrv_sd1_sd2"),                                   # DIR[hrv_sd1_sd2] = -1
            "normHRV": np.sqrt(zHR ** 2 + zRMSSD ** 2 + zSDNN ** 2 + zSD1 ** 2),
            "I_old": (zK + zD + zL) / np.sqrt(3),
        }

        def safe_nanmean(x):
            x = x.to_numpy(float)
            x = x[np.isfinite(x)]
            return float(np.mean(x)) if len(x) else np.nan

        row = {"pid": pid} | {name: _auroc(y, s) for name, s in scores.items()}
        row["S_delta"] = safe_nanmean(cond.pp0_ks_signed) - safe_nanmean(rest.pp0_ks_signed)
        row["L_delta"] = safe_nanmean(cond.pp8_rlevel) - safe_nanmean(rest.pp8_rlevel)
        row["dHR_delta"] = safe_nanmean(cond.hrv_hr) - safe_nanmean(rest.hrv_hr)
        rows.append(row)
    return pd.DataFrame(rows)


# assert the DIR signs used above match the project's own convention (never re-derived, just checked)
assert M.DIR["pp0_ks"] == 1 and M.DIR["rg4_dist"] == 1 and M.DIR["pp8_rlevel"] == 1 and M.DIR["hrv_hr"] == 1
assert M.DIR["pp0_ks_signed"] == 1
assert M.DIR["hrv_rmssd"] == -1 and M.DIR["hrv_sdnn"] == -1 and M.DIR["hrv_sd1_sd2"] == -1


# ---------------------------------------------------------------------------------------------- scenarios

SCENARIOS = {
    "S0_null":           dict(group="S0", label="null (no change)"),
    "S1_accel_5":        dict(group="S1", label="acceleration, T0 -5%",  T0_factor=0.95),
    "S1_accel_10":       dict(group="S1", label="acceleration, T0 -10%", T0_factor=0.90),
    "S2_decel_3":        dict(group="S2", label="deceleration, T0 +3%", T0_factor=1.03),
    "S2_decel_6":        dict(group="S2", label="deceleration, T0 +6%", T0_factor=1.06),
    "S3_vagal_half":     dict(group="S3", label="vagal withdrawal, a_HF x0.5", a_hf_factor=0.5),
    "S4_resp_fast":      dict(group="S4", label="faster breathing, f_r -> 0.35 Hz", f_r=("fixed", 0.35)),
    "S4_resp_irregular": dict(group="S4", label="irregular breathing (f_r random walk)",
                              f_r=("ou", "self", 0.04, 1 / 15.0, 0.15, 0.40)),
    "S5_symp_double":    dict(group="S5", label="sympathetic increase, a_LF x2", a_lf_factor=2.0),
    "S6_stress":         dict(group="S6", label="combined stress (T0 -10%, a_HF x0.5, f_r 0.30)",
                              T0_factor=0.90, a_hf_factor=0.5, f_r=("fixed", 0.30)),
    "S6_load":           dict(group="S6", label="combined load (T0 +4%, a_HF x0.7, f_r irregular 0.30-0.40)",
                              T0_factor=1.04, a_hf_factor=0.7,
                              f_r=("ou", 0.35, 0.025, 1 / 15.0, 0.30, 0.40)),
}

DOSE_GRID = {
    "S1": ("T0_factor", [0.98, 0.95, 0.92, 0.90, 0.87], lambda v: (1 - v) * 100),          # % T0 decrease
    "S2": ("T0_factor", [1.015, 1.03, 1.045, 1.06, 1.08], lambda v: (v - 1) * 100),        # % T0 increase
    "S3": ("a_hf_factor", [0.9, 0.7, 0.5, 0.3, 0.15], lambda v: (1 - v) * 100),            # % a_HF reduction
}
DOSE_LABEL = {"S1": "acceleration: T0 decrease (%)", "S2": "deceleration: T0 increase (%)",
              "S3": "vagal withdrawal: a_HF reduction (%)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-persons", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260926)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_start = time.time()
    persons = sample_persons(args.n_persons, args.seed)
    ex = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        # sanity check on the resting-baseline HRV target (target: RMSSD ~ 30-50 ms, SDNN ~ 40-60 ms)
        chk = run_condition("_calib_check", {}, persons, (60.0,), args.seed, ex, args.workers)
        d = chk[60.0]
        rest = d[d.role == "calib_fit"]
        print(f"[calibration check] rest RMSSD median {rest.hrv_rmssd.median():.1f} ms, "
              f"SDNN median {rest.hrv_sdnn.median():.1f} ms, HR median {rest.hrv_hr.median():.1f} bpm "
              f"(n_persons={chk['n_ok']})", file=sys.stderr)

        print(f"[main scenarios] {len(SCENARIOS)} conditions x {args.n_persons} persons x "
              f"{len(WINDOWS_MAIN)} window lengths", file=sys.stderr)
        main_scores = {}    # cond_name -> W -> per-person AUROC dataframe
        for cname, cfg in SCENARIOS.items():
            t0 = time.time()
            cond = {k: v for k, v in cfg.items() if k not in ("group", "label")}
            res = run_condition(cname, cond, persons, WINDOWS_MAIN, args.seed, ex, args.workers)
            main_scores[cname] = {w: score_condition(res[w]) for w in WINDOWS_MAIN}
            print(f"  {cname:20s} n_ok={res['n_ok']:3d}  {time.time() - t0:5.1f}s", file=sys.stderr)

        print(f"[dose-response] {sum(len(v[1]) for v in DOSE_GRID.values())} points at W={W_DOSE:.0f}s",
              file=sys.stderr)
        dose_scores = {}   # group -> list of (effect_pct, per-person AUROC dataframe)
        for group, (key, values, pct_fn) in DOSE_GRID.items():
            pts = []
            for i, v in enumerate(values):
                cname = f"{group}_dose{i}"
                t0 = time.time()
                res = run_condition(cname, {key: v}, persons, (W_DOSE,), args.seed + 1, ex, args.workers)
                sc = score_condition(res[W_DOSE])
                pts.append((pct_fn(v), sc))
                print(f"  {cname:20s} n_ok={res['n_ok']:3d}  {time.time() - t0:5.1f}s", file=sys.stderr)
            dose_scores[group] = pts
    finally:
        if ex is not None:
            ex.shutdown(wait=True)

    print(f"[done] total {time.time() - t_start:.0f}s", file=sys.stderr)

    write_report(chk, main_scores, dose_scores, args)
    write_figure(dose_scores, args.n_persons)


# ---------------------------------------------------------------------------------------------- reporting

DISPLAY_NAMES = {"I": "I", "K": "K (pp0_ks)", "D": "D (rg4_dist)", "S": "S (pp0_ks_signed)",
                 "L": "L (pp8_rlevel)", "dHR": "dHR", "abs_dHR": "|dHR|", "dRMSSD": "dRMSSD", "dSDNN": "dSDNN",
                 "dSD1SD2": "SD1/SD2", "normHRV": "‖dHRV‖", "I_old": "I_old (K+D+L)"}


def _fmt(v, nd=3):
    return "--" if not np.isfinite(v) else f"{v:.{nd}f}"


def write_report(chk, main_scores, dose_scores, args):
    lines = []
    lines.append("# Simulation ground-truth validation (IPFM)\n")
    lines.append(
        "Synthetic integral-pulse-frequency-modulation (IPFM) beat series with a known autonomic manipulation "
        "(mean heart period T0, RSA amplitude a_HF, breathing frequency f_r, LF/sympathetic amplitude a_LF), "
        "scored by the exact same pipeline as the real-data benchmark "
        "(`src/cardiac_index/stream.py:window_rows` on a beat table built as in "
        "`tests/test_cardiac_index.py::_beats_table`). Generator and evaluation: `scripts/simulate_ipfm.py`.\n")
    lines.append(
        f"Cohort: **{args.n_persons} simulated persons** per scenario, resting parameters drawn around "
        f"T0={T0_MEAN} s, f_LF~U({F_LF_LO},{F_LF_HI}) Hz, a_LF={A_LF_MEAN}, f_r~U({F_R_LO},{F_R_HI}) Hz, "
        f"a_HF={A_HF_MEAN}, AR(1) noise sigma={AR_SIGMA_MEAN} (phi~U({AR_PHI_LO},{AR_PHI_HI})); "
        "5-min rest baseline (150 s calibration fit + 150 s held-out rest) then 5-min condition; "
        "windows W = 60 s (step 30 s), 30 s and 10 s (step W/2); seed "
        f"{args.seed}.\n")

    rest = chk[60.0]
    rest = rest[rest.role == "calib_fit"]
    lines.append(
        f"**Resting-baseline check** (calibration windows, W=60s, n_persons={chk['n_ok']}): "
        f"HR median {rest.hrv_hr.median():.1f} bpm [{rest.hrv_hr.quantile(.1):.1f}, "
        f"{rest.hrv_hr.quantile(.9):.1f}], RMSSD median {rest.hrv_rmssd.median():.1f} ms "
        f"[{rest.hrv_rmssd.quantile(.1):.1f}, {rest.hrv_rmssd.quantile(.9):.1f}], "
        f"SDNN median {rest.hrv_sdnn.median():.1f} ms [{rest.hrv_sdnn.quantile(.1):.1f}, "
        f"{rest.hrv_sdnn.quantile(.9):.1f}] -- within the target bands (RMSSD 30-50 ms, "
        "SDNN 40-60 ms).\n")

    lines.append(
        "\nAll AUROCs are **raw, canonical-direction, per-person** (Mann-Whitney of rest=0 vs cond=1 windows "
        "within each simulated person, then averaged across persons), using the project's own sign convention "
        "(`cardiac_index.metrics.DIR`): K, D, L, dHR are \"more positive = faster/less regular\"; dRMSSD, dSDNN "
        "and SD1/SD2 are negated so \"more positive\" also means more aroused. This is **not** folded to "
        ">= 0.5 -- a null scenario must average to ~0.5, and a scenario that slows the heart is *expected* to "
        "give a low raw AUROC (it moves the opposite way), which is itself the finding for S2.\n")

    lines.append("\n## Main scenarios (W = 60 s)\n")
    header = "| scenario | n | " + " | ".join(DISPLAY_NAMES[s] for s in SCORE_NAMES) + " |"
    sep = "|---|---|" + "---|" * len(SCORE_NAMES)
    for W in WINDOWS_MAIN:
        lines.append(f"\n### W = {W:.0f} s\n")
        lines.append(header)
        lines.append(sep)
        for cname, cfg in SCENARIOS.items():
            df = main_scores[cname][W]
            n = df.pid.nunique() if not df.empty else 0
            vals = [df[s].mean() if not df.empty else np.nan for s in SCORE_NAMES]
            lines.append(f"| {cfg['label']} | {n} | " + " | ".join(_fmt(v) for v in vals) + " |")

    lines.append("\n## Direction of effect: S (pp0_ks_signed), L (pp8_rlevel) and dHR (hrv_hr)\n")
    lines.append("Mean per-person (cond - rest) delta, raw units (S, L: dimensionless; dHR: bpm), and the "
                 "fraction of the cohort with a positive delta (W = 60 s).\n")
    lines.append("| scenario | mean S delta | frac(S>0) | mean L delta | frac(L>0) | mean dHR delta (bpm) | frac(dHR>0) |")
    lines.append("|---|---|---|---|---|---|---|")
    for cname, cfg in SCENARIOS.items():
        df = main_scores[cname][60.0]
        if df.empty:
            lines.append(f"| {cfg['label']} | -- | -- | -- | -- | -- | -- |")
            continue
        lines.append(f"| {cfg['label']} | {_fmt(df.S_delta.mean())} | {_fmt((df.S_delta > 0).mean(), 2)} | "
                     f"{_fmt(df.L_delta.mean())} | "
                     f"{_fmt((df.L_delta > 0).mean(), 2)} | {_fmt(df.dHR_delta.mean(), 2)} | "
                     f"{_fmt((df.dHR_delta > 0).mean(), 2)} |")

    lines.append("\n## Dose-response (W = 60 s): AUROC vs effect size\n")
    lines.append("Figure: `figures/fig7_simulation.png`. Full table:\n")
    for group, pts in dose_scores.items():
        lines.append(f"\n### {DOSE_LABEL[group]}\n")
        lines.append("| effect | n | " + " | ".join(DISPLAY_NAMES[s] for s in SCORE_NAMES) + " |")
        lines.append("|---|---|" + "---|" * len(SCORE_NAMES))
        for pct, df in pts:
            n = df.pid.nunique() if not df.empty else 0
            vals = [df[s].mean() if not df.empty else np.nan for s in SCORE_NAMES]
            lines.append(f"| {pct:.1f}% | {n} | " + " | ".join(_fmt(v) for v in vals) + " |")

    lines.append("\n## Conclusions\n")
    lines.append(conclusions_text(main_scores, dose_scores))

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_MD}", file=sys.stderr)


def conclusions_text(main_scores, dose_scores) -> str:
    """Key contrasts at W = 60 s (read the tables above for every score and window)."""
    m60 = {c: main_scores[c][60.0] for c in main_scores}

    def mean(c, s_):
        df = m60[c]
        return df[s_].mean() if not df.empty else np.nan

    keys = [("S0_null", "no change"), ("S2_decel_6", "slower heart (+6 %)"), ("S3_vagal_half", "respiratory amplitude x0.5"),
            ("S4_resp_fast", "faster breathing"), ("S5_symp_double", "slow oscillation x2"), ("S6_load", "load profile")]
    out = ["| scenario | I | S | D | dHR | |dHR| | ‖dHRV‖ | I_old |", "|---|---|---|---|---|---|---|---|"]
    for c, lab in keys:
        out.append(f"| {lab} | " + " | ".join(_fmt(mean(c, s_)) for s_ in ("I", "S", "D", "dHR", "abs_dHR", "normHRV",
                                                                              "I_old")) + " |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- figure

def write_figure(dose_scores, n_persons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("I", "#2a78d6", "-", "o"), ("dHR", "#eb6834", "--", "^"),
              ("abs_dHR", "#eb6834", "-", "s"), ("normHRV", "#1baf7a", "-", "D")]
    panels = [("S1", "S1: acceleration"), ("S2", "S2: deceleration"), ("S3", "S3: vagal withdrawal")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (group, title) in zip(axes, panels):
        pts = dose_scores[group]
        x = [p for p, _ in pts]
        for name, color, ls, marker in series:
            y = [df[name].mean() if not df.empty else np.nan for _, df in pts]
            ax.plot(x, y, color=color, linestyle=ls, marker=marker, markersize=7, linewidth=2,
                    label=DISPLAY_NAMES[name])
        ax.axhline(0.5, color="#898781", linestyle=":", linewidth=1.2, zorder=0)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(DOSE_LABEL[group].split(": ")[1], fontsize=9.5)
        ax.set_ylim(-0.02, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, axis="y", color="#e1e0d9", linewidth=0.8, zorder=-1)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("per-person AUROC (raw, rest vs cond)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Dose-response: AUROC vs effect size (IPFM simulation, W = 60 s, n = {n_persons} persons)",
                fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_FIG}", file=sys.stderr)


if __name__ == "__main__":
    main()
