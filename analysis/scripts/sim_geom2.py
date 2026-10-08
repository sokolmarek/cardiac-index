"""Which physiological change does each iteration-4 geometry term see? IPFM simulator of scripts/simulate_ipfm.py,
same persons and scenarios (plus milder doses to avoid saturation), per-person AUROC rest vs condition of the raw
statistics (per-person AUROC is invariant to the per-person standardisation):
    D = ||t4|| (current), tm (spaced lags 0,1,2,4,8), tk (Toeplitz-Kahler, with power), tkr (reflection coeffs only),
    t4_mahD (rest-weighted, personal diagonal), plus HR and |dHR| for reference.

    python scripts/sim_geom2.py [--n-persons 200] [--out reports/benchmark/sim_geom2.md]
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import simulate_ipfm as SIM  # noqa: E402
from src.cardiac_index import geom2 as G, stream as S  # noqa: E402
from eval_suite import md_table  # noqa: E402

SCEN = {
    "null": {},
    "vagal x0.8": dict(a_hf_factor=0.8),
    "vagal x0.5": dict(a_hf_factor=0.5),
    "breathing faster 0.35 Hz": dict(f_r=("fixed", 0.35)),
    "breathing slower 0.12 Hz": dict(f_r=("fixed", 0.12)),
    "breathing irregular": dict(f_r=("ou", "self", 0.04, 1 / 15.0, 0.15, 0.40)),
    "sympathetic LF x1.5": dict(a_lf_factor=1.5),
    "deceleration +3%": dict(T0_factor=1.03),
    "acceleration -5%": dict(T0_factor=0.95),
    "combined load": SIM.SCENARIOS["S6_load"] | {},
    "combined stress": SIM.SCENARIOS["S6_stress"] | {},
}
WS = (10.0, 30.0)
STATS = ["D", "tm", "tk", "tkr", "t4_mahD", "HR", "absHR"]


def _auc(y, s):
    return SIM._auroc(np.asarray(y), np.asarray(s, float))


def job(args):
    pid, person, cond, name, seed = args
    warnings.simplefilter("ignore")
    cond = {k: v for k, v in cond.items() if k not in ("group", "label")}
    bt = SIM.simulate_person(person, cond, SIM._seed_for(seed, name, pid))
    built = SIM.build_beat_table(pid, bt)
    if built is None:
        return []
    beats, spans = built
    out = []
    for W in WS:
        g = pd.DataFrame(G.geom_rows(beats, spans, W))
        h = pd.DataFrame(S.window_rows(beats, spans, W))
        if g.empty or h.empty:
            continue
        m = h[["t0", "role", "hrv_hr"]].merge(g, on=["t0", "role"], how="inner")
        cal = m[m.role == "calib_fit"]
        ev = m[m.role.isin(["rest", "cond"])]
        y = (ev.role == "cond").to_numpy(int)
        r = {"scenario": name, "pid": pid, "W": W}
        for f, lab in (("t4", "D"), ("tm", "tm"), ("tk", "tk")):
            cc = [c for c in m if c.startswith(f + "_")]
            r[lab] = _auc(y, np.sqrt((ev[cc] ** 2).sum(1)))
            if f == "tk":
                r["tkr"] = _auc(y, np.sqrt((ev[cc[1:]] ** 2).sum(1)))
            if f == "t4":
                v = np.nanmean(cal[cc].to_numpy() ** 2, 0) + 1e-9
                r["t4_mahD"] = _auc(y, np.sqrt((ev[cc] ** 2 / v).sum(1)))
        hr0 = cal.hrv_hr.median()
        r["HR"] = _auc(y, ev.hrv_hr)
        r["absHR"] = _auc(y, (ev.hrv_hr - hr0).abs())
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-persons", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260926)
    ap.add_argument("--out")
    a = ap.parse_args()
    persons = SIM.sample_persons(a.n_persons, a.seed)
    jobs = [(int(p["pid"]), p, c, n, a.seed) for n, c in SCEN.items() for p in persons.to_dict("records")]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(job, jobs, chunksize=8) for r in rs]
    t = pd.DataFrame(rows).groupby(["W", "scenario"], sort=False)[STATS].mean().reset_index()
    txt = ("# Simulation: which change each geometry term sees (per-person AUROC, rest vs condition)\n\n"
           f"{a.n_persons} simulated persons (IPFM, scripts/simulate_ipfm.py). D = current AIRM m = 4; tm = spaced "
           "lags; tk = Toeplitz-Kahler incl. power; tkr = reflection coefficients only; t4_mahD = rest-weighted D.\n\n"
           + md_table(t))
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
