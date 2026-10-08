"""Causal beat-by-beat index (src/cardiac_index/online.py) over all stream beat tables, stored at 1 Hz.

    TMPDIR=runs/tmp nice -n 15 python scripts/run_online.py \
        --taus 10 30 60 [--smooth 20] [--root online] [--workers 4] [CORPUS ...]

Output: runs/<root>/tau<tau>/<corpus>.parquet (root "online" by default), one row
per (unit, channel, fold, rec, second of the true 1 Hz grid, see online.py; smoothed with --smooth s, 20 by
default): raw components K, D, S, L, hr, rmssd, sdnn, their calibration-standardised versions z_* (median / IQR of the
unit's calibration-part seconds, directions fixed a priori), span labels, and two indices:
    I      = (K~ + D~ + S~)/sqrt(3), the manuscript index: each component's departure from the unit's calibration
             median divided by its population rest spread (median over the donor datasets outside the dataset's family
             of the median unit-fold robust SD of held-out resting seconds; as rest_scale.py for windows). Written by
             the post-pass (--post, run automatically after scoring), which needs every corpus.
    I_old  = (zK + zD + zL)/sqrt(3), the earlier formulation.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.cardiac_index import online as O  # noqa: E402

RUNS = Path("runs")
DIRS = {"K": 1, "D": 1, "S": 1, "L": 1, "hr": 1, "rmssd": -1, "sdnn": -1}
KEYS = ["unit", "channel", "fold"]
COMP = ["K", "D", "S"]
MIN_REST = 4


def standardise(o: pd.DataFrame) -> pd.DataFrame:
    cal = o[o.role == "calib_fit"]
    for k, d in DIRS.items():
        x = o[k].astype(float)
        if k in ("rmssd", "sdnn"):
            x = np.log(x.clip(lower=1e-4))
        c = x[cal.index]
        med = c.median()
        iqr = (c.quantile(0.75) - c.quantile(0.25)) / 1.349
        sd = c.std()
        s = iqr if iqr > 1e-6 else (sd if sd > 1e-6 else np.nan)
        o[f"z_{k}"] = d * (x - med) / s
    o["I_old"] = (o.z_K + o.z_D + o.z_L) / np.sqrt(3)
    return o


def centred(o: pd.DataFrame) -> np.ndarray:
    """K, D, S minus the unit-channel-fold's calibration median (raw units)."""
    cen = o[o.role == "calib_fit"].groupby(KEYS)[COMP].median()
    idx = pd.MultiIndex.from_frame(o[KEYS])
    return o[COMP].to_numpy(float) - cen.reindex(idx).to_numpy(float)


def frame_constants(tau: float, target: str, root: str = "online") -> pd.Series:
    """Rest-spread constants of `target`: median over the datasets outside its family (written by rest_index)."""
    sys.path.insert(0, str(REPO / "scripts"))
    import xeval as X
    t = pd.read_csv(RUNS / root / f"tau{int(tau)}" / "_rest_spreads.csv", index_col=0)
    return t.loc[[c for c in t.index if X.donor(c, target)]].median()


def rest_reference(tau: float, target: str, root: str = "online") -> pd.DataFrame:
    """Population reference of the 0-100 score of `target`: the held-out resting seconds (first channel) of every
    dataset outside its family, with the index computed in the target's frame (its constants), so that no data of the
    target's family enter the reference. Columns corpus, participant, I."""
    sys.path.insert(0, str(REPO / "scripts"))
    import xeval as X
    R = frame_constants(tau, target, root)[COMP].to_numpy(float)
    parts = []
    for f in sorted((RUNS / root / f"tau{int(tau)}").glob("*.parquet")):
        if not X.donor(f.stem, target):
            continue
        o = pd.read_parquet(f, columns=KEYS + ["corpus", "participant", "role"] + COMP)
        o = o[o.channel == o.channel.iloc[0]].reset_index(drop=True)
        i = (centred(o) / R).sum(axis=1) / np.sqrt(3)
        r = (o.role == "rest").to_numpy() & np.isfinite(i)
        if r.any():
            parts.append(pd.DataFrame({"corpus": f.stem, "participant": o.participant.astype(str).to_numpy()[r],
                                       "I": i[r]}))
    return pd.concat(parts, ignore_index=True)


def rest_index(tau: float, root: str = "online") -> None:
    """Post-pass: the manuscript index with population rest-spread constants (see the module docstring)."""
    sys.path.insert(0, str(REPO / "scripts"))
    import xeval as X
    d = RUNS / root / f"tau{int(tau)}"
    files = sorted(d.glob("*.parquet"))
    spreads = {}
    for f in files:
        o = pd.read_parquet(f, columns=KEYS + ["role"] + COMP)
        o = o[o.channel == o.channel.iloc[0]].reset_index(drop=True)          # first channel, as for windows
        x = pd.DataFrame(centred(o), columns=COMP)
        r = x[(o.role == "rest").to_numpy()].assign(**{k: o.loc[o.role == "rest", k].to_numpy() for k in KEYS})
        if r.empty:
            continue
        g = r.groupby(KEYS)[COMP]
        sp = ((g.quantile(0.75) - g.quantile(0.25)) / 1.349).where(g.count() >= MIN_REST)
        sp = sp.where(sp > 1e-9)
        if sp.notna().any().any():
            spreads[f.stem] = sp.median()
    t = pd.DataFrame(spreads).T
    for f in files:
        o = pd.read_parquet(f)
        R = t.loc[[c for c in t.index if X.donor(c, f.stem)]].median()
        x = centred(o) / R[COMP].to_numpy(float)
        o["I"] = x.sum(axis=1) / np.sqrt(3)
        o.to_parquet(f, index=False)
    t.to_csv(d / "_rest_spreads.csv")
    print(f"tau {tau}: rest-spread constants from {len(t)} corpora", flush=True)


def _job(beats: pd.DataFrame, spans: pd.DataFrame, tau: float, smooth: float) -> pd.DataFrame:
    warnings.simplefilter("ignore")
    # true 1 Hz grid with staleness, warm-up and coverage gates, then the causal display smoothing (online.py)
    o = O.online_unit(beats, spans, tau, smooth=smooth)
    if o.empty or not (o.role == "calib_fit").any():
        return pd.DataFrame()
    o = standardise(o)
    ident = {k: beats[k].iloc[0] for k in ("corpus", "participant", "unit", "channel", "modality", "site", "fold",
                                           "n_folds")}
    return o.assign(**ident)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*")
    ap.add_argument("--taus", type=float, nargs="+", default=[10, 30, 60])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--post", action="store_true", help="only run the post-pass (index with rest constants)")
    ap.add_argument("--smooth", type=float, default=20.0,
                    help="causal EMA time constant (s) applied on the 1 Hz grid to every quantity; 0 disables")
    ap.add_argument("--root", default="online", help="output directory under the runs folder")
    a = ap.parse_args()
    if a.post:
        for tau in a.taus:
            rest_index(tau, a.root)
        return
    bdir = RUNS / "stream_beats"
    corpora = a.corpora or sorted(p.stem for p in bdir.glob("*.parquet") if "__" not in p.stem)
    for corpus in corpora:
        t0 = time.time()
        b = pd.read_parquet(bdir / f"{corpus}.parquet")
        s = pd.read_parquet(bdir / f"{corpus}__spans.parquet")
        groups = [(k, g) for k, g in b.groupby(KEYS)]
        sg = {k: g for k, g in s.groupby(KEYS)}
        for tau in a.taus:
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(_job, [g for _, g in groups], [sg.get(k, s.iloc[:0]) for k, _ in groups],
                                  [tau] * len(groups), [a.smooth] * len(groups), chunksize=4))
            res = [r for r in res if len(r)]
            if not res:
                continue
            out = RUNS / a.root / f"tau{int(tau)}"
            out.mkdir(parents=True, exist_ok=True)
            df = pd.concat(res, ignore_index=True)
            df["level"] = pd.to_numeric(df["level"], errors="coerce")
            df.to_parquet(out / f"{corpus}.parquet", index=False)
        print(f"{corpus}: {len(groups)} unit-channel-folds, {time.time() - t0:.0f}s", flush=True)
    for tau in a.taus:
        rest_index(tau, a.root)


if __name__ == "__main__":
    main()
