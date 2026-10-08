"""Iteration 7 data layer: window time series of the new index and the HR/HRV scores for every corpus, and resting
baseline descriptors of every calibration unit.

Index (iteration 6): I = (K~ + D~ + S~)/sqrt(3), rest-calibrated scaling (rest_scale.py: spreads of held-out rest
departures, median over donor corpora outside the held-out corpus family). Windows come from tag `paper3` (first beat
channel). Folds are kept: every window appears once per cross-fitting fold in which it was scored, so every
comparison can be made within a fold (held-out rest of that fold vs task windows scored by the same model).

Population reference of the 0-100 score (iter7_scoring.py): for every headline dataset T, the held-out resting windows
of the datasets outside T's family, scored in T's frame (T's leave-one-family-out scale and rest constants), so that
no data of T's family enter the reference, not even through a donor's own constants.

Outputs (RUNS/iter7):
    win_W{W}.parquet   one row per (unit, fold, rec, t0, role, name): scores + raw HR / RMSSD + condition metadata
    ref_W{W}.parquet   donor resting windows in every headline dataset's frame (column `target`)
    units.parquet      one row per calibration unit: resting descriptors from the calibration beats

    python scripts/iter7_data.py --windows 10 30 60 120
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import iter6_eval as E  # noqa: E402
import rest_scale as RS  # noqa: E402

E.TAG = "paper3"
PN, X, M = E.PN, E.PN.X, E.M
RUNS = Path("runs")
OUT = RUNS / "iter7"
META = ["corpus", "participant", "unit", "channel", "modality", "site", "rec", "t0", "role", "construct", "level",
        "name"]
COMP = {"K": "pp0_ks", "D": "rg4_dist", "S": "pp0_ks_signed", "L": "pp8_rlevel"}
H = ["H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4", "H_HRV", "H_RMSSD", "H_SDNN", "H_BAE"]
REF_SCORES = ["K", "D", "S", "I", "I_old", "H_HR", "H_absHR", "H_dep4"]     # scores given a 0-100 reference


def frame_scores(z: pd.DataFrame, W: int, frame: str) -> dict:
    """Components, index and comparators of the windows z = X.load_z(..., frame=frame), all in the frame of dataset
    `frame` (its leave-one-family-out scale constants and rest units)."""
    rc = RS.rest_components(z, E.TAG, W, frame, COMP)
    out = {k: rc[k].to_numpy(float) for k in COMP}
    out["I"] = (out["K"] + out["D"] + out["S"]) / np.sqrt(3)
    cs = X.all_cands(z)
    g = lambda col: z[col].to_numpy(float) if col in z else np.full(len(z), np.nan)  # noqa: E731
    cs["H_RMSSD"], cs["H_SDNN"] = g("hrv_rmssd"), g("hrv_sdnn")                       # as paper_numbers.scores
    out["I_old"] = np.asarray(cs["I_KSA"], float)
    for h in H:
        out[h] = np.asarray(cs[h], float)
    return out


def corpus_windows(W: int, c: str) -> pd.DataFrame | None:
    X.M.SCALE_MODE = "global"
    z = X.load_z(E.TAG, W, c, scale_mode="global")
    if z is None or z.empty:
        return None
    z = z.reset_index(drop=True)
    raw = X.raw(E.TAG, W, c)
    out = z[[m for m in META if m in z.columns] + ["fold", "n_beats", "art_frac"]].copy()
    for k, v in frame_scores(z, W, c).items():
        out[k] = v
    out["hr_bpm"] = raw["hrv_hr"].to_numpy(float)
    out["rmssd_ms"] = raw["hrv_rmssd"].to_numpy(float)
    out["W"] = W
    return out


def reference_windows(W: int, target: str) -> pd.DataFrame:
    """Held-out resting windows of every dataset outside the target's family, scored in the target's frame."""
    warnings.simplefilter("ignore")
    X.M.SCALE_MODE = "global"
    parts = []
    for d in X.CONDS:
        if not X.donor(d, target):
            continue
        z = X.load_z(E.TAG, W, d, scale_mode="global", frame=target)
        if z is None or not (z.role == "rest").any():
            continue
        z = z.reset_index(drop=True)
        r = (z.role == "rest").to_numpy()
        part = z.loc[r, [m for m in META if m in z.columns] + ["fold"]].copy()
        for k, v in frame_scores(z, W, target).items():
            if k in REF_SCORES:
                part[k] = v[r]
        parts.append(part.assign(target=target))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def unit_descriptors() -> pd.DataFrame:
    """Resting descriptors from the calibration beats of fold 0 (the first half of each baseline)."""
    from src.cardiac_index import intervals as I, pointprocess as PP
    rows = []
    for f in sorted((RUNS / "stream_beats").glob("*.parquet")):
        if "__" in f.stem:
            continue
        c = f.stem
        b = pd.read_parquet(f, columns=["rec", "t", "rr", "valid", "seg", "unit", "participant", "channel", "fold",
                                        "calib_s_used", "calib_borrowed"])
        sp = pd.read_parquet(RUNS / "stream_beats" / f"{c}__spans.parquet")
        first = b.groupby("unit").channel.first()
        for (unit, ch), g in b[b.fold == 0].groupby(["unit", "channel"], sort=False):
            if ch != first[unit]:
                continue
            cal = sp[(sp.unit == unit) & (sp.channel == ch) & (sp.fold == 0) & (sp.role == "calib_fit")]
            sel = np.zeros(len(g), bool)
            for r in cal.itertuples():
                sel |= (g.rec.to_numpy() == r.rec) & (g.t.to_numpy() >= r.t0) & (g.t.to_numpy() < r.t1)
            gg = g[sel & g.valid.to_numpy(bool)]
            if len(gg) < 40:
                continue
            rr = gg.rr.to_numpy(float)
            d = np.concatenate([np.diff(s.rr.to_numpy(float)) for _, s in gg.groupby("seg") if len(s) > 1] or
                               [np.empty(0)])
            mu = float(np.mean(rr))
            lam = float(len(rr) / np.sum(1.0 / rr - 1.0 / mu))
            # AR(8) persistence of the resting intervals (sum of history coefficients), ordinary least squares
            Xs, ys = [], []
            for _, s in gg.groupby("seg"):
                v = s.rr.to_numpy(float)
                if len(v) > 12:
                    Xs.append(np.lib.stride_tricks.sliding_window_view(v, 9)[:, :8])
                    ys.append(v[8:])
            pers = np.nan
            if Xs:
                Xm, yv = np.concatenate(Xs), np.concatenate(ys)
                Xm = np.c_[np.ones(len(Xm)), Xm]
                th = np.linalg.lstsq(Xm, yv, rcond=None)[0]
                pers = float(np.sum(th[1:]))
            rows.append({"corpus": c, "unit": unit, "participant": g.participant.iloc[0], "channel": ch,
                         "calib_s": float(g.calib_s_used.iloc[0]), "calib_borrowed": bool(g.calib_borrowed.iloc[0]),
                         "rest_hr": 60.0 / mu, "rest_sdnn": float(np.std(rr, ddof=1)) * 1000,
                         "rest_rmssd": float(np.sqrt(np.mean(d ** 2))) * 1000 if len(d) > 3 else np.nan,
                         "rest_cv": float(np.std(rr) / mu), "rest_ig_cv": float(np.sqrt(mu / lam)),
                         "rest_ar_persistence": pers, "rest_n_beats": int(len(rr))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 30, 60, 120])
    ap.add_argument("--no-units", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for W in a.windows:
        parts = []
        for c in X.CONDS:
            d = corpus_windows(W, c)
            if d is not None:
                parts.append(d)
                print(f"W{W} {c}: {len(d)} rows", flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(OUT / f"win_W{W}.parquet", index=False)
        targets = [c for c in X.CONDS if X.headline(c)]
        with ProcessPoolExecutor(a.workers) as ex:
            refs = list(ex.map(reference_windows, [W] * len(targets), targets))
        ref = pd.concat([r for r in refs if len(r)], ignore_index=True)
        ref["participant"] = ref.participant.astype(str)
        ref.to_parquet(OUT / f"ref_W{W}.parquet", index=False)
        print(f"W{W} reference: {len(ref)} rows for {ref.target.nunique()} targets", flush=True)
    if not a.no_units:
        u = unit_descriptors()
        u.to_parquet(OUT / "units.parquet", index=False)
        print("units:", len(u))


if __name__ == "__main__":
    main()
