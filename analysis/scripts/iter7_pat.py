"""Iteration 7 (corrected after review): pulse arrival time (PAT) from simultaneous ECG and PPG beat series.

PAT of a pulse = PPG systolic-peak time minus the time of the R peak it belongs to. Pairing is one-to-one and local:
each valid R peak takes at most one PPG peak, the first one 80-600 ms after it that comes before the next R peak;
pairs whose R-R or pulse-pulse interval is invalid are dropped. ECG-to-peak delay is not the pre-ejection period (it
adds vascular transit and the peak's position on the upstroke), so no sympathetic interpretation is made.

Controls against a pairing artefact: (i) clock-shift surrogates, the PPG time axis shifted by 5.37 s (not a whole
number of beats) and run through the identical matcher, which destroys the true R-to-pulse relation but keeps the
local heart-rate trajectory; (ii) heart-rate-matched AUROC, task vs rest windows of the same person whose heart rates
differ by at most 2 bpm (does PAT still separate them when HR does not?).

Reference: per cross-fitting fold, the median and robust SD of window PAT over that fold's calibration windows only;
held-out rest windows of the fold (never part of its reference) vs task windows scored in the same fold.

    python scripts/iter7_pat.py --window 30
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402
import xeval as X  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

CORPORA = ["MAUS", "ADABASE", "Simultaneous_CogPhysLoad", "CASE", "CLAS", "WESAD", "VerBIO", "PPG-DaLiA", "WAUC_MULES"]
SHIFT = 5.37


def pair(e: np.ndarray, q: np.ndarray, lo: float = 0.08, hi: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one: for each R peak e[i], the first PPG peak in [e[i] + lo, min(e[i] + hi, e[i+1])). Returns the PPG
    peak times and the PAT values."""
    j = np.searchsorted(q, e + lo)
    ok = j < len(q)
    j = np.where(ok, j, 0)
    nxt = np.r_[e[1:], np.inf]
    cand = q[j]
    ok &= (cand < e + hi) & (cand < nxt)
    # one-to-one: a PPG peak claimed by two R peaks keeps the later R peak (the shorter, physiological delay)
    jj, ee = j[ok], e[ok]
    keep = np.r_[jj[1:] != jj[:-1], True]
    return q[jj[keep]], (q[jj[keep]] - ee[keep])


def pat_series(c: str, chans: list[dict], shift: float = 0.0) -> pd.DataFrame:
    ecg = [ch["ch"] for ch in chans if ch["modality"] == "ecg"]
    ppg = [ch for ch in chans if ch["modality"] == "ppg"]
    if not ecg or not ppg:
        return pd.DataFrame()
    b = pd.read_parquet(C.RUNS / "stream_beats" / f"{c}.parquet",
                        columns=["rec", "t", "rr", "valid", "seg", "unit", "channel", "fold"])
    b = b[b.fold == 0]
    out = []
    for p in ppg:
        for (unit, rec), g in b[b.channel.isin([ecg[0], p["ch"]])].groupby(["unit", "rec"]):
            e = np.sort(g[(g.channel == ecg[0]) & g.valid].t.to_numpy())
            q = np.sort(g[(g.channel == p["ch"]) & g.valid].t.to_numpy()) + shift
            if len(e) < 50 or len(q) < 50:
                continue
            tq, pat = pair(e, q)
            out.append(pd.DataFrame({"unit": unit, "rec": rec, "ppg": p["ch"], "site": p["site"], "t": tq - shift,
                                     "pat": pat, "n_ppg": len(q)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def window_pat(g: pd.DataFrame, pg: pd.DataFrame, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Median PAT and pairing coverage (paired pulses / beats in the window) for every window row of g."""
    med = np.full(len(g), np.nan)
    cov = np.full(len(g), np.nan)
    pos = {k: i for i, k in enumerate(g.index)}
    for (unit, rec), idx in g.groupby(["unit", "rec"]).groups.items():
        pp = pg[(pg.unit == unit) & (pg.rec == rec)]
        if pp.empty:
            continue
        tt = pp.t.to_numpy()
        o = np.argsort(tt)
        tt, pv = tt[o], pp.pat.to_numpy()[o]
        t0s = g.loc[idx, "t0"].to_numpy()
        lo, hi = np.searchsorted(tt, t0s), np.searchsorted(tt, t0s + W)
        nb = g.loc[idx, "n_beats"].to_numpy(float)
        ii = [pos[k] for k in idx]
        med[ii] = [np.median(pv[a:b]) if b - a >= 8 else np.nan for a, b in zip(lo, hi)]
        cov[ii] = (hi - lo) / np.maximum(nb, 1)
    return med, cov


def hr_matched_auc(du: pd.DataFrame, s: str, tol: float = 2.0) -> float:
    """AUROC of score s over (task, rest) window pairs of one unit-fold whose HR differs by <= tol bpm."""
    r, t = du[du.y == 0], du[du.y == 1]
    if len(r) < 3 or len(t) < 3:
        return np.nan
    dh = np.abs(t.hr_bpm.to_numpy()[:, None] - r.hr_bpm.to_numpy()[None, :]) <= tol
    if dh.sum() < 10:
        return np.nan
    a, b = t[s].to_numpy()[:, None], r[s].to_numpy()[None, :]
    wins = ((a > b) + 0.5 * (a == b))[dh]
    return float(wins.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    a = ap.parse_args()
    W = a.window
    chans = yaml.safe_load((REPO / "configs/benchmark/beat_channels.yaml").read_text())
    w = C.windows(W)
    res, rows, qc = {}, [], []
    for c in CORPORA:
        real = pat_series(c, chans[c])
        if real.empty:
            continue
        surr = pat_series(c, chans[c], shift=SHIFT)
        for ppg, pg in real.groupby("ppg"):
            ps = surr[surr.ppg == ppg]
            q = pg.groupby("unit").pat.agg(["median", lambda v: v.quantile(0.75) - v.quantile(0.25)])
            g = w[w.corpus == c].copy()
            g["pat"], g["cov"] = window_pat(g, pg, W)
            g["pat_s"], _ = window_pat(g, ps, W)
            # fold-specific reference: calibration windows of the same fold only
            cal = g[g.role == "calib_fit"].groupby(["unit", "fold"])
            for col, out in (("pat", "dPAT"), ("pat_s", "dPAT_s")):
                med = cal[col].median()
                sd = ((cal[col].quantile(0.75) - cal[col].quantile(0.25)) / 1.349).clip(lower=1e-3)
                key = pd.MultiIndex.from_frame(g[["unit", "fold"]])
                g[out] = -(g[col].to_numpy() - med.reindex(key).to_numpy()) / sd.reindex(key).to_numpy()
                g[f"abs_{out}"] = g[out].abs()
            con = (X.CONDS.get(c, {}).get("primary") or [None])[0]
            rec_q = {"corpus": c, "ppg": ppg, "site": pg.site.iloc[0], "units": len(q),
                     "pat_median_ms": 1000 * q["median"].median(), "within_unit_iqr_ms": 1000 * q.iloc[:, 1].median(),
                     "coverage_rest": float(g[g.role == "rest"]["cov"].median())}
            if con:
                tk = g[(g.role == "cond") & (g.construct == con)]
                rec_q["coverage_task"] = float(tk["cov"].median())
                rec_q["share_units_shorter_pat_in_task"] = float((tk.groupby("unit").dPAT.median() > 0).mean())
            qc.append(rec_q)
            if not con or not X.headline(c):
                continue
            sc = ["I", "H_HR", "H_dep4", "dPAT", "abs_dPAT", "dPAT_s", "abs_dPAT_s"]
            d = g[(g.role == "rest") | ((g.role == "cond") & (g.construct == con))].copy()
            d["y"] = (d.role == "cond").astype(int)
            d = d.dropna(subset=sc + ["hr_bpm"])                                   # one joint window mask
            for (u, f), du in d.groupby(["unit", "fold"]):
                if du.y.nunique() < 2:
                    continue
                r = {"corpus": c, "ppg": ppg, "construct": con, "unit": u, "fold": f,
                     "participant": str(du.participant.iloc[0])}
                for s in sc:
                    r[s] = M._auc(du.y.to_numpy(), du[s].to_numpy(float))
                for s in ("I", "H_HR", "dPAT", "abs_dPAT", "dPAT_s", "abs_dPAT_s"):
                    r[f"{s}|hr_matched"] = hr_matched_auc(du, s)
                rows.append(r)
    qc = pd.DataFrame(qc)
    print("\n== PAT quality (one-to-one pairing)")
    print(qc.round(2).to_string(index=False))
    t = pd.DataFrame(rows)
    per_unit = t.groupby(["construct", "corpus", "ppg", "participant", "unit"]).mean(numeric_only=True).reset_index()
    cols = [c for c in per_unit.columns if c not in ("construct", "corpus", "ppg", "participant", "unit", "fold")]
    summ = []
    for (con, c, ppg), g in per_unit.groupby(["construct", "corpus", "ppg"]):
        cb = C.corpus_boot(g.assign(corpus=c), cols, B=1000)
        summ.append({"construct": con, "corpus": c, "ppg": ppg, "units": len(g),
                     **{k: cb.loc[k, "est"] for k in cols},
                     **{f"{k}_lo": cb.loc[k, "lo"] for k in ("dPAT", "abs_dPAT", "dPAT|hr_matched")},
                     **{f"{k}_hi": cb.loc[k, "hi"] for k in ("dPAT", "abs_dPAT", "dPAT|hr_matched")}})
    s = pd.DataFrame(summ)
    print(f"\n== detection, W{W}: per-unit AUROC (fold-specific PAT reference, joint windows); _s = clock-shifted "
          f"surrogate; |hr_matched = task vs rest windows with |ΔHR| <= 2 bpm")
    show = ["corpus", "ppg", "units", "I", "H_HR", "H_dep4", "dPAT", "dPAT_lo", "dPAT_hi", "abs_dPAT", "dPAT_s",
            "abs_dPAT_s", "I|hr_matched", "H_HR|hr_matched", "dPAT|hr_matched", "dPAT|hr_matched_lo",
            "dPAT|hr_matched_hi", "dPAT_s|hr_matched", "abs_dPAT|hr_matched"]
    print(s[show].round(3).to_string(index=False))
    res["quality"] = qc.to_dict("records")
    res["detection"] = s.to_dict("records")
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"pat_W{W}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
