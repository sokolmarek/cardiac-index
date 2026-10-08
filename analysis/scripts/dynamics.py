"""Real-time dynamics of the causal index (runs/online/tau<tau>): detection, onset latency, recovery, habituation.

Scores (each standardised on the unit's calibration seconds, fixed directions): I (index), HR (dHR), |HR|,
DEP2 = ||(dHR, dRMSSD)||, DEP3 = ||(dHR, dRMSSD, dSDNN)||, all with the same exponential memory tau.

1. Settled detection: per-unit AUROC, rest seconds vs primary-construct seconds at least tau after span onset.
2. Label-free alarm: threshold = the unit's own q-quantile (default 0.95) of calibration seconds.
   false-alarm rate = share of held-out rest seconds above it; per task span (>= 90 s): detected if the score
   stays above the threshold for >= 10 s within the span; latency = time from onset to that alarm.
3. Recovery: for each primary-construct span followed by >= 120 s without another labelled condition, the
   post-task trajectory; recovered = 10-s median back below the threshold; recovery time (censored at the next
   labelled condition / end of data); share recovered by +60 / +120 / +180 s; residual elevation at +120 s.
4. Habituation: per span Spearman slope of the score over time within the span (after tau).

    python scripts/dynamics.py --tau 30 [--q 0.95] [--out reports/benchmark/dynamics_tau30.md]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from xeval import CONDS, headline  # noqa: E402
from eval_suite import md_table  # noqa: E402

RUNS = Path("runs/online")
SCORES = ["I", "HR", "absHR", "DEP2", "DEP3"]
KEYS = ["unit", "channel", "fold"]


def add_scores(o: pd.DataFrame) -> pd.DataFrame:
    o = o.copy()
    o["HR"] = o.z_hr
    o["absHR"] = o.z_hr.abs()
    o["DEP2"] = np.sqrt(o.z_hr ** 2 + o.z_rmssd ** 2)
    o["DEP3"] = np.sqrt(o.z_hr ** 2 + o.z_rmssd ** 2 + o.z_sdnn ** 2)
    return o


def auc(y, s):
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _sustained(x: np.ndarray, thr: float, k: int) -> int | None:
    """Index of the second at which x has been > thr for k consecutive seconds, i.e. the moment the alarm is confirmed
    (rows are the seconds of the 1 Hz grid; a missing second breaks the run)."""
    run = 0
    for i, a in enumerate(np.asarray(x, float) > thr):
        run = run + 1 if a else 0
        if run >= k:
            return i
    return None


RT = [15, 30, 60, 90, 120, 180, 240]


def analyse_unit(g: pd.DataFrame, con: str, tau: float, q: float, thr_mode: str = "calib") -> dict:
    cal = g[g.role == "calib_fit"]
    heldout = g[(g.role == "rest") & (g.t >= g.span_t0 + tau)]
    ref = heldout if (thr_mode == "rest" and len(heldout) >= 30) else cal
    if thr_mode == "rest" and len(heldout) < 30:
        return {"det": {}, "fa": {}, "spans": [], "rec": [], "hab": [], "curve": []}
    thr = {s: ref[s].quantile(q) for s in SCORES}
    rest_med = {s: heldout[s].median() if len(heldout) >= 30 else cal[s].median() for s in SCORES}
    out = {"det": {}, "fa": {}, "spans": [], "rec": [], "hab": [], "curve": []}
    settled = g[(g.role.isin(["rest", "cond"])) & (g.t >= g.span_t0 + tau)]
    d = settled[(settled.role == "rest") | (settled.construct == con)]
    y = (d.role == "cond").to_numpy().astype(int)
    rest = settled[settled.role == "rest"]
    for s in SCORES:
        out["det"][s] = auc(y, d[s].to_numpy(float))
        out["fa"][s] = float((rest[s] > thr[s]).mean()) if len(rest) else np.nan
    conds = g[g.role == "cond"][["rec", "span_t0", "span_t1", "construct"]].drop_duplicates()
    for sp in conds[conds.construct == con].itertuples():
        x = g[(g.rec == sp.rec) & (g.t >= sp.span_t0) & (g.t < sp.span_t1)].sort_values("t")
        if sp.span_t1 - sp.span_t0 < 90 or len(x) < 60:
            continue
        row = {"dur": sp.span_t1 - sp.span_t0}
        pre = g[(g.rec == sp.rec) & (g.t >= sp.span_t0 - 30) & (g.t < sp.span_t0)]
        for s in SCORES:
            i = _sustained(x[s].to_numpy(float), thr[s], 10)
            row[f"det_{s}"] = i is not None
            clean = len(pre) >= 20 and float(pre[s].median()) <= thr[s]      # below threshold before onset
            row[f"pre_{s}"] = not clean if len(pre) >= 20 else np.nan
            row[f"lat_{s}"] = float(x.t.iloc[i] - sp.span_t0) if (i is not None and clean) else np.nan
        out["spans"].append(row)
        # habituation: slope of the score within the span after tau
        xs = x[x.t >= sp.span_t0 + tau]
        if len(xs) >= 60:
            out["hab"].append({s: (stats.spearmanr(xs.t[xs[s].notna()], xs[s].dropna())[0]
                                    if xs[s].notna().sum() >= 30 else np.nan) for s in SCORES})
        # recovery: until the next labelled condition of any kind
        active = conds[~conds.construct.isin(["recovery", "rest"])]            # rest-like spans belong to recovery
        nxt = active[(active.rec == sp.rec) & (active.span_t0 >= sp.span_t1 - 1)].span_t0.min()
        rec_all = g[g.rec == sp.rec]
        end = min(nxt if np.isfinite(nxt) else np.inf, rec_all.t.max())
        post = rec_all[(rec_all.t >= sp.span_t1) & (rec_all.t < end)].sort_values("t")
        if end - sp.span_t1 < 120 or len(post) < 100:
            continue
        rr = {"avail": end - sp.span_t1}
        for s in SCORES:
            sm = post[s].rolling(10, min_periods=5).median().to_numpy()
            tt = post.t.to_numpy() - sp.span_t1
            below = np.flatnonzero((sm <= thr[s]) & (tt >= 10))
            rr[f"rt_{s}"] = float(tt[below[0]]) if len(below) else np.nan      # NaN = not recovered (censored)
            for h in (60, 120, 180):
                rr[f"r{h}_{s}"] = bool(len(below) and tt[below[0]] <= h) if rr["avail"] >= h else np.nan
            peak = x[s].iloc[-60:].median()
            at120 = np.nanmedian(post[s][(tt >= 110) & (tt < 130)]) if rr["avail"] >= 130 else np.nan
            rr[f"frac120_{s}"] = at120 / peak if peak > 0 else np.nan    # residual share of task elevation
        out["rec"].append(rr)
        # normalised recovery curve: R(t) = (score(t) - rest level) / (last-minute task level - rest level)
        tt = post.t.to_numpy() - sp.span_t1
        cv = {"avail": end - sp.span_t1}
        for s in SCORES:
            amp = x[s].iloc[-60:].median() - rest_med[s]
            for h in RT:
                sel = (tt >= h - 5) & (tt < h + 5)
                cv[f"R{h}_{s}"] = ((np.nanmedian(post[s].to_numpy()[sel]) - rest_med[s]) / amp
                                   if (amp > 0 and sel.sum() >= 5) else np.nan)
        out["curve"].append(cv)
    return out


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=int, default=30)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--out")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--unmatched", action="store_true",
                    help="score each measure on its own defined seconds (default: all scores on the same seconds, "
                         "i.e. seconds where every score is defined; coverage is reported separately)")
    ap.add_argument("--thr", default="calib", choices=["calib", "rest"],
                    help="calib: label-free threshold from calibration seconds; rest: q-quantile of the unit's held-out "
                         "rest (equal false-alarm rate across scores, an evaluation device)")
    a = ap.parse_args()
    det, fa, spans, rec, hab, curve = [], [], [], [], [], []
    for f in sorted((RUNS / f"tau{a.tau}").glob("*.parquet")):
        c = f.stem
        cfg = CONDS.get(c, {})
        if not cfg.get("primary") or (not a.all and not headline(c)):
            continue
        con = cfg["primary"][0]
        o = pd.read_parquet(f)
        o = add_scores(o[o.channel == o.channel.iloc[0]])
        if not a.unmatched:                              # same seconds for every score
            o.loc[o[SCORES].isna().any(axis=1), SCORES] = np.nan
        for key, g in o.groupby(KEYS):
            r = analyse_unit(g, con, a.tau, a.q, a.thr)
            if not r["det"]:
                continue
            base = {"corpus": c, "construct": con, "unit": key[0]}
            det.append(base | r["det"])
            fa.append(base | r["fa"])
            spans += [base | s for s in r["spans"]]
            rec += [base | s for s in r["rec"]]
            hab += [base | s for s in r["hab"]]
            curve += [base | s for s in r["curve"]]
    det, fa, spans, rec, hab, curve = map(pd.DataFrame, (det, fa, spans, rec, hab, curve))
    L = [f"# Real-time dynamics — causal index, tau = {a.tau} s, alarm threshold = {a.thr} q{a.q:.2f}, "
         f"{'own seconds per score' if a.unmatched else 'same seconds for all scores'}\n"]

    def by_corpus(t, cols, how="mean"):
        u = t.groupby(["corpus", "construct", "unit"])[cols].mean().reset_index()      # folds within unit
        return u.groupby(["corpus", "construct"])[cols].agg(how)

    def block(title, t):
        L.append(f"\n## {title}\n")
        L.append(md_table(t.reset_index()))
        if "construct" in t.index.names:
            L.append("\n" + md_table(t.groupby(level="construct").mean().reset_index()))

    block("Settled detection AUROC (per unit, mean)", by_corpus(det, SCORES))
    block("False-alarm rate on held-out rest (share of seconds above the unit's calibration q)", by_corpus(fa, SCORES))
    if len(spans):
        det_cols = [f"det_{s}" for s in SCORES]
        lat_cols = [f"lat_{s}" for s in SCORES]
        block("Task spans detected (sustained 10 s above threshold within the span)", by_corpus(spans, det_cols))
        block("Score already above threshold in the 30 s before onset (share of spans; anticipation/carry-over)",
              by_corpus(spans, [f"pre_{s}" for s in SCORES]))
        block("Detection latency from a clean onset (s, median)", by_corpus(spans, lat_cols, "median"))
    if len(rec):
        for h in (60, 120, 180):
            block(f"Recovered within {h} s after task end (share of spans)", by_corpus(rec, [f"r{h}_{s}" for s in SCORES]))
        block("Residual elevation at +120 s (share of the last-minute task level)",
              by_corpus(rec, [f"frac120_{s}" for s in SCORES], "median"))
    if len(curve):
        L.append("\n## Normalised recovery curve R(t) = (score - held-out rest level) / (task level - rest level), "
                 "median over spans with a positive task response (1 = still at task level, 0 = back to rest)\n")
        rows = []
        for (con_, s), _ in pd.DataFrame([(c_, s_) for c_ in curve.construct.unique() for s_ in SCORES],
                                         columns=["c", "s"]).groupby(["c", "s"]):
            g_ = curve[curve.construct == con_]
            rows.append({"construct": con_, "score": s, "spans": int(g_[f"R60_{s}"].notna().sum())}
                        | {f"R{h}": float(np.nanmedian(g_[f"R{h}_{s}"])) for h in RT})
        L.append(md_table(pd.DataFrame(rows)))
    if len(hab):
        block("Habituation: within-task Spearman slope of the score (mean; < 0 = declining)", by_corpus(hab, SCORES))
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
