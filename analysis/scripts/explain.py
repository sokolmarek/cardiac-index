"""Interpretation and uncertainty for the index.

(a) Fingerprints: median calibration-z of the interpretable parts per construct (vs held-out rest):
    L   point-process level (beats earlier than the resting model)       -> "pace"
    lev Riemannian mean shift along the level direction (rg4_level)       -> "pace" (geometric)
    var generalised-variance change of the embedding (-rg4_logdet)        -> "variability" (> 0 = more regular)
    K   distribution misfit of the renewal residuals                      -> "rhythm shape"
    D   AIRM distance (all of level, spread and serial dependence)        -> "dynamics"
    plus the share of the index carried by each component, sum(c_k) = I with c_k = z_k / sqrt(3).
(b) Confidence: q = coverage * (1 - artefact fraction) * min(1, n_beats / (W / 0.8)); selective evaluation:
    pooled and per-person AUROC after abstaining on the least-confident x % of windows (x = 0, 10, 25, 50).
(c) Plain-language session summaries from the causal index (runs/online/tau30), written for two example
    sessions without identifiers.

    python scripts/explain.py [--tag stream] [--window 30] [--out reports/benchmark/explain_W30.md]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X  # noqa: E402
from eval_suite import md_table  # noqa: E402

ONLINE = Path("runs/online/tau30")
PARTS = {"L": "pp8_rlevel", "lev": "rg4_level", "var": "rg4_logdet", "K": "pp0_ks", "D": "rg4_dist"}


def fingerprints(tag, W):
    rows, shares = [], []
    for c, cfg in X.CONDS.items():
        z = X.load_z(tag, W, c)
        if z is None:
            continue
        z = z[z.role.isin(["rest", "cond"])]
        for con, g in z.groupby("construct"):
            r = {"corpus": c, "construct": con, "n": len(g)}
            for k, col in PARTS.items():
                r[k] = float(np.nanmedian(g[col])) if col in g else np.nan
            rows.append(r)
            if con != "rest":
                cK, cD, cL = (g.pp0_ks / np.sqrt(3), g.rg4_dist / np.sqrt(3), g.pp8_rlevel / np.sqrt(3))
                tot = (cK.abs() + cD.abs() + cL.abs())
                shares.append({"corpus": c, "construct": con, "share_K": float(np.nanmedian(cK.abs() / tot)),
                               "share_D": float(np.nanmedian(cD.abs() / tot)),
                               "share_L": float(np.nanmedian(cL.abs() / tot)),
                               "L_negative": float(np.nanmean(cL < 0))})
    return pd.DataFrame(rows), pd.DataFrame(shares)


def selective(tag, W):
    out = []
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        z = X.load_z(tag, W, c)
        if z is None:
            continue
        con = cfg["primary"][0]
        full = X.all_cands(z)
        d = X.detection(z, con)
        pos = z.index.get_indexer(d.index)
        q = (d.coverage.clip(upper=1) * (1 - d.art_frac.fillna(0)) * np.minimum(1, d.n_beats / (W / 0.8))).to_numpy()
        for s in ("I_KSA", "H_HR", "H_absHR"):
            sc = np.asarray(full[s])[pos]
            for x in (0, 10, 25, 50):
                keep = q >= np.nanpercentile(q, x) if x else np.ones(len(q), bool)
                dd = d[keep]
                out.append({"corpus": c, "construct": con, "score": s, "abstain_%": x,
                            "per_person": float(np.nanmean(X.M.unit_aucs(dd, sc[keep]))),
                            "pooled": X.M._auc(dd.y.to_numpy(), sc[keep])})
    return pd.DataFrame(out)


def online_thresholds(exclude: str) -> tuple[float, float]:
    """Population-conformal cut-points for the causal index: 90th / 99th percentile of held-out rest seconds of
    the other headline corpora (leave-one-dataset-out)."""
    vals = []
    for f in sorted(ONLINE.glob("*.parquet")):
        if f.stem == exclude or not X.headline(f.stem):
            continue
        o = pd.read_parquet(f, columns=["channel", "role", "I"])
        o = o[(o.channel == o.channel.iloc[0]) & (o.role == "rest")]
        vals.append(o.I.dropna().to_numpy())
    v = np.concatenate(vals)
    return float(np.quantile(v, 0.90)), float(np.quantile(v, 0.99))


def describe_session(o: pd.DataFrame, label: str, thr: tuple[float, float]) -> str:
    """Template-based narrative for one unit's causal index trajectory (tau = 30 s, 1 Hz)."""
    o = o.sort_values("t")
    rest = o[o.role == "rest"]
    thr_elev, thr_high = thr
    lines = [f"**{label}.**"]
    for (t0, t1, con, name), g in o[o.role == "cond"].groupby(["span_t0", "span_t1", "construct", "name"], sort=True):
        g = g[g.I.notna()]
        if len(g) < 30:
            continue
        med = g.I.median()
        band = "high" if med >= thr_high else ("elevated" if med >= thr_elev else "within the resting range")
        direction = "accelerating" if g.z_L.median() > 1 else ("decelerating" if g.z_L.median() < -1 else "unchanged pace")
        peak_t = float(g.t.iloc[int(np.argmax(g.I.to_numpy()))] - t0)
        above = float(np.mean(g.I >= thr_elev))
        post = o[(o.t >= t1) & (o.t < t1 + 180) & o.I.notna()]
        rec_txt = ""
        if len(post) > 60:
            r_med = post.I.iloc[-30:].median()
            rec_txt = (" It had returned to the resting range within 3 min of the end." if r_med < thr_elev
                       else " It was still elevated 3 min after the end.")
        lines.append(f"- {con.capitalize()} block ({(t1 - t0) / 60:.0f} min): median score {band}, heart {direction}; "
                     f"{100 * above:.0f} % of the time above the resting range, peak {peak_t / 60:.1f} min in.{rec_txt}")
    if len(rest):
        lines.append(f"- Held-out rest: {100 * np.mean(rest.I >= thr_elev):.0f} % of the time above the resting range.")
    return "\n".join(lines)


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    X.M.SCALE_MODE = "global"
    fp, sh = fingerprints(a.tag, a.window)
    agg = fp.groupby("construct")[list(PARTS)].median().reset_index()
    L = [f"# Interpretation and uncertainty (tag {a.tag}, W = {a.window} s, global scale)\n",
         "## (a) Fingerprints: median calibration-z of interpretable parts, median over corpora\n",
         "L / lev > 0: faster than the resting model; var > 0: more regular (lower generalised variance); "
         "K, D: departure magnitudes.\n", md_table(agg),
         "\nShare of the index carried by each component (median over windows, then mean over corpora); "
         "L_negative = share of windows where the level term is negative (deceleration):\n",
         md_table(sh.groupby("construct")[["share_K", "share_D", "share_L", "L_negative"]].mean().reset_index())]
    se = selective(a.tag, a.window)
    t = se.groupby(["construct", "score", "abstain_%"])[["per_person", "pooled"]].mean().reset_index()
    L += ["\n## (b) Confidence-based abstention (quality = coverage x (1 - artefacts) x beat count)\n", md_table(t)]
    # (c) example narratives
    ex = []
    for corpus in ("WESAD", "DMDT_EXP3"):
        f = ONLINE / f"{corpus}.parquet"
        if not f.exists():
            continue
        o = pd.read_parquet(f)
        o = o[(o.channel == o.channel.iloc[0]) & (o.fold == 0)]
        unit = o.groupby("unit").apply(lambda g: g.I.notna().mean() * (g.role == "cond").sum()).idxmax()
        thr = online_thresholds(corpus)
        ex.append(f"(cut-points from other corpora: elevated >= {thr[0]:.1f}, high >= {thr[1]:.1f})\n\n"
                  + describe_session(o[o.unit == unit], f"Example session ({corpus}, one participant)", thr))
    L += ["\n## (c) Automatic session summaries (template-based, from the causal index, tau = 30 s)\n", "\n\n".join(ex)]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
