"""Does the index follow self-reported load / stress across tasks within a person?

Per corpus, each rating is attached to a labelled task span: directly when the label row hangs on the
protocol_element (UNIVERSE, WAUC_MULES, DMDT_EXP3), otherwise to the latest labelled span of the same recording
that ended before the rating's self_report event (MAUS, ADABASE, StressID, WESAD; max 15 min gap).
Per unit: mean window score per task span vs the rating across that unit's tasks -> Spearman; reported as the
mean over units (units with >= 3 rated tasks) for the index and the comparators.

    python scripts/selfreport.py --tag v1 --window 60 [--out FILE]
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.cardiac_index import benchmark as B, metrics as M  # noqa: E402
from eval_suite import candidates, md_table  # noqa: E402

RUNS = Path("runs/benchmark")
ITEMS = {  # corpus -> (item regex, attachment)
    "UNIVERSE": (r"nasa\.weighted_nasa_score|likert\.stress|likert\.mental_effort", "direct"),
    "WAUC_MULES": (r"Mental Demand|Effort", "direct"),
    "DMDT_EXP3": (r"nasa_mental_demand", "direct"),
    "MAUS": (r"Mental Demand|Effort", "after"),
    "ADABASE": (r"MENTAL|EFFORT", "after"),
    "StressID": (r"stress|arousal", "after"),
    "WESAD": (r"dim:Arousal", "after"),
}
SHOW = ["I_KSA", "I_KS", "I_A", "H_HR", "H_absHR", "H_dep4", "H_HRV"]


def attach_rated(z: pd.DataFrame, R: pd.DataFrame, W: float, eps: float = 1.0) -> pd.DataFrame:
    """Windows that lie entirely inside a rated span of the same recording (a window after the span's end, e.g. in a
    following unrated task, is not attached), with the span's onset as its key."""
    spans = R[["rec", "t0_span", "t1_span"]].drop_duplicates()
    m = z.assign(t0=z.t0.astype(float)).merge(spans, on="rec")
    return m[(m.t0 >= m.t0_span - eps) & (m.t0 + W <= m.t1_span + eps)]


def ratings(corpus: str, rel: str, cfg: dict) -> pd.DataFrame:
    rd = B.STORE / corpus / "signals" / rel
    if not (rd / "labels.parquet").exists():
        return pd.DataFrame()
    lab = pd.read_parquet(rd / "labels.parquet")
    ev = pd.read_parquet(rd / "events.parquet")
    pat, how = ITEMS[corpus]
    lab = lab[lab["item"].str.fullmatch(pat)]
    if lab.empty:
        return pd.DataFrame()
    sp = B.spans_for_recording(ev, cfg)
    if sp.empty:
        return pd.DataFrame()
    sp = sp[sp.role == "cond"]
    x = lab.merge(ev[["event_id", "kind", "label_a", "onset_s", "offset_s"]], on="event_id", how="left")
    rows = []
    for r in x.itertuples():
        if how == "direct" and r.kind == "protocol_element":
            m = sp[(sp.t0 <= r.onset_s + 1) & (sp.t1 >= (r.offset_s if np.isfinite(r.offset_s) else r.onset_s) - 1)]
        else:
            m = sp[(sp.t1 <= r.onset_s + 1) & (sp.t1 >= r.onset_s - 900)].sort_values("t1").tail(1)
        if len(m) and np.isfinite(r.value):
            rows.append({"rec": rel, "t0_span": float(m.t0.iloc[0]), "t1_span": float(m.t1.iloc[0]), "item": r.item,
                         "value": float(r.value)})
    return pd.DataFrame(rows)


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--first-s", type=float, default=None,
                    help="early prediction: only windows ending within the first N s of each task")
    ap.add_argument("--scale-mode", default="unit")
    a = ap.parse_args()
    conds = B.load_conditions()
    out = []
    for corpus in ITEMS:
        f = RUNS / a.tag / f"W{a.window}" / f"{corpus}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        df = df[df.channel == list(dict.fromkeys(df.channel))[0]]
        for col in ("rg4_dist", "rg4_level", "rg4_logdet"):
            if col not in df:
                df[col] = np.nan
        if a.scale_mode == "global":
            import xeval as X
            z = X.load_z(a.tag, a.window, corpus, scale_mode="global")
        else:
            z = M.standardise(df)
        z = z[z.role == "cond"].copy()
        cs = candidates(z)
        for k in SHOW:
            z[k] = cs[k]
        cfg = conds[corpus]
        R = pd.concat([ratings(corpus, rel, cfg) for rel in z.rec.unique()] or [pd.DataFrame()])
        if R.empty:
            continue
        z = attach_rated(z, R, a.window)
        if a.first_s:
            z = z[z.t0 + a.window <= z.t0_span + a.first_s]
        agg = z.dropna(subset=["t0_span"]).groupby(["unit", "fold", "rec", "t0_span"])[SHOW].mean().reset_index()
        for item, g in R.groupby("item"):
            j = agg.merge(g, on=["rec", "t0_span"])
            row = {"corpus": corpus, "item": item}
            for k in SHOW:
                rhos = []
                for _, u in j.groupby(["unit", "fold"]):
                    if len(u) >= 3 and u.value.nunique() > 1 and u[k].nunique() > 1:
                        rhos.append(stats.spearmanr(u[k], u.value)[0])
                row[k] = float(np.nanmean(rhos)) if rhos else np.nan
                row["n_units"] = len(rhos)
            out.append(row)
    r = pd.DataFrame(out)
    text = "\n".join([f"# Self-report tracking — tag {a.tag}, W = {a.window} s"
                       + (f", first {a.first_s:.0f} s of each task only" if a.first_s else "")
                       + f", {a.scale_mode} scale", "",
                      "Mean within-unit Spearman between task-mean score and the task's rating.", "", md_table(r), "",
                      "mean: " + ", ".join(f"{k} {r[k].mean():.3f}" for k in SHOW)])
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
