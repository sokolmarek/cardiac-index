"""Iteration 8: block-level table of cardiac response, designed difficulty, ratings and performance.

One row per labelled task block (span) of the graded or rated datasets: the response of each score (mean over the
windows that lie entirely inside the block, cross-fitting folds averaged), rest-centred (<score>: minus the held-out
calibration half, or the other held-out rest where there is none) and calibration-centred (c_<score>: minus the mean
of the unit-fold's calibration windows, defined for every unit, e.g. HPO-CLD, whose reference is practice, not rest),
the designed level, the ratings given for the block and objective performance measured inside it.

Label association (per corpus): "direct" = the label's event lies inside the block (per-trial answers, ratings logged
with the block); "after" = the first rating event within 15 min after the block ends. CL-Drive and CLARE: mean Paas
effort reported inside the block.

    python scripts/iter8_blocks.py --windows 10 30
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402

STORE = REPO / "data/processed"
SC = ["I", "K", "D", "S", "H_HR", "H_absHR", "H_dep4", "dRMSSD"]
# corpus -> list of (output name, item regex, association, aggregation)
LABELS = {
    # crr = agreement of the rating with the design level, not performance; accuracy comes from the event log
    # (iter8_hpocld_perf.py)
    "HPO-CLD": [("tlx", r"tlx_score", "direct", "mean"), ("crr", r"crr", "direct", "mean")],
    "UNIVERSE": [("demand", r"nasa\.mental_demand", "direct", "mean"), ("effort", r"nasa\.effort", "direct", "mean"),
                 ("frustration", r"nasa\.frustration", "direct", "mean"),
                 ("perf_rating", r"nasa\.performance", "direct", "mean"), ("stress", r"likert\.stress", "direct", "mean"),
                 ("accuracy_u", r"arithmetix\.participants_answer_correct\[\d+\]|stroop\.correct_answer\[\d+\]",
                  "direct", "mean"),
                 ("rt", r"arithmetix\.response_time_s\[\d+\]|stroop\.response_time_s\[\d+\]", "direct", "median"),
                 ("valence", r"affective_slider\.valence", "direct", "mean"),
                 ("arousal", r"affective_slider\.arousal", "direct", "mean")],
    "MAUS": [("demand", r"Mental Demand", "after", "mean"), ("effort", r"Effort", "after", "mean"),
             ("frustration", r"Frustration", "after", "mean"), ("perf_rating", r"Performance", "after", "mean"),
             ("rt", r"rt_ms\[\d+\]", "direct", "median")],
    "ADABASE": [("demand", r"MENTAL", "after", "mean"), ("effort", r"EFFORT", "after", "mean"),
                ("frustration", r"FRUSTRATION", "after", "mean"), ("perf_rating", r"PERFORMANCE", "after", "mean")],
    "WAUC_MULES": [("demand", r"Mental Demand", "direct", "mean"), ("effort", r"Effort", "direct", "mean"),
                   ("frustration", r"Frustration", "direct", "mean"), ("perf_rating", r"Performance", "direct", "mean")],
    "StressID": [("stress", r"stress", "after", "mean"), ("arousal", r"arousal", "after", "mean"),
                 ("valence", r"valence", "after", "mean")],
    "WESAD": [("arousal", r"dim:Arousal", "after", "mean"), ("valence", r"dim:Valence", "after", "mean"),
              ("stress", r"panas:Stressed", "after", "mean")],
    "CLAS": [("arousal", r"arousal", "after", "mean"), ("valence", r"valence", "after", "mean")],
    "SWELL": [("stress", r"Stress", "after", "mean"), ("effort", r"MentalEffort", "after", "mean"),
              ("valence", r"Valence", "after", "mean"), ("arousal", r"Arousal", "after", "mean")],
    "CASE": [],
    "SenseCobot": [], "CL-Drive": [], "CLARE": [], "DMDT_EXP3": [], "StressID_": [],
}


def rec_labels(corpus: str, rec: str) -> pd.DataFrame:
    d = STORE / corpus / "signals" / rec
    if not (d / "labels.parquet").exists() or not (d / "events.parquet").exists():
        return pd.DataFrame()
    lab = pd.read_parquet(d / "labels.parquet")
    if "item" not in lab:
        return pd.DataFrame()
    ev = pd.read_parquet(d / "events.parquet")
    x = lab.merge(ev[["event_id", "onset_s", "offset_s"]], on="event_id", how="left")
    x["value"] = pd.to_numeric(x.value, errors="coerce")
    return x.dropna(subset=["value", "onset_s"])


def block_labels(corpus: str, blocks: pd.DataFrame) -> pd.DataFrame:
    """blocks: one row per span (rec, span_id, span_t0, span_t1). Returns span_id -> label columns."""
    cfg = LABELS.get(corpus, [])
    out = []
    for rec, b in blocks.groupby("rec"):
        x = rec_labels(corpus, rec)
        if x.empty:
            continue
        b = b.sort_values("span_t0")
        for name, pat, how, agg in cfg:
            xi = x[x["item"].astype(str).str.fullmatch(pat)]
            if xi.empty:
                continue
            for r in b.itertuples():
                if how == "direct":
                    m = xi[(xi.onset_s >= r.span_t0 - 1) & (xi.onset_s <= r.span_t1 + 1)]
                else:
                    nxt = b[b.span_t0 > r.span_t0].span_t0.min()
                    lim = min(r.span_t1 + 900, nxt + 1 if np.isfinite(nxt) else np.inf)
                    m = xi[(xi.onset_s >= r.span_t1 - 1) & (xi.onset_s <= lim)]
                    if len(m):
                        m = m[m.onset_s == m.onset_s.min()]
                if len(m):
                    v = m.value.median() if agg == "median" else m.value.mean()
                    out.append({"span_id": r.span_id, name: float(v)})
    if not out:
        return pd.DataFrame(columns=["span_id"])
    return pd.DataFrame(out).groupby("span_id").first().reset_index()


def paas_blocks(corpus: str, blocks: pd.DataFrame) -> pd.DataFrame:
    import iter7_selfreport as SR7
    ps = SR7.paas_series(corpus)
    if ps.empty:
        return pd.DataFrame(columns=["span_id"])
    out = []
    for r in blocks.itertuples():
        p = ps[(ps.rec == r.rec)]
        mid = (p.t0 + p.t1) / 2
        v = p.paas[(mid >= r.span_t0) & (mid <= r.span_t1)]
        if len(v):
            out.append({"span_id": r.span_id, "effort": float(v.mean())})
    return pd.DataFrame(out)


def build(W: int) -> pd.DataFrame:
    import iter8_map as MAP
    w = C.windows(W)
    w["dRMSSD"] = -w.H_RMSSD
    w = C.rest_centre(w, SC, fallback=True)
    cc = MAP.calib_centre(w, SC)
    for s in SC:
        w[f"c_{s}"] = cc[f"e_{s}"].to_numpy()
    w = w[(w.role == "cond") & w.corpus.isin([c for c in LABELS if not c.endswith("_")])]
    sp = C.spans()
    t = C.attach(w, sp, W)
    E = [f"e_{s}" for s in SC] + [f"c_{s}" for s in SC]
    t = C.fold_mean(t, E)
    # observation time of each score's block response: mean midpoint of the windows on which that score is defined
    for s in SC:
        t[f"tm_{s}"] = (t.t0.astype(float) + W / 2).where(np.isfinite(t[f"c_{s}"].to_numpy(float)))
    blk = t.groupby(["corpus", "participant", "unit", "rec", "name", "construct", "span_id"], dropna=False).agg(
        level=("level", "first"), span_t0=("span_t0", "first"), span_t1=("span_t1", "first"),
        n_windows=("t0", "size"), **{s: (f"e_{s}", "mean") for s in SC},
        **{f"c_{s}": (f"c_{s}", "mean") for s in SC}, **{f"tm_{s}": (f"tm_{s}", "mean") for s in SC}).reset_index()
    parts = []
    for c, b in blk.groupby("corpus"):
        lab = paas_blocks(c, b) if c in ("CL-Drive", "CLARE") else block_labels(c, b)
        parts.append(b.merge(lab, on="span_id", how="left"))
    out = pd.concat(parts, ignore_index=True)
    perf = pd.read_parquet(C.RUNS / "iter8" / "hpocld_perf.parquet")
    perf = perf.assign(corpus="HPO-CLD").drop(columns=["t_start_us"])
    out = out.drop(columns=[c for c in ("accuracy",) if c in out]).merge(
        perf.rename(columns={"acc": "accuracy_hp"}), on=["corpus", "rec", "name"], how="left")
    out["accuracy"] = out.accuracy_hp.combine_first(out.get("accuracy_u"))
    out = out.drop(columns=["accuracy_hp", "accuracy_u"], errors="ignore")
    out["W"] = W
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 30])
    a = ap.parse_args()
    (C.RUNS / "iter8").mkdir(parents=True, exist_ok=True)
    for W in a.windows:
        b = build(W)
        b.to_parquet(C.RUNS / "iter8" / f"blocks_W{W}.parquet", index=False)
        lab = [c for c in b.columns if c in ("tlx", "crr", "accuracy", "follow_ok", "demand", "effort", "frustration",
                                              "perf_rating", "stress", "rt", "valence", "arousal")]
        print(f"\n== W{W}: {len(b)} blocks; labelled blocks per corpus")
        print(b.groupby("corpus")[lab + ["level"]].count().to_string())


if __name__ == "__main__":
    main()
