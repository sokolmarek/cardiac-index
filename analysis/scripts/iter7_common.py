"""Shared helpers for the iteration-7 analyses (after the code review of 2026-09-28).

- windows(W): fold-retained window table from iter7_data.py (one row per window and cross-fitting fold).
- spans(): exact labelled spans (fold 0, the unit's first channel) with a span id.
- attach(w, sp): the span that fully contains each window (same unit, rec and name; t0 >= span start and
  t0 + W <= span end), with the window's time since span onset.
- rest_centre(w, scores): each score minus the mean of the same unit's held-out calibration half in the same fold
  (`calib_other_half`, the resting null level of that fold's model); then fold_mean() averages a window's two
  fold-specific values.
- corpus_boot(): mean over corpora of the mean over persons, with a person-cluster bootstrap within corpora.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X  # noqa: E402

RUNS = Path("runs")
OUT = REPO / "reports/benchmark/iter7"
WKEY = ["corpus", "unit", "rec", "t0", "role", "name"]


def windows(W: int) -> pd.DataFrame:
    w = pd.read_parquet(RUNS / "iter7" / f"win_W{W}.parquet")
    w["t0"] = w.t0.astype(float)
    w["participant"] = w.participant.astype(str)
    return w


def reference(W: int) -> pd.DataFrame:
    """Donor resting windows in every headline dataset's frame (iter7_data.reference_windows; column `target`)."""
    r = pd.read_parquet(RUNS / "iter7" / f"ref_W{W}.parquet")
    r["t0"] = r.t0.astype(float)
    r["participant"] = r.participant.astype(str)
    return r


def primary(w: pd.DataFrame) -> pd.DataFrame:
    """Task windows of each headline corpus's primary construct."""
    prim = {c: cfg["primary"][0] for c, cfg in X.CONDS.items() if X.headline(c)}
    return w[(w.role == "cond") & w.corpus.isin(prim) & (w.construct == w.corpus.map(prim))]


def spans() -> pd.DataFrame:
    parts = []
    for f in sorted((RUNS / "stream_beats").glob("*__spans.parquet")):
        s = pd.read_parquet(f)
        s = s[s.fold == 0]
        first = s.groupby("unit").channel.first()
        s = s[s.channel.to_numpy() == first.reindex(s.unit).to_numpy()]
        parts.append(s[["corpus", "unit", "rec", "role", "construct", "level", "name", "t0", "t1"]])
    sp = pd.concat(parts, ignore_index=True).rename(columns={"t0": "span_t0", "t1": "span_t1"})
    sp = sp.drop_duplicates(["corpus", "unit", "rec", "name", "span_t0"]).reset_index(drop=True)
    sp["span_id"] = np.arange(len(sp))
    return sp


def attach(w: pd.DataFrame, sp: pd.DataFrame, W: int, eps: float = 1.0) -> pd.DataFrame:
    out = []
    spg = {k: g.sort_values("span_t0") for k, g in sp.groupby(["corpus", "unit", "rec", "name"], sort=False)}
    for key, g in w.groupby(["corpus", "unit", "rec", "name"], sort=False):
        s = spg.get(key)
        if s is None:
            continue
        t0 = g.t0.to_numpy()
        idx = np.searchsorted(s.span_t0.to_numpy(), t0 + eps, side="right") - 1
        ok = idx >= 0
        idx = np.where(ok, idx, 0)
        st0, st1 = s.span_t0.to_numpy()[idx], s.span_t1.to_numpy()[idx]
        ok &= (t0 >= st0 - eps) & (t0 + W <= st1 + eps)
        gg = g[ok].copy()
        gg["span_t0"], gg["span_t1"] = st0[ok], st1[ok]
        gg["span_id"] = s.span_id.to_numpy()[idx[ok]]
        gg["t_on"] = gg.t0 - gg.span_t0                  # window start relative to span onset
        out.append(gg)
    return pd.concat(out, ignore_index=True) if out else w.iloc[:0]


def rest_centre(w: pd.DataFrame, scores: list[str], fallback: bool = False) -> pd.DataFrame:
    """Adds e_<score> = score - mean over the unit-fold's held-out calibration half. fallback=True: unit-folds without
    a held-out half (e.g. CASE) use the mean of their other held-out resting windows instead."""
    r = w[(w.role == "rest") & (w.name == "calib_other_half")].groupby(["corpus", "unit", "fold"])[scores].mean()
    if fallback:
        o = w[w.role == "rest"].groupby(["corpus", "unit", "fold"])[scores].mean()
        r = r.combine_first(o)
    lvl = r.reindex(pd.MultiIndex.from_frame(w[["corpus", "unit", "fold"]])).to_numpy()
    w = w.copy()
    for j, s in enumerate(scores):
        w[f"e_{s}"] = w[s].to_numpy(float) - lvl[:, j]
    return w


def fold_mean(w: pd.DataFrame, cols: list[str], extra: list[str] | None = None) -> pd.DataFrame:
    keys = [k for k in WKEY + (extra or []) if k in w.columns]
    keep = [c for c in ("participant", "construct", "level", "span_t0", "span_t1", "span_id", "t_on", "W")
            if c in w.columns and c not in keys]
    g = w.groupby(keys, sort=False, dropna=False)
    return g[cols].mean().join(g[keep].first()).reset_index()


def corpus_boot(df: pd.DataFrame, cols: list[str], B: int = 1000, seed: int = 0, stat=None, draws: bool = False):
    """Point estimate and 95 % CI of the mean over corpora of the mean over persons (rows = persons or units with a
    `participant` column; persons resampled within corpora, corpora fixed). stat(values) -> per-corpus vector may
    replace the column means (e.g. a Spearman correlation). draws=True also returns (point, draw matrix)."""
    rng = np.random.default_rng(seed)
    per = df.groupby(["corpus", "participant"])[cols].mean()
    corp = {c: g.to_numpy(float) for c, g in per.groupby(level=0)}
    f = stat or (lambda v: np.nanmean(v, axis=0))
    pt = np.atleast_1d(np.nanmean([f(v) for v in corp.values()], axis=0))
    dr = np.array([np.atleast_1d(np.nanmean([f(v[rng.integers(0, len(v), len(v))]) for v in corp.values()], axis=0))
                   for _ in range(B)])
    idx = cols if len(pt) == len(cols) else list(range(len(pt)))
    t = pd.DataFrame({"est": pt, "lo": np.nanquantile(dr, 0.025, axis=0), "hi": np.nanquantile(dr, 0.975, axis=0)},
                     index=idx)
    return (t, pt, dr) if draws else t
