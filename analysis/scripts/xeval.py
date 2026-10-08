"""Compact detection evaluation for iterating: per-corpus per-unit AUROC (primary construct, rest vs condition)
and headline means for a set of candidate scores.

    python scripts/xeval.py --tag stream --window 30 [--cands I_KSA H_HR ...] [--corpora ...] [--per-corpus]

Candidates come from eval_suite.candidates plus scripts/cands_v3.py (new variants, if present).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.cardiac_index import metrics as M  # noqa: E402
from eval_suite import candidates  # noqa: E402

try:
    from cands_v3 import candidates_v3  # noqa: E402
except ImportError:                      # pragma: no cover
    candidates_v3 = None

RUNS = Path("runs/benchmark")
CONDS = yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())
POOLED = False
SCALE_TAG: str | None = None      # take global scale constants from another tag (e.g. the protocol run)
DEFAULT = ["I_KSA", "I_PP", "I_RG", "H_HR", "H_HRmed", "H_absHR", "H_dep4", "H_HRV"]


# Corpora that share people (CLARE <-> CL-Drive) or one lab, protocol and simulator (the five AdVitam experiments)
# form one family: leave-one-dataset-out constants exclude the whole family of the held-out corpus.
FAMILY = {**{c: "AdVitam" for c in CONDS if c.startswith("DMDT_")}, "CLARE": "CLARE/CL-Drive",
          "CL-Drive": "CLARE/CL-Drive"}
FAMILY_EXCLUDE = True


def family(corpus: str) -> str:
    return FAMILY.get(corpus, corpus)


def donor(other: str, corpus: str) -> bool:
    """May `other` contribute population constants used for `corpus`?"""
    return (family(other) != family(corpus)) if FAMILY_EXCLUDE else (other != corpus)


def headline(corpus: str) -> bool:
    cfg = CONDS.get(corpus, {})
    return bool(cfg.get("primary")) and not cfg.get("no_rest") and not cfg.get("short_baseline")


def all_cands(z: pd.DataFrame) -> dict:
    cs = candidates(z)
    if candidates_v3 is not None:
        cs |= candidates_v3(z)
    return cs


def raw(tag: str, W: int, corpus: str, first_channel: bool = True) -> pd.DataFrame | None:
    f = RUNS / tag / f"W{W}" / f"{corpus}.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    if first_channel:
        df = df[df.channel == list(dict.fromkeys(df.channel))[0]]
    return None if df.empty else df


_GLOBAL: dict = {}


def global_scales(tag: str, W: int) -> dict[str, pd.Series]:
    """Median unit calibration spread per feature for every corpus (all corpora with calibration windows)."""
    key = (tag, W)
    if key not in _GLOBAL:
        med = {}
        for c in CONDS:
            df = raw(tag, W, c)
            if df is None or not (df.role == "calib_fit").any():
                continue
            s = M.unit_scales(df)
            if len(s):
                med[c] = s.median()
        _GLOBAL[key] = med
    return _GLOBAL[key]


_CENTERS: dict = {}


def global_centers(tag: str, W: int) -> dict[str, pd.Series]:
    """Median over units of the unit calibration medians (direction-signed features), per corpus."""
    key = (tag, W)
    if key not in _CENTERS:
        med = {}
        for c in CONDS:
            df = raw(tag, W, c)
            if df is None or not (df.role == "calib_fit").any():
                continue
            feats = [f for f in M.DIR if f in df.columns]
            x = df[M.KEYS + ["role"] + feats].copy()
            for f in feats:
                v = x[f].astype(float)
                x[f] = (np.log(v.clip(lower=1e-6)) if f in M.LOG_FEATURES else v) * M.DIR[f]
            med[c] = x[x.role == "calib_fit"].groupby(M.KEYS)[feats].median().median()
        _CENTERS[key] = med
    return _CENTERS[key]


def scale_const(tag: str, W: int, corpus: str) -> pd.Series:
    """The leave-one-family-out spread constants that load_z(..., "global") divides by for `corpus`."""
    others = [v for c, v in global_scales(SCALE_TAG or tag, W).items() if donor(c, corpus)]
    return pd.concat(others, axis=1).median(axis=1)


def load_z(tag: str, W: int, corpus: str, first_channel: bool = True, scale_mode: str | None = None,
           frame: str | None = None) -> pd.DataFrame | None:
    """Standardised windows. scale_mode "global": per-feature spreads = median over the OTHER corpora's median unit
    spreads (leave-one-dataset-out constants; the deployable, fully standalone setting). frame: the dataset whose
    constants are used (default `corpus`); a donor dataset's windows expressed in a held-out dataset's frame make a
    population reference that contains no data of the held-out family."""
    df = raw(tag, W, corpus, first_channel)
    if df is None:
        return None
    mode = scale_mode or M.SCALE_MODE
    ref = frame or corpus
    if mode == "global":
        others = [v for c, v in global_scales(SCALE_TAG or tag, W).items() if donor(c, ref)]
        M.FIXED_SCALE = pd.concat(others, axis=1).median(axis=1)
        if M.CENTER_C0 > 0:
            cen = [v for c, v in global_centers(SCALE_TAG or tag, W).items() if donor(c, ref)]
            M.FIXED_CENTER = pd.concat(cen, axis=1).median(axis=1)
        return M.standardise(df, scale_mode="fixed")
    return M.standardise(df, scale_mode=mode)


def detection(z: pd.DataFrame, con: str) -> pd.DataFrame:
    return pd.concat([z[z.role == "rest"].assign(y=0), z[(z.role == "cond") & (z.construct == con)].assign(y=1)])


def evaluate(tag: str, W: int, cands: list[str] | None = None, corpora: list[str] | None = None,
             only_headline: bool = True) -> pd.DataFrame:
    rows = []
    for c, cfg in CONDS.items():
        if corpora and c not in corpora:
            continue
        if only_headline and not headline(c):
            continue
        z = load_z(tag, W, c)
        if z is None or not cfg.get("primary"):
            continue
        con = cfg["primary"][0]
        full = all_cands(z)                       # on the full frame: label-free weights may use calib rows
        d = detection(z, con)
        if d.y.nunique() < 2:
            continue
        pos = z.index.get_indexer(d.index)
        cs = {k: np.asarray(v)[pos] for k, v in full.items()}
        r = {"corpus": c, "construct": con, "units": d.unit.nunique()}
        for k in (cands or DEFAULT):
            if k not in cs:
                r[k] = np.nan
            elif POOLED:
                r[k] = M._auc(d.y.to_numpy(), cs[k])
            else:
                r[k] = float(np.nanmean(M.unit_aucs(d, cs[k])))
        rows.append(r)
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in t.columns if c not in ("corpus", "construct", "units")]
    return t.groupby("construct")[num].mean().assign(n=t.groupby("construct").size())


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--cands", nargs="*")
    ap.add_argument("--corpora", nargs="*")
    ap.add_argument("--per-corpus", action="store_true")
    ap.add_argument("--all", action="store_true", help="include non-headline corpora")
    ap.add_argument("--scale-mode", default="unit", choices=["unit", "corpus", "shrink", "global"])
    ap.add_argument("--pooled", action="store_true", help="pooled (across units) AUROC instead of per-unit mean")
    ap.add_argument("--scale-tag", default=None, help="tag supplying the global (LODO) scale constants")
    ap.add_argument("--center-c0", type=float, default=0.0,
                    help="> 0: shrink unit centres toward LODO population centres (prior strength in windows)")
    a = ap.parse_args()
    M.SCALE_MODE = a.scale_mode
    global SCALE_TAG
    SCALE_TAG = a.scale_tag
    M.CENTER_C0 = a.center_c0
    global POOLED
    POOLED = a.pooled
    t = evaluate(a.tag, a.window, a.cands, a.corpora, not a.all)
    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    if a.per_corpus:
        print(t.to_string(index=False, float_format=fmt))
    print(summary(t).to_string(float_format=fmt))


if __name__ == "__main__":
    main()
