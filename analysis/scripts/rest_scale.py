"""Rest-calibrated scaling of the index components, computed without the held-out dataset family.

Each component is the person's departure from their own calibration median (direction-signed, log where the feature
is log-scaled) divided by a population constant: the typical spread of that departure in HELD-OUT resting windows,
i.e. the median over donor corpora of the per-corpus median unit(-fold) robust SD (IQR / 1.349). Donor corpora exclude
the held-out corpus and every corpus of its family (xeval.FAMILY: CLARE with CL-Drive, the five AdVitam experiments).
Spreads are taken directly on the centred departures (x - calibration median), so no constant of the held-out corpus
enters through an earlier standardisation. Only resting windows are used, never task labels.

    rest_components(z, tag, W, corpus) -> DataFrame of K, D, S (and any other requested features) in rest units
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import xeval as X  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

COMPONENTS = {"K": "pp0_ks", "D": "rg4_dist", "S": "pp0_ks_signed"}
MIN_REST = 4              # finite held-out rest windows per unit-fold for a spread estimate
_CACHE: dict = {}


def _key(tag: str, W: int) -> tuple:
    return (tag, W, X.SCALE_TAG, M.SCALE_MODE, M.CENTER_C0, X.FAMILY_EXCLUDE)


def donor_spreads(tag: str, W: int) -> pd.DataFrame:
    """corpus x feature: median over unit-folds of the robust SD of held-out rest departures (unscaled units)."""
    k = _key(tag, W)
    if k not in _CACHE:
        rows = {}
        for c in X.CONDS:
            z = X.load_z(tag, W, c, scale_mode="global")
            if z is None or not (z.role == "rest").any():
                continue
            A = X.scale_const(tag, W, c)
            feats = [f for f in M.DIR if f in z.columns]
            g = z[z.role == "rest"].groupby(M.KEYS)[feats]
            n = g.count()
            sp = (g.quantile(0.75) - g.quantile(0.25)) / 1.349
            sp = sp.where((n >= MIN_REST) & (sp > 1e-9))
            med = sp.median()
            if med.notna().any():
                rows[c] = med * A.reindex(med.index)
        _CACHE[k] = pd.DataFrame(rows).T
    return _CACHE[k]


def rest_const(tag: str, W: int, corpus: str) -> pd.Series:
    t = donor_spreads(tag, W)
    return t.loc[[c for c in t.index if X.donor(c, corpus)]].median()


def rest_components(z: pd.DataFrame, tag: str, W: int, corpus: str, comps: dict | None = None) -> pd.DataFrame:
    """z: output of X.load_z(tag, W, corpus) in "global" mode. Returns the requested components in rest units."""
    comps = comps or COMPONENTS
    A = X.scale_const(tag, W, corpus)
    R = rest_const(tag, W, corpus)
    out = pd.DataFrame(index=z.index)
    for k, f in comps.items():
        v = z[f].to_numpy(float) if f in z else np.full(len(z), np.nan)
        out[k] = v * A.get(f, np.nan) / R.get(f, np.nan)
    return out


def index(z: pd.DataFrame, tag: str, W: int, corpus: str) -> np.ndarray:
    c = rest_components(z, tag, W, corpus)
    return ((c.K + c.D + c.S) / np.sqrt(3)).to_numpy(float)
