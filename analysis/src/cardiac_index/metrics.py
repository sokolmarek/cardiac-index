"""Standardisation, fusion and evaluation metrics on scored benchmark windows.

Every feature gets an a-priori arousal direction (DIR; fixed from physiology, never fitted). Features are
standardised within (unit, channel, fold) against that fold's calibration windows only (median / robust scale),
so scores are self-referenced and pooled metrics are meaningful. Metrics:
- auc_subj:  mean over units (and folds) of the per-unit AUROC rest vs condition windows;
- auc_pooled: AUROC over all units' standardised windows;
- rho_grade: mean per-unit Spearman between designed level (rest = 0) and score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

DIR = {
    "pp0_ks": 1, "pp0_ks_signed": 1, "pp0_z_loc": 1, "pp0_z_med": 1, "pp0_z_disp": 1, "pp0_nll": 1,
    "pp8_ks": 1, "pp8_ks_signed": 1, "pp8_z_loc": 1, "pp8_z_med": 1, "pp8_z_disp": 1, "pp8_nll": 1,
    "pp0_rdist": 1, "pp0_rlogdet": -1, "pp0_rlevel": 1, "pp8_rdist": 1, "pp8_rlogdet": -1, "pp8_rlevel": 1,
    "rg4_dist": 1, "rg4_logdet": -1, "rg4_level": 1, "rg8_dist": 1, "rg8_logdet": -1, "rg8_level": 1,
    "pp0_ad": 1, "pp0_cvm": 1, "pp8_ad": 1, "pp8_cvm": 1,
    "hrv_hr": 1, "hrv_hr_med": 1, "hrv_rmssd": -1, "hrv_sdnn": -1, "hrv_sd1": -1, "hrv_sd2": -1, "hrv_sd1_sd2": -1,
    "hrv_baevsky": 1,
    "eda_level": 1, "eda_scr": 1,
    "op3_g": 1, "rgp4_dist": 1,
    # iteration 4 geometry (geom2): distances and rest-weighted statistics, all departures (+1)
    **{f"{f}_{s}": 1 for f in ("t4", "tm", "tk") for s in ("dist", "mah", "mahP", "mahD")}, "tk_rdist": 1, "tk_r2": 1, "tk_r14": 1, "t4_vel": 1, "tk_vel": 1,
}
LOG_FEATURES = {"hrv_rmssd", "hrv_sdnn", "hrv_sd1", "hrv_sd2", "hrv_baevsky"}
KEYS = ["corpus", "unit", "channel", "fold"]
SCALE_MODE = "unit"
FIXED_CENTER: pd.Series | None = None     # population centres (direction-signed); used when CENTER_C0 > 0
CENTER_C0 = 0.0                            # prior strength in calibration windows: w = n_cal / (n_cal + C0)
FIXED_SCALE: pd.Series | None = None      # per-feature constants for scale_mode "fixed" (e.g. LODO medians)


def standardise(df: pd.DataFrame, feats=None, min_scale: float = 1e-6, scale_mode: str | None = None) -> pd.DataFrame:
    """scale_mode: "unit" (default: the unit's own calibration spread), "corpus" (median unit spread of the corpus
    and channel: label-free population scale), "shrink" (geometric mean of the two)."""
    scale_mode = scale_mode or SCALE_MODE
    feats = [f for f in (feats or DIR) if f in df.columns]
    out = df.copy()
    for f in feats:
        x = out[f].astype(float)
        if f in LOG_FEATURES:
            x = np.log(x.clip(lower=1e-6))
        out[f] = x * DIR[f]
    use_prior = CENTER_C0 > 0 and FIXED_CENTER is not None and scale_mode == "fixed"
    if not (out.role == "calib_fit").any() and not use_prior:   # no calibration window at this W: unscorable
        out[feats] = np.nan
        return out
    if use_prior and not (out.role == "calib_fit").any():
        idx = out.set_index(KEYS).index
        for f in feats:
            c = np.nan if f.startswith(("hrv_", "eda_")) else FIXED_CENTER.get(f, np.nan)
            out[f] = (out[f].to_numpy() - c) / FIXED_SCALE.get(f, np.nan)
        return out
    cal = out[out.role == "calib_fit"].groupby(KEYS)[feats]
    med = cal.median()
    iqr = (cal.quantile(0.75) - cal.quantile(0.25)) / 1.349
    sd = cal.std()
    scale = iqr.where(iqr > min_scale, sd)
    n_cal = cal.size()
    # fewer than 3 calibration windows (short baselines): the unit's spread is unestimable -> the median spread of
    # the other units of the same corpus and channel (label-free population fallback)
    ok = (n_cal.reindex(scale.index) >= 3).to_numpy()
    scale = scale.where(pd.DataFrame(np.repeat(ok[:, None], scale.shape[1], axis=1), index=scale.index,
                                     columns=scale.columns))
    pop = scale.groupby(level=["corpus", "channel"]).transform("median")
    scale = scale.fillna(pop)
    if scale_mode == "corpus":
        scale = pop
    elif scale_mode == "fixed":
        scale = pd.DataFrame({f: np.full(len(scale), FIXED_SCALE.get(f, np.nan)) for f in feats}, index=scale.index)
        scale = scale.fillna(pop)
    elif scale_mode == "shrink":
        scale = np.sqrt(scale.clip(lower=min_scale) * pop.clip(lower=min_scale))
    scale = scale.clip(lower=min_scale)
    idx = out.set_index(KEYS).index
    if use_prior:                                   # shrink unit centres toward the population centres
        w = (n_cal / (n_cal + CENTER_C0)).reindex(med.index)
        for f in feats:
            if f in FIXED_CENTER and not f.startswith(("hrv_", "eda_")):   # only dimensionless index statistics
                med[f] = (w * med[f].fillna(FIXED_CENTER[f]) + (1 - w) * FIXED_CENTER[f])
    for f in feats:
        m = med[f].reindex(idx).to_numpy()
        s = scale[f].reindex(idx).to_numpy()
        out[f] = (out[f].to_numpy() - m) / s
    return out


def unit_scales(df: pd.DataFrame, feats=None, min_scale: float = 1e-6) -> pd.DataFrame:
    """Per-unit calibration spreads (robust SD) of the direction-signed features (units with >= 3 windows)."""
    feats = [f for f in (feats or DIR) if f in df.columns]
    x = df[KEYS + ["role"] + feats].copy()
    for f in feats:
        v = x[f].astype(float)
        x[f] = (np.log(v.clip(lower=1e-6)) if f in LOG_FEATURES else v) * DIR[f]
    cal = x[x.role == "calib_fit"].groupby(KEYS)[feats]
    iqr = (cal.quantile(0.75) - cal.quantile(0.25)) / 1.349
    scale = iqr.where(iqr > min_scale, cal.std())
    return scale[(cal.size() >= 3).reindex(scale.index).to_numpy()]


def add_composites(z: pd.DataFrame) -> pd.DataFrame:
    z = z.copy()
    def mean_of(cols):
        cols = [c for c in cols if c in z.columns]
        return z[cols].mean(axis=1, skipna=False) * np.sqrt(len(cols)) / len(cols) if cols else np.nan
    z["pp0_fused"] = mean_of(["pp0_z_loc", "pp0_z_disp"])
    z["pp8_fused"] = mean_of(["pp8_z_loc", "pp8_z_disp"])
    z["rg4_fused"] = mean_of(["rg4_level", "rg4_logdet"])
    z["idx_unsigned"] = mean_of(["pp8_ks", "rg4_dist"])
    z["idx_signed"] = mean_of(["pp8_ks_signed", "rg4_level", "rg4_logdet"])
    z["idx_full"] = mean_of(["pp0_z_loc", "pp0_z_disp", "pp8_z_disp", "rg4_level", "rg4_logdet"])
    z["hrv_composite"] = mean_of(["hrv_hr", "hrv_rmssd"])
    return z


def still_mask(df: pd.DataFrame, q: float = 0.9, max_art: float = 0.1) -> pd.Series:
    """Windows as still as the person's own calibration windows (acc_dyn <= their q-quantile) and with few
    rejected beats. Windows without an accelerometer pass on the artefact criterion alone."""
    if "acc_dyn" not in df:
        df = df.assign(acc_dyn=np.nan)
    cal = df[df.role == "calib_fit"].groupby(KEYS)["acc_dyn"].quantile(q)
    thr = cal.reindex(df.set_index(KEYS).index).to_numpy()
    acc = df["acc_dyn"].to_numpy(dtype=float) if "acc_dyn" in df else np.full(len(df), np.nan)
    ok_acc = ~(np.isfinite(acc) & np.isfinite(thr)) | (acc <= thr)
    ok_art = df["art_frac"].fillna(0).to_numpy() <= max_art if "art_frac" in df else True
    return pd.Series(ok_acc & ok_art, index=df.index)


def _auc(y, s):
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def unit_aucs(d: pd.DataFrame, score: np.ndarray) -> pd.Series:
    """Vectorised per-unit AUROC (Mann-Whitney with mid-ranks) of `score` for label d.y within KEYS groups."""
    x = pd.DataFrame({"g": d.groupby(KEYS, sort=False).ngroup().to_numpy(), "y": d.y.to_numpy(), "s": score})
    x = x[np.isfinite(x.s)]
    x["r"] = x.groupby("g").s.rank(method="average")
    agg = x.groupby("g").agg(n1=("y", "sum"), n=("y", "size"))
    rs = x[x.y == 1].groupby("g").r.sum()
    agg["rs"] = rs.reindex(agg.index).fillna(0)
    n0 = agg.n - agg.n1
    auc = (agg.rs - agg.n1 * (agg.n1 + 1) / 2) / (agg.n1 * n0)
    return auc.where((agg.n1 > 0) & (n0 > 0))


def evaluate(z: pd.DataFrame, construct: str, feats: list[str]) -> pd.DataFrame:
    """Rows: feature; columns: auc_subj, auc_pooled, rho_grade, n_units."""
    neg = z[z.role == "rest"]
    pos = z[(z.role == "cond") & (z.construct == construct)]
    d = pd.concat([neg.assign(y=0), pos.assign(y=1)])
    res = []
    for f in feats:
        if f not in d.columns:
            continue
        per = []
        rhos = []
        for key, g in d.groupby(KEYS):
            per.append(_auc(g.y.to_numpy(), g[f].to_numpy(dtype=float)))
            lv = np.where(g.y == 0, 0.0, g.level.to_numpy(dtype=float))
            ok = np.isfinite(lv) & np.isfinite(g[f].to_numpy(dtype=float))
            if ok.sum() > 5 and len(np.unique(lv[ok])) > 2:
                rhos.append(stats.spearmanr(lv[ok], g[f].to_numpy(dtype=float)[ok])[0])
        per = np.asarray(per, float)
        # average folds within unit first
        res.append({"feature": f, "auc_subj": np.nanmean(per), "auc_pooled": _auc(d.y.to_numpy(), d[f].to_numpy(dtype=float)),
                    "rho_grade": np.nanmean(rhos) if rhos else np.nan, "n_units": d.unit.nunique(),
                    "n_pos": int(d.y.sum()), "n_neg": int((d.y == 0).sum())})
    return pd.DataFrame(res).set_index("feature")
