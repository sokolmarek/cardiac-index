"""Every number quoted in the manuscript, from one pipeline and one metric definition.

Windows: tag `paper3` = the 10-120 s windows computed from the saved beat streams (tag `iter6c`; 2-fold cross-fitted
protocol baseline; calibration delay vectors inside the rest segment), plus the EDA and accelerometer columns of the
identical windows of tag `paper` (W = 30, 60 s).

Index: I = (K~ + D~ + S~)/sqrt(3). K and S are the Kolmogorov misfit and the signed Kolmogorov statistic of the beat
intervals rescaled by the person's resting renewal inverse Gaussian model; D is the affine-invariant Riemannian
distance of the 4-lag delay embedding from the person's resting reference. ~: the departure from the person's
calibration median divided by its typical spread in held-out resting windows of other datasets (rest_scale.py; donor
datasets outside the held-out dataset's family; rest windows only, never task labels). The constants always come from
the protocol windows (CONST_TAG), also when the reference itself is shorter or chosen differently. Comparators:
leave-one-family-out population scale constants of the calibration spreads (xeval "global"). The person's own
baseline supplies the centre and the reference models.

Metric: per-unit AUROC, rest windows vs windows of the corpus's primary construct, where a unit is one person's
calibrated session and the two cross-fitting folds are averaged; mean over units within a corpus; headline = mean over
corpora (6 stress, 12 load; 11 load at 120 s, where SenseCobot's 90-s baseline holds no held-out rest window).
Uncertainty: hierarchical bootstrap (stats_ci.hier_boot: persons within datasets; dataset families as blocks when
datasets are resampled), B = 2000.

    python scripts/paper_numbers.py [--build] [--only main,devices,...]
Outputs: reports/paper/numbers.json, reports/paper/NUMBERS.md, reports/paper/units_W*.parquet
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X  # noqa: E402
import rest_scale as RS  # noqa: E402
import stats_ci as SC  # noqa: E402
from analysis_extra import residualise  # noqa: E402
from eval_suite import md_table  # noqa: E402
from lodo_learned import FAMILIES, design  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs/benchmark")
OUT = REPO / "reports/paper"
TAG = "paper3"            # windows of the manuscript
CONST_TAG = "paper3"      # population constants (protocol baselines), used for every reference variant
SRC_TAG = "iter6c"        # windows computed from the saved beat streams (iter6_windows.py)
WS = (10, 15, 30, 60, 90, 120)
K7 = ["unit", "channel", "fold", "rec", "t0", "role", "name"]
COMPARATORS = ["H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4", "H_HRV", "H_RMSSD", "H_SDNN", "H_SD1SD2", "H_BAE"]
BOOT_VS = ["H_HR", "H_absHR", "H_dep2", "H_dep4"]
ABL = ["I", "C_K", "C_D", "C_S", "C_KD", "C_KS", "C_DS"]
r2, r3 = np.sqrt(2), np.sqrt(3)
NUM: dict = {}
MD: list[str] = []


# ------------------------------------------------------------------------------------------------ build tag `paper`

def build():
    """paper3 = SRC_TAG windows + the EDA / accelerometer columns of the identical windows of tag `paper` (which took
    them from the `final` windows at 30 and 60 s)."""
    for W in WS:
        od = RUNS / TAG / f"W{W}"
        od.mkdir(parents=True, exist_ok=True)
        for f in sorted((RUNS / SRC_TAG / f"W{W}").glob("*.parquet")):
            s = pd.read_parquet(f)
            n0 = len(s)
            pp = RUNS / "paper" / f"W{W}" / f.name
            if pp.exists():
                fd = pd.read_parquet(pp)
                cols = [c for c in ("eda_level", "eda_scr", "acc_dyn") if c in fd]
                if cols:
                    s = s.merge(fd[K7 + cols], on=K7, how="left")
            assert len(s) == n0, f
            s.to_parquet(od / f.name)
        print(f"built {TAG}/W{W}", flush=True)


# ------------------------------------------------------------------------------------------------ scores

def components(z: pd.DataFrame, W: int) -> dict:
    """Rest-scaled components K~, D~, S~ of one corpus's standardised windows (rest_scale.py). z was standardised with
    the scale constants of CONST_TAG (directly, or through X.SCALE_TAG for another reference variant)."""
    n = len(z)
    if not n:
        return {k: np.full(0, np.nan) for k in RS.COMPONENTS}
    assert X.SCALE_TAG in (None, CONST_TAG), X.SCALE_TAG
    c = z.corpus.iloc[0]
    A, R = X.scale_const(CONST_TAG, W, c), RS.rest_const(CONST_TAG, W, c)
    return {k: (z[f].to_numpy(float) if f in z else np.full(n, np.nan)) * A.get(f, np.nan) / R.get(f, np.nan)
            for k, f in RS.COMPONENTS.items()}


def scores(z: pd.DataFrame, W: int) -> dict:
    cs = X.all_cands(z)
    g = lambda c: z[c].to_numpy(float) if c in z else np.full(len(z), np.nan)  # noqa: E731
    cs["H_RMSSD"], cs["H_SDNN"], cs["H_SD1SD2"] = g("hrv_rmssd"), g("hrv_sdnn"), g("hrv_sd1_sd2")
    k = components(z, W)
    K, D, S = k["K"], k["D"], k["S"]
    cs["I"] = (K + D + S) / r3
    cs["C_K"], cs["C_D"], cs["C_S"] = K, D, S
    cs["C_KD"], cs["C_KS"], cs["C_DS"] = (K + D) / r2, (K + S) / r2, (D + S) / r2
    cs["I_E"] = (K + D + S + g("eda_level") + g("eda_scr")) / np.sqrt(5)
    return cs


def joint_mask(vals: dict) -> np.ndarray:
    """Windows on which every score of a comparison is defined, so that all scores are evaluated on the same
    windows. A score that is undefined on the whole corpus-channel (e.g. EDA without an EDA channel, or K and D
    from a 30-s baseline without the prior) does not restrict the mask."""
    fin = [np.isfinite(v) for v in vals.values() if np.isfinite(v).any()]
    n = len(next(iter(vals.values())))
    return np.logical_and.reduce(fin) if fin else np.zeros(n, bool)


def unit_rows(tag: str, W: int, names: list[str], first_channel: bool = True, scale_tag: str | None = None,
              keep=None, resid: bool | str = False, corpora=None, construct_of=None, joint: bool = True,
              include=()) -> pd.DataFrame:
    """Per-unit AUROC table (folds averaged). keep(z) -> boolean mask of windows to keep (e.g. still windows).
    resid: regress every score on dHR and |dHR| ("quad": also dHR^2) within the unit first. construct_of(corpus) ->
    list of constructs; default = the primary construct vs rest. joint: evaluate every score on the windows where all
    scores of the comparison are defined. include: non-headline corpora to add (sensitivity analyses)."""
    X.SCALE_TAG = scale_tag
    out = []
    for c, cfg in X.CONDS.items():
        if not (X.headline(c) or (c in include and cfg.get("primary"))) or (corpora and c not in corpora):
            continue
        z = X.load_z(tag, W, c, first_channel=False)
        if z is None:
            continue
        z = z.reset_index(drop=True)
        chans = list(dict.fromkeys(z.channel))
        for ch in chans[:1] if first_channel else chans:
            zc = z[z.channel == ch].reset_index(drop=True)
            full = scores(zc, W)
            cons = construct_of(c) if construct_of else [cfg["primary"][0]]
            for con in cons:
                d = X.detection(zc, con)
                if keep is not None:
                    d = d[keep(zc).reindex(d.index).fillna(False).to_numpy(bool)]
                if d.y.nunique() < 2:
                    continue
                pos = d.index.to_numpy()
                d = d.reset_index(drop=True)
                gid = d.groupby(M.KEYS, sort=False).ngroup()
                meta = d.groupby(M.KEYS, sort=False).agg(unit=("unit", "first"), modality=("modality", "first"),
                                                          site=("site", "first"),
                                                          participant=("participant", "first")).reset_index(drop=True)
                rows = meta.copy()
                vals = {s: np.asarray(full[s], float)[pos] for s in names}
                if joint:
                    mv = dict(vals, _hr=np.asarray(full["H_HR"], float)[pos]) if resid else vals
                    m = joint_mask(mv)
                    vals = {s: np.where(m, v, np.nan) for s, v in vals.items()}
                for s in names:
                    v = vals[s]
                    if resid:
                        v = residualise(d, v, quad=(resid == "quad"))
                    a = M.unit_aucs(d, v)
                    rows[s] = a.reindex(range(len(rows))).to_numpy()
                rows = rows.groupby(["unit", "participant", "modality", "site"], as_index=False)[names].mean()
                out.append(rows.assign(corpus=c, construct=con, channel=ch, primary=cfg["primary"][0]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fold_avg_auc(d: pd.DataFrame, s: np.ndarray) -> float:
    """Mean over units of the fold-averaged per-(unit, channel, fold) AUROC (the manuscript's metric)."""
    a = M.unit_aucs(d, np.asarray(s, float))
    units = d.groupby(M.KEYS, sort=False).unit.first().reset_index(drop=True)
    return float(pd.Series(a.reindex(range(len(units))).to_numpy()).groupby(units.to_numpy()).mean().mean())


def pooled_rows(tag: str, W: int, names: list[str]) -> pd.DataFrame:
    """Secondary metric: within-corpus pooled AUROC (all units' windows of a fold together, folds averaged) on the
    same joint window mask, plus the median number of rest and task windows per unit-fold."""
    rows = []
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        z = X.load_z(tag, W, c)
        if z is None:
            continue
        z = z.reset_index(drop=True)
        full = scores(z, W)
        con = cfg["primary"][0]
        d = X.detection(z, con)
        if d.y.nunique() < 2:
            continue
        pos = d.index.to_numpy()
        vals = {s_: np.asarray(full[s_], float)[pos] for s_ in names}
        m = joint_mask(vals)
        y, fold = d.y.to_numpy(), d.fold.to_numpy()
        r = {"corpus": c, "construct": con}
        for s_ in names:
            r[s_] = float(np.nanmean([M._auc(y[(fold == f) & m], vals[s_][(fold == f) & m]) for f in np.unique(fold)]))
        cnt = d[m].groupby(M.KEYS).y.agg(neg=lambda v: int((v == 0).sum()), pos=lambda v: int((v == 1).sum()))
        r["neg_per_unit_fold_median"] = float(cnt.neg.median())
        r["pos_per_unit_fold_median"] = float(cnt.pos.median())
        rows.append(r)
    return pd.DataFrame(rows)


def headline_means(p: pd.DataFrame, names: list[str]) -> dict:
    res = {}
    for con, g in p.groupby("construct"):
        cm = g.groupby("corpus")[names].mean()
        res[con] = {"n_corpora": int(len(cm)), "n_units": int(g[names[0]].notna().sum()), "n_rows": int(len(g)),
                    **{s: float(cm[s].mean()) for s in names},
                    **{f"{s}_wins": int((cm[s] >= cm.max(axis=1) - 1e-12).sum()) for s in names}}
    return res


def boot(p: pd.DataFrame, a: str, vs: list[str], B: int = 2000) -> dict:
    res = {}
    for con, g in p.groupby("construct"):
        names = [a] + vs
        r = {}
        for fixed in (True, False):
            pt, dr = SC.hier_boot(g, names, B=B, fixed_corpora=fixed)
            key = "fixed" if fixed else "resampled"
            r[f"{a}_ci_{key}"] = [float(np.nanquantile(dr[:, 0], 0.025)), float(np.nanquantile(dr[:, 0], 0.975))]
            for j, s in enumerate(vs, 1):
                d = dr[:, 0] - dr[:, j]
                r[f"{a}-{s}_{key}"] = {"diff": float(pt[0] - pt[j]), "lo": float(np.nanquantile(d, 0.025)),
                                       "hi": float(np.nanquantile(d, 0.975)), "p_le0": float(np.nanmean(d <= 0))}
        res[con] = r
    return res


def hodges_lehmann(d: np.ndarray) -> float:
    """Median of the Walsh averages: the location estimate that matches the Wilcoxon signed-rank test (the plain
    median can be 0 when many units tie, e.g. at AUROC 1.0, although the test is significant)."""
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def wilcoxon_holm(p: pd.DataFrame, a: str, vs: list[str]) -> dict:
    """Per dataset, Wilcoxon signed-rank test of the per-person AUROC difference (a person's sessions are averaged
    first, so a person enters once), Holm-adjusted across datasets."""
    res = {}
    for con, g in p.groupby("construct"):
        r = {}
        for s in vs:
            pv, sign = [], []
            for c, h in g.groupby("corpus"):
                dd = (h[a] - h[s]).groupby(h.participant.astype(str)).mean().dropna()
                if len(dd) >= 6 and (dd != 0).any():
                    pv.append(stats.wilcoxon(dd).pvalue)
                    sign.append(np.sign(hodges_lehmann(dd.to_numpy())))
            adj = SC.holm(pv) if pv else []
            r[s] = {"corpora": len(pv), "better": int(sum((q < 0.05) and (t > 0) for q, t in zip(adj, sign))),
                    "worse": int(sum((q < 0.05) and (t < 0) for q, t in zip(adj, sign)))}
        res[con] = r
    return res


def tost(d: np.ndarray, margin: float = 0.05) -> dict:
    d = d[np.isfinite(d)]
    n, m, se = len(d), float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d)))
    t1, t2 = (m + margin) / se, (m - margin) / se
    p = max(1 - stats.t.cdf(t1, n - 1), stats.t.cdf(t2, n - 1))
    q = stats.t.ppf(0.95, n - 1)
    return {"pairs": n, "mean_diff": m, "ci90": [m - q * se, m + q * se], "tost_p": float(p)}


def md(title: str, t: pd.DataFrame):
    MD.extend([f"\n## {title}\n", md_table(t.round(4) if hasattr(t, "round") else t)])


# ------------------------------------------------------------------------------------------------ analyses

def a_main():
    names = ["I"] + COMPARATORS
    NUM["main"] = {}
    for W in WS:
        p = unit_rows(TAG, W, names)
        p.to_parquet(OUT / f"units_W{W}.parquet")
        h = headline_means(p, names)
        entry = {"means": h, "boot": boot(p, "I", BOOT_VS), "wilcoxon": wilcoxon_holm(p, "I", BOOT_VS)}
        NUM["main"][W] = entry
        t = pd.DataFrame({con: {s: h[con][s] for s in names} for con in h}).T
        md(f"Detection, W = {W} s (headline means; per-unit AUROC)", t.reset_index())
        per = p.groupby(["construct", "corpus"])[names].mean().reset_index()
        per["units"] = p.groupby(["construct", "corpus"]).I.count().to_numpy()      # units with a defined AUROC
        per["units_rows"] = p.groupby(["construct", "corpus"]).size().to_numpy()
        NUM["main"][W]["per_corpus"] = per.to_dict(orient="records")
        NUM["main"][W]["unmatched_means"] = headline_means(unit_rows(TAG, W, names, joint=False), names)
        pt = pooled_rows(TAG, W, names)
        NUM["main"][W]["pooled"] = {"per_corpus": pt.to_dict(orient="records"),
                                    "means": pt.groupby("construct")[names].mean().to_dict(orient="index")}
        md(f"Pooled within-corpus AUROC (secondary metric), W = {W} s", pt)
        md(f"Per corpus, W = {W} s", per[["construct", "corpus", "units", "I", "H_HR", "H_absHR", "H_dep4"]])


def a_advantages():
    """Reliability across persons and datasets (units tables of a_main): share of persons detected (unit AUROC >= 0.8)
    and read backwards (< 0.4), each dataset weighted equally over both constructs; worst dataset; datasets below 0.6.
    Intervals for the backwards share with the hierarchical bootstrap (persons; families as blocks)."""
    names = ["I"] + COMPARATORS
    NUM["advantages"] = {}
    for W in WS:
        p = pd.read_parquet(OUT / f"units_W{W}.parquet")
        cm = p.groupby(["construct", "corpus"])[names].mean()
        res = {"worst_dataset": cm.min().to_dict(), "n_below_0.6": (cm < 0.6).sum().to_dict(),
               "n_datasets": int(len(cm)),
               "mean_both": cm.groupby(level=0).mean().mean().to_dict()}
        for lab, fn in (("detected", lambda v: v >= 0.8), ("reversed", lambda v: v < 0.4)):
            q = p.copy()
            for s_ in names:
                q[s_] = np.where(q[s_].notna(), fn(q[s_]).astype(float), np.nan)
            # every person weighs the same: the shares of a person's sessions are averaged first
            q = q.assign(participant=q.participant.astype(str)).groupby(
                ["construct", "corpus", "participant"], as_index=False)[names].mean()
            res[f"persons_{lab}"] = q.groupby(["construct", "corpus"])[names].mean().mean().to_dict()
            if lab == "reversed":
                qq = q.assign(construct="both")
                res["boot_reversed"] = boot(qq, "I", ["H_HR", "H_absHR", "H_dep2", "H_dep4"])["both"]
        NUM["advantages"][W] = res
        md(f"Reliability, W = {W} s", pd.DataFrame({k: res[k] for k in ("mean_both", "worst_dataset", "n_below_0.6",
                                                                          "persons_detected", "persons_reversed")})
           .reset_index())


def a_development():
    """The earlier formulation (L, the mean residual of the history model, instead of S; calibration-spread constants)
    against the index, on the windows on which both are defined."""
    names = ["I", "I_KSA", "H_HR", "H_dep4"]
    NUM["development"] = {}
    for W in WS:
        p = unit_rows(TAG, W, names)
        NUM["development"][W] = {"means": headline_means(p, names), "boot": boot(p, "I", ["I_KSA"])}
        md(f"Earlier formulation (K + D + L) against the index, W = {W} s",
           pd.DataFrame({k: {s: v[s] for s in names} for k, v in NUM["development"][W]["means"].items()}).T
           .reset_index())


def a_ablation():
    NUM["ablation"] = {}
    for W in WS:
        p = unit_rows(TAG, W, ABL)
        NUM["ablation"][W] = headline_means(p, ABL)
        md(f"Component ablation, W = {W} s", pd.DataFrame({k: {s: v[s] for s in ABL}
                                                            for k, v in NUM["ablation"][W].items()}).T.reset_index())


def a_beyond_hr():
    names = ["I", "C_D", "H_dep4", "H_dep2"]
    NUM["beyond_hr"] = {}
    for W in WS:
        p = unit_rows(TAG, W, names, resid=True)
        pq = unit_rows(TAG, W, names, resid="quad")
        NUM["beyond_hr"][W] = {"resid": headline_means(p, names), "boot": boot(p, "I", ["H_dep4", "H_dep2"]),
                               "resid_quad": headline_means(pq, names),
                               "boot_quad": boot(pq, "I", ["H_dep4", "H_dep2"])}
        md(f"Residual after dHR, |dHR| (within unit), W = {W} s",
           pd.DataFrame({k: {s: v[s] for s in names} for k, v in NUM["beyond_hr"][W]["resid"].items()}).T.reset_index())
        md(f"Residual after dHR, |dHR|, dHR^2 (within unit), W = {W} s",
           pd.DataFrame({k: {s: v[s] for s in names} for k, v in NUM["beyond_hr"][W]["resid_quad"].items()}).T
           .reset_index())


def a_devices():
    names = ["I", "H_HR", "H_absHR", "H_dep4"]
    NUM["devices"] = {}
    for W in WS:
        p = unit_rows(TAG, W, names, first_channel=False)
        by_channel = p.groupby(["corpus", "construct", "modality", "site", "channel"])
        # A session with just one retained class is represented but has no AUROC.
        per = by_channel[names].mean().join(by_channel.I.agg(units="size", scorable="count")).reset_index()
        multi = per[per.corpus.isin(per.groupby("corpus").channel.nunique().loc[lambda s: s > 1].index)]
        # one PPG-minus-ECG difference per person-session: only when every score is defined on the ECG channel and
        # on the PPG channel(s); several PPG channels of one person are averaged (the person is the cluster)
        pairs = []
        for (c, u, pid), g in p.groupby(["corpus", "unit", "participant"]):
            ecg = g[(g.modality == "ecg") & g[names].notna().all(axis=1)]
            if not len(ecg):
                continue
            for site, pg in g[(g.modality != "ecg") & g[names].notna().all(axis=1)].groupby("site"):
                pairs.append({"corpus": c, "unit": u, "participant": str(pid), "site": site,
                              **{s: float(pg[s].mean() - ecg[s].iloc[0]) for s in names}})
        pr = pd.DataFrame(pairs)
        # the person is the independent unit of the equivalence tests: sessions (and sites) of a person are averaged
        per_person = pr.groupby(["corpus", "participant"])[names].mean().reset_index()
        per_person_site = pr.groupby(["site", "corpus", "participant"])[names].mean().reset_index()
        NUM["devices"][W] = {"per_channel": multi.to_dict(orient="records"),
                             "tost": {s: tost(per_person[s].to_numpy()) for s in names},
                             "tost_by_site": {site: {s: tost(g[s].to_numpy()) for s in names}
                                              for site, g in per_person_site.groupby("site")},
                             "pairs_per_corpus": pr.groupby(["corpus", "site"]).agg(
                                 pairs=("unit", "size"), persons=("participant", "nunique")).reset_index()
                             .to_dict(orient="records")}
        md(f"Devices (corpora with several beat sources), W = {W} s", multi)
        md(f"ECG vs PPG equivalence (PPG - ECG, TOST margin 0.05), W = {W} s",
           pd.DataFrame(NUM["devices"][W]["tost"]).T.reset_index())


def a_still():
    """Motion: windows at least as still as the person's calibration (same-device accelerometer) and <= 10 %
    rejected beats. Movement co-occurs with several stressors (speech, standing, driving), so the filter selects on
    the response; retention is reported, and a corpus enters the mean only with >= 5 scorable units."""
    names = ["I", "H_HR", "H_absHR", "H_dep4"]
    for W in (30, 60):
        p = unit_rows(TAG, W, names, keep=lambda z: M.still_mask(z))
        ret = []
        for c, cfg in X.CONDS.items():
            if not X.headline(c):
                continue
            z = X.load_z(TAG, W, c)
            if z is None:
                continue
            z = z.reset_index(drop=True)
            d = X.detection(z, cfg["primary"][0])
            st = M.still_mask(z).reindex(d.index).to_numpy(bool)
            ret.append({"corpus": c, "construct": cfg["primary"][0],
                        "accelerometer": bool("acc_dyn" in z and z.acc_dyn.notna().mean() > 0.5),
                        "rest_kept": float(st[d.y.to_numpy() == 0].mean()),
                        "task_kept": float(st[d.y.to_numpy() == 1].mean())})
        ret = pd.DataFrame(ret)
        n_ok = p.groupby("corpus").I.apply(lambda v: int(v.notna().sum()))
        per = p.groupby(["construct", "corpus"])[names].mean().reset_index()
        per["units_scorable"] = per.corpus.map(n_ok)
        per = per.merge(ret, on=["corpus", "construct"])
        ok = per[per.units_scorable >= 5]
        NUM[f"still_W{W}"] = {"per_corpus": per.to_dict(orient="records"),
                              "means_min5": ok.groupby("construct")[names].mean().to_dict(orient="index"),
                              "n_corpora_min5": ok.groupby("construct").size().to_dict()}
        md(f"Motion-still windows (W = {W} s): retention and per-corpus AUROC", per)


def a_eda():
    names = ["I", "E_EDA", "I_E", "H_HR", "H_HR_E", "H_absHR_E"]
    NUM["eda"] = {}
    for W in (30, 60):
        p = unit_rows(TAG, W, names)
        have = p.groupby("corpus").E_EDA.apply(lambda s: s.notna().any())
        p = p[p.corpus.isin(have[have].index)]
        NUM["eda"][W] = headline_means(p, names)
        md(f"EDA complement (corpora with EDA), W = {W} s",
           pd.DataFrame({k: {s: v[s] for s in names} for k, v in NUM["eda"][W].items()}).T.reset_index())


def a_grading():
    names = ["I", "C_S", "H_HR", "H_absHR", "H_dep4"]
    NUM["grading"], NUM["grading_task"] = {}, {}
    for W in (30, 60):
        rows, rows_t = [], []
        for c, cfg in X.CONDS.items():
            if not X.headline(c):
                continue
            z = X.load_z(TAG, W, c)
            if z is None:
                continue
            z = z.reset_index(drop=True)
            full = scores(z, W)
            d = X.detection(z, cfg["primary"][0])
            lv = np.where(d.y == 0, 0.0, d.level.to_numpy(float))
            if np.unique(lv[np.isfinite(lv)]).size <= 2:
                continue
            pos = d.index.to_numpy()
            vals = {s: np.asarray(full[s], float)[pos] for s in names}
            m = joint_mask(vals)
            task = (d.y == 1).to_numpy()
            r = {"corpus": c, "construct": cfg["primary"][0]}
            rt = dict(r)
            for s in names:
                v = vals[s]
                rh, rk = [], []
                for _, idx in d.reset_index(drop=True).groupby(["unit"]).indices.items():
                    ok = np.isfinite(lv[idx]) & m[idx]
                    if ok.sum() > 5 and np.unique(lv[idx][ok]).size > 2:
                        rh.append(stats.spearmanr(lv[idx][ok], v[idx][ok])[0])
                    okt = ok & task[idx]                          # task levels only: dose-response without rest
                    if okt.sum() > 5 and np.unique(lv[idx][okt]).size >= 2:
                        rk.append(stats.spearmanr(lv[idx][okt], v[idx][okt])[0])
                r[s] = float(np.nanmean(rh)) if rh else np.nan
                rt[s] = float(np.nanmean(rk)) if rk else np.nan
                rt[f"{s}_units"] = int(np.isfinite(rk).sum()) if rk else 0
            rows.append(r)
            rows_t.append(rt)
        t = pd.DataFrame(rows)
        tt = pd.DataFrame(rows_t)
        NUM["grading"][W] = {"per_corpus": t.to_dict(orient="records"), "mean": t[names].mean().to_dict(),
                             "n_corpora": int(len(t))}
        NUM["grading_task"][W] = {"per_corpus": tt.to_dict(orient="records"), "mean": tt[names].mean().to_dict(),
                                  "n_corpora": int(tt[names[0]].notna().sum())}
        md(f"Dose-response (per-unit Spearman with designed level, rest = 0), W = {W} s", t)
        md(f"Dose-response among task levels only (rest excluded), W = {W} s", tt)


def a_specificity():
    names = ["I", "C_S", "H_HR", "H_absHR", "H_dep4"]
    others = ["recovery", "breathing", "physical", "emotion", "anticipation"]
    NUM["specificity"] = {}
    for W in (30, 60):
        rows = []
        for con in others:
            p = unit_rows(TAG, W, names, construct_of=lambda c: [con])
            if len(p) == 0:
                continue
            cm = p.groupby("corpus")[names].mean()
            rows.append({"state": con, "corpora": len(cm), "units": len(p), **cm.mean().to_dict()})
        t = pd.DataFrame(rows)
        NUM["specificity"][W] = t.to_dict(orient="records")
        md(f"Specificity: non-target states vs rest, W = {W} s (AUROC; > 0.5 = scored as departed)", t)


def a_calibration():
    """Short baselines (the first 30 / 60 / 90 s of the calibration rest, with and without the population prior)
    and references chosen without labels. Constants: those of the protocol windows (CONST_TAG)."""
    names = ["I", "C_S", "C_KD", "H_HR", "H_absHR"]
    NUM["short_baseline"], NUM["baseline_free"] = {}, {}
    for W in (30, 60):
        rows = []
        for base in ("short30", "short60", "short90"):
            for pr in ("", "_prior"):
                tag = base + pr
                if not (RUNS / tag / f"W{W}").exists():
                    continue
                p = unit_rows(tag, W, names, scale_tag=CONST_TAG)
                if len(p) == 0:
                    continue
                h = headline_means(p, names)
                rows.append({"baseline_s": int(base[5:]), "prior": bool(pr),
                             **{f"{con}_{s}": h[con][s] for con in h for s in names},
                             **{f"{con}_units": h[con]["n_units"] for con in h}})
        NUM["short_baseline"][W] = rows
        md(f"Short baselines with / without population prior, W = {W} s", pd.DataFrame(rows))
        rows = []
        for mode in (TAG, "bf_calmest", "bf_calm2", "bf_first", "bf_random", "bf_other_session"):
            p = unit_rows(mode, W, names, scale_tag=CONST_TAG)
            if len(p) == 0:
                continue
            h = headline_means(p, names)
            rows.append({"reference": mode.replace("bf_", "").replace(TAG, "protocol"),
                         **{f"{con}_{s}": h[con][s] for con in h for s in names},
                         **{f"{con}_corpora": h[con]["n_corpora"] for con in h}})
        NUM["baseline_free"][W] = rows
        md(f"Reference choice (label-free alternatives to the protocol baseline), W = {W} s", pd.DataFrame(rows))
    X.SCALE_TAG = None


def a_learned():
    NUM["learned"] = {}
    for W in (30, 60):
        data = {}
        for c, cfg in X.CONDS.items():
            if not X.headline(c):
                continue
            z = X.load_z(TAG, W, c)
            if z is None:
                continue
            d = X.detection(z, cfg["primary"][0]).reset_index(drop=True)
            if d.y.nunique() == 2:
                data[c] = (cfg["primary"][0], d)
        rows = []
        for held, (con, dt) in data.items():
            sc = {"I": np.asarray(scores(dt, W)["I"], float)}
            # training windows of the other families, standardised in the held-out dataset's frame (its constants),
            # so that no data of its family enter the training set, not even through a donor's own constants
            train = {c: X.detection(X.load_z(TAG, W, c, frame=held), cc).reset_index(drop=True)
                     for c, (cc, _) in data.items() if X.donor(c, held)}
            for fam, feats in FAMILIES.items():
                feats = [f for f in feats if f in dt.columns]
                Xs, ys, ws = [], [], []
                for c, d in train.items():
                    Xd, y = design(d, feats), d.y.to_numpy()
                    Xs.append(Xd), ys.append(y), ws.append(np.where(y == 1, 0.5 / max(y.sum(), 1),
                                                                    0.5 / max((1 - y).sum(), 1)))
                # every dataset and class weighs the same, rescaled to mean one so that C keeps its usual meaning
                # (weights summing to the number of datasets regularised the fit thousands of times more strongly)
                w = np.concatenate(ws)
                clf = LogisticRegression(C=0.1, max_iter=2000).fit(np.concatenate(Xs), np.concatenate(ys),
                                                                   sample_weight=w * len(w) / w.sum())
                sc[f"learned_{fam}"] = np.asarray(clf.decision_function(design(dt, feats)), float)
            m = joint_mask(sc)
            row = {"corpus": held, "construct": con, **{k: fold_avg_auc(dt, np.where(m, v, np.nan)) for k, v in sc.items()}}
            rows.append(row)
        t = pd.DataFrame(rows)
        NUM["learned"][W] = t.groupby(["construct", "corpus"])[["I", "learned_index", "learned_hrv"]].mean() \
            .groupby(level=0).mean().to_dict(orient="index")
        md(f"Learned LODO logistic fusion vs closed form (per-unit AUROC), W = {W} s",
           t.groupby("construct")[["I", "learned_index", "learned_hrv"]].mean().reset_index())


def a_cohort():
    rows, adv = [], []
    for c, cfg in X.CONDS.items():
        df = X.raw(TAG, 30, c, first_channel=False)
        if df is None:
            continue
        chans = df.groupby("channel").agg(modality=("modality", "first"), site=("site", "first"))
        cal = df.groupby(["unit", "fold"]).calib_s_used.first()
        if X.family(c) == "AdVitam" and X.headline(c):
            adv.append({"participants": int(df.participant.nunique()), "units": int(df.unit.nunique()), "cal": cal})
        rows.append({"corpus": c, "headline": X.headline(c), "primary": (cfg.get("primary") or [None])[0],
                     "no_rest": bool(cfg.get("no_rest")), "short_baseline": bool(cfg.get("short_baseline")),
                     "participants": int(df.participant.nunique()), "units": int(df.unit.nunique()),
                     "channels": "; ".join(f"{m}/{s}" for m, s in zip(chans.modality, chans.site)),
                     "calib_s_median": float(cal.median())})
    t = pd.DataFrame(rows)
    NUM["cohort"] = t.to_dict(orient="records")
    # the five AdVitam experiments as one row of Table 1 (they stay five datasets of one family in every analysis)
    NUM["cohort_advitam"] = {"experiments": len(adv), "participants": int(sum(a["participants"] for a in adv)),
                             "units": int(sum(a["units"] for a in adv)),
                             "calib_s_median": float(pd.concat([a["cal"] for a in adv]).median()) if adv else np.nan}
    hl = t[t.headline]
    NUM["cohort_totals"] = {"headline_corpora": int(len(hl)), "participants": int(hl.participants.sum()),
                            "units": int(hl.units.sum()),
                            "stress_corpora": int((hl.primary == "stress").sum()),
                            "load_corpora": int((hl.primary == "load").sum()),
                            "all_corpora": int(len(t)), "all_participants": int(t.participants.sum())}
    # units with held-out rest and task windows, and with every score defined on common windows (a_main tables)
    cov = {}
    for W in WS:
        f = OUT / f"units_W{W}.parquet"
        if f.exists():
            p = pd.read_parquet(f)
            cov[W] = {con: {"units": int(len(g)), "all_defined": int(g[["I"] + COMPARATORS].notna().all(axis=1).sum()),
                            "I_defined": int(g.I.notna().sum())} for con, g in p.groupby("construct")}
    NUM["cohort_coverage"] = cov
    md("Cohort (W = 30 s windows)", t)


def a_coverage():
    """Share of primary-construct task seconds in which the causal scores are undefined (runs/online/tau*; the same
    first-channel selection as scripts/dynamics.py). Unit = mean over folds; corpus = mean over units."""
    online = Path("runs/online")
    NUM["coverage"] = {}
    for tau in (10, 30, 60):
        rows = []
        for f in sorted((online / f"tau{tau}").glob("*.parquet")):
            c, cfg = f.stem, X.CONDS.get(f.stem, {})
            if not cfg.get("primary") or not X.headline(c):
                continue
            con = cfg["primary"][0]
            o = pd.read_parquet(f, columns=["unit", "fold", "channel", "modality", "site", "role", "construct", "I",
                                            "z_hr", "z_rmssd", "z_sdnn"])
            o = o[o.channel == o.channel.iloc[0]]
            s = o[(o.role == "cond") & (o.construct == con)]
            if not len(s):
                continue
            s = s.assign(u_I=s.I.isna(), u_HR=s.z_hr.isna(),
                         u_DEP3=(s.z_hr.isna() | s.z_rmssd.isna() | s.z_sdnn.isna()))
            u = s.groupby(["unit", "fold"])[["u_I", "u_HR", "u_DEP3"]].mean().groupby(level="unit").mean()
            rows.append({"corpus": c, "construct": con, "source": f"{o.modality.iloc[0]} {o.site.iloc[0]}",
                         "units": int(len(u)), **u.mean().to_dict()})
        t = pd.DataFrame(rows)
        means = t.groupby("construct")[["u_I", "u_HR", "u_DEP3"]].mean()
        NUM["coverage"][tau] = {"per_corpus": t.to_dict(orient="records"), "means": means.to_dict(orient="index")}
        md(f"Causal index: share of task seconds with the score undefined, tau = {tau} s", t)
        md(f"Causal index: undefined share, mean over corpora, tau = {tau} s", means.reset_index())


def a_sensitivity():
    """Robustness of the headline comparison to the corpus set and to signal quality: (i) the five AdVitam experiments
    (one lab, simulator and ECG system) as one dataset; (ii) leave-one-corpus-out range of the margins; (iii) clean
    windows only (<= 5 % rejected intervals); (iv) the four short-baseline corpora excluded from the headline set
    added back (at 10-30 s windows, where their baselines suffice)."""
    names = ["I"] + BOOT_VS
    extra = ["StressID", "CLAS", "WAUC_MULES", "K-EmoCon"]
    NUM["sensitivity"] = {}
    for W in WS:
        p = pd.read_parquet(OUT / f"units_W{W}.parquet")
        q = p.assign(corpus=p.corpus.where(~p.corpus.str.startswith("DMDT_"), "AdVitam"))
        r14 = p[~p.corpus.isin(["DMDT_EXP1", "DMDT_EXP4"])]              # the two least load-like AdVitam labels
        e = {"advitam_one": {"means": headline_means(q, names), "boot": boot(q, "I", BOOT_VS)},
             "without_exp1_exp4": {"means": headline_means(r14, names), "boot": boot(r14, "I", BOOT_VS)}}
        cm = p.groupby(["construct", "corpus"])[names].mean()
        loco = {}
        for con, g in cm.groupby(level="construct"):
            rng = {}
            for s_ in BOOT_VS:
                v = [float((g.drop(index=(con, c))["I"] - g.drop(index=(con, c))[s_]).mean())
                     for c in g.index.get_level_values("corpus")]
                rng[s_] = [min(v), max(v)]
            loco[con] = rng
        e["loco_margin_range"] = loco
        # clean windows: at most 5 % of the window's beat intervals rejected (all scores on the same clean windows)
        pc = unit_rows(TAG, W, names, keep=lambda z: z.art_frac <= 0.05)
        e["clean_windows"] = {"means": headline_means(pc, names), "boot": boot(pc, "I", BOOT_VS)}
        if W in (10, 15, 30):
            px = unit_rows(TAG, W, names, include=extra)
            e["with_short_baseline"] = {
                "means": headline_means(px, names), "boot": boot(px, "I", BOOT_VS),
                "per_corpus": px[px.corpus.isin(extra)].groupby(["construct", "corpus"])[names].mean()
                .reset_index().to_dict(orient="records")}
            md(f"Sensitivity: short-baseline corpora added back, W = {W} s",
               px[px.corpus.isin(extra)].groupby(["construct", "corpus"])[names].mean().reset_index())
        NUM["sensitivity"][W] = e
        md(f"Sensitivity: AdVitam as one dataset, W = {W} s",
           pd.DataFrame({k: {s_: v[s_] for s_ in names} for k, v in e["advitam_one"]["means"].items()}).T.reset_index())


def a_temporal():
    """Negative control for time since the baseline: in corpora with a later rest block, (i) later rest vs the
    held-out half of the calibration rest (a pure time/drift contrast: 0.5 = no drift detected), (ii) task vs the
    early held-out rest (the standard contrast) and (iii) task vs the later rest (negatives closer in time)."""
    names = ["I", "C_S"] + BOOT_VS
    late = {"ADABASE": "k-drive/baseline", "CLARE": r"baseline_[123]", "UNIVERSE": "eye_closing"}
    NUM["temporal"] = {}
    for W in (30, 60):
        rows = []
        for c, pat in late.items():
            z = X.load_z(TAG, W, c)
            if z is None:
                continue
            z = z.reset_index(drop=True)
            full = scores(z, W)
            con = X.CONDS[c]["primary"][0]
            early = ((z.role == "rest") & (z["name"] == "calib_other_half")).to_numpy()
            lat = ((z.role == "rest") & z["name"].str.contains(pat, regex=True)).to_numpy()
            task = ((z.role == "cond") & (z.construct == con)).to_numpy()
            for lab, pos_m, neg_m in (("late_rest_vs_early_rest", lat, early), ("task_vs_early_rest", task, early),
                                      ("task_vs_late_rest", task, lat)):
                sel = pos_m | neg_m
                d = z[sel].assign(y=pos_m[sel].astype(int)).reset_index(drop=True)
                vals = {s_: np.asarray(full[s_], float)[sel] for s_ in names}
                m = joint_mask(vals)
                r = {"corpus": c, "contrast": lab}
                for s_ in names:
                    r[s_] = fold_avg_auc(d, np.where(m, vals[s_], np.nan))
                a = M.unit_aucs(d, np.where(m, vals["I"], np.nan))
                units = d.groupby(M.KEYS, sort=False).unit.first().reset_index(drop=True)
                r["units"] = int(pd.Series(a.reindex(range(len(units))).to_numpy()).groupby(units.to_numpy())
                                 .mean().notna().sum())
                rows.append(r)
        t = pd.DataFrame(rows)
        NUM["temporal"][W] = t.to_dict(orient="records")
        md(f"Time-since-baseline negative control, W = {W} s (per-unit AUROC)", t)


def a_fingerprint():
    """Component fingerprints: median rest-scaled K~, D~, S~ and dHR in held-out rest and in task windows per corpus,
    and the share of task windows in which the beats were slower than the resting model predicts (S < 0) and in
    which heart rate was below the calibration median (dHR < 0); same joint window mask."""
    comps = {"K": "C_K", "D": "C_D", "S": "C_S", "HR": "H_HR"}
    NUM["fingerprint"] = {}
    for W in WS:
        rows = []
        for c, cfg in X.CONDS.items():
            if not X.headline(c):
                continue
            z = X.load_z(TAG, W, c)
            if z is None:
                continue
            z = z.reset_index(drop=True)
            full = scores(z, W)
            con = cfg["primary"][0]
            for lab, msk in (("rest", (z.role == "rest").to_numpy()),
                             ("task", ((z.role == "cond") & (z.construct == con)).to_numpy())):
                v = {k: np.asarray(full[n], float)[msk] for k, n in comps.items()}
                m = joint_mask(v)
                if not m.any():
                    continue
                rows.append({"corpus": c, "construct": con, "windows": lab,
                             **{k: float(np.median(x[m])) for k, x in v.items()},
                             "S_negative": float(np.mean(v["S"][m] < 0)), "HR_negative": float(np.mean(v["HR"][m] < 0))})
        t = pd.DataFrame(rows)
        NUM["fingerprint"][W] = {"per_corpus": t.to_dict(orient="records"),
                                 "median_over_corpora": t.groupby(["construct", "windows"])
                                 [["K", "D", "S", "HR", "S_negative", "HR_negative"]].median().reset_index()
                                 .to_dict(orient="records")}
        md(f"Component fingerprints (median rest-scaled components), W = {W} s", t)


def a_constants():
    """Deployment constants. Index components: the typical spread of the departure from the calibration median in
    held-out rest (raw units; median over datasets of the median unit-fold robust SD). HR and HRV comparators: the
    median over datasets of the median unit calibration spread. With the leave-one-family-out range that the
    evaluation used."""
    X.SCALE_TAG = None
    rows = []
    hl = [c for c in X.CONDS if X.headline(c)]
    for W in WS:
        t = RS.donor_spreads(CONST_TAG, W)
        for f in RS.COMPONENTS.values():
            if f not in t:
                continue
            lodo = [float(RS.rest_const(CONST_TAG, W, c)[f]) for c in hl if c in X.CONDS]
            rows.append({"W": W, "feature": f, "kind": "rest spread", "all_corpora": float(t[f].median()),
                         "lodo_min": float(np.nanmin(lodo)), "lodo_max": float(np.nanmax(lodo)),
                         "n_corpora": int(t[f].notna().sum())})
        g = pd.concat(X.global_scales(CONST_TAG, W), axis=1)
        for f in ["hrv_hr", "hrv_rmssd", "hrv_sdnn", "hrv_sd1_sd2", "hrv_baevsky"]:
            if f not in g.index:
                continue
            lodo = [float(X.scale_const(CONST_TAG, W, c)[f]) for c in hl]
            rows.append({"W": W, "feature": f, "kind": "calibration spread", "all_corpora": float(g.loc[f].median()),
                         "lodo_min": min(lodo), "lodo_max": max(lodo), "n_corpora": int(g.loc[f].notna().sum())})
    t = pd.DataFrame(rows)
    NUM["constants"] = t.to_dict(orient="records")
    md("Population constants (rest spreads of the index components; calibration spreads of the comparators)", t)


def oneclass(z: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Person-specific one-class Gaussian (novelty) detector: Mahalanobis distance of the standardised features from
    the person's own calibration windows (mean and Ledoit-Wolf-shrunk covariance per unit-fold); no labels."""
    from sklearn.covariance import LedoitWolf
    out = np.full(len(z), np.nan)
    Xall = z[cols].to_numpy(float)
    for _, idx in z.groupby(M.KEYS, sort=False).indices.items():
        cal = idx[(z.role.to_numpy()[idx] == "calib_fit") & np.isfinite(Xall[idx]).all(1)]
        if len(cal) < 4:
            continue
        lw = LedoitWolf().fit(Xall[cal])
        d = Xall[idx] - lw.location_
        ok = np.isfinite(d).all(1)
        out[idx[ok]] = np.sqrt(np.einsum("ij,jk,ik->i", d[ok], lw.precision_, d[ok]))
    return out


def a_oneclass():
    """Learned one-class comparators fitted on the person's calibration windows only: a Gaussian novelty detector on
    the four HRV changes (HR, RMSSD, SDNN, SD1/SD2) and on the three index statistics (K, D, S)."""
    names = ["I", "H_dep4", "O_HRV4", "O_KDS"]
    NUM["oneclass"] = {}
    for W in (30, 60):
        out = []
        for c, cfg in X.CONDS.items():
            if not X.headline(c):
                continue
            z = X.load_z(TAG, W, c)
            if z is None:
                continue
            z = z.reset_index(drop=True)
            full = scores(z, W)
            full["O_HRV4"] = oneclass(z, ["hrv_hr", "hrv_rmssd", "hrv_sdnn", "hrv_sd1_sd2"])
            full["O_KDS"] = oneclass(z, ["pp0_ks", "rg4_dist", "pp0_ks_signed"])
            con = cfg["primary"][0]
            d = X.detection(z, con)
            if d.y.nunique() < 2:
                continue
            pos = d.index.to_numpy()
            d = d.reset_index(drop=True)
            vals = {s_: np.asarray(full[s_], float)[pos] for s_ in names}
            m = joint_mask(vals)
            r = {"corpus": c, "construct": con}
            for s_ in names:
                r[s_] = fold_avg_auc(d, np.where(m, vals[s_], np.nan))
            out.append(r)
        t = pd.DataFrame(out)
        NUM["oneclass"][W] = {"per_corpus": t.to_dict(orient="records"),
                              "means": t.groupby("construct")[names].mean().to_dict(orient="index")}
        md(f"One-class (novelty) comparators fitted on the person's calibration windows, W = {W} s", t)


def a_exploratory():
    """Exploratory analyses of iterations 7 to 9 (their own scripts and JSON outputs), copied here so that every
    number in the manuscript is read from numbers.json."""
    rep = REPO / "reports/benchmark"
    rd = lambda f: json.loads(f.read_text().replace("NaN", "null"))  # noqa: E731
    NUM["iter7"] = {f.stem: rd(f) for f in sorted((rep / "iter7").glob("*.json"))}
    NUM["iter8"] = {f.stem: rd(f) for f in sorted((rep / "iter8").glob("*.json"))}
    # iteration 9: stability of the beat-by-beat score (smoothing) and the exploratory multimodal extension
    NUM["iter9"] = {f.stem: rd(f) for f in sorted((rep / "iter9").glob("*.json"))}
    # leave-one-dataset-out selection among the 66 forms of the final candidate screen (iter6_eval.summarise)
    NUM["screen_lodo"] = {W: v["lodo_select"] for W, v in rd(rep / "iter6/screen2.json").items()}
    # manuscript versions (earlier index left out of the joint window masks): bands and self-reports
    NUM["scoring"] = rd(OUT / "scoring_paper.json")
    NUM["selfreport"] = {W: rd(OUT / f"selfreport_paper_W{W}.json") for W in ("30", "60")
                         if (OUT / f"selfreport_paper_W{W}.json").exists()}


ANALYSES = {"main": a_main, "cohort": a_cohort, "advantages": a_advantages, "development": a_development,
            "ablation": a_ablation, "beyond_hr": a_beyond_hr, "devices": a_devices, "still": a_still, "eda": a_eda,
            "grading": a_grading, "specificity": a_specificity, "calibration": a_calibration, "learned": a_learned,
            "coverage": a_coverage, "sensitivity": a_sensitivity, "temporal": a_temporal,
            "fingerprint": a_fingerprint, "constants": a_constants, "oneclass": a_oneclass,
            "exploratory": a_exploratory}


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.build:
        build()
    X.M.SCALE_MODE = "global"
    jf = OUT / "numbers.json"
    if a.only and jf.exists():
        NUM.update(json.loads(jf.read_text()))
    for k, fn in ANALYSES.items():
        if a.only and k not in a.only.split(","):
            continue
        print(f"== {k}", flush=True)
        fn()
        jf.write_text(json.dumps(NUM, indent=1, default=float))          # save after every analysis
        name = "NUMBERS.md" if not a.only else f"NUMBERS_{a.only.replace(',', '_')}.md"
        (OUT / name).write_text("# Manuscript numbers (scripts/paper_numbers.py)\n" + "\n".join(MD) + "\n")


if __name__ == "__main__":
    main()
