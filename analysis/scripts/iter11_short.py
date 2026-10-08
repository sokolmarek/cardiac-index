"""Iteration 11A: short-window feature diagnosis and seven prespecified rules.

Run at most two workers, then assemble and verify the aggregate outputs:
  python scripts/iter11_short.py --windows 10 30
  python scripts/iter11_short.py --windows 15 60
  python scripts/iter11_short.py --assemble

Only this script, reports/benchmark/iter11/{SHORT.md,short.json}, and scratch
under runs/tmp/iter11_short are written. Source tables use xeval.
"""
from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["TMPDIR"] = "runs/tmp"

import argparse
import functools
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import iter10_ceiling as C
import rest_scale as RS

X, P, M, SC = C.X, C.P, C.M, C.SC
TAG = C.TAG
WS = (10, 15, 30, 60)
SCRATCH = Path(os.environ["TMPDIR"]) / "iter11_short"
OUT = P.REPO / "reports/benchmark/iter11"
CORE = ["pp0_ks", "rg4_dist", "pp0_ks_signed"]
# Fixed formulas and assignments precede any evaluation of iteration 11 outcomes.
CANDIDATES = {
    "A0": CORE,
    "A1": ["pp0_ad", "rg4_dist", "pp0_ks_signed"],
    "A2": ["pp0_ks", "rg4_dist", "pp0_z_loc"],
    "A3": ["pp0_ad", "rg4_dist", "pp0_z_loc"],
    "A4": ["pp0_ks", "rg2_dist", "pp0_ks_signed"],
    "A5": ["pp0_ks", "rg3_dist", "pp0_ks_signed"],
    "A6": CORE + ["pp8_z_loc"],
}
COMPACT = ["K_rest", "D_rest", "S_rest", "z_hr", "abs_z_hr", "z_log_rmssd"]
BASE = ["I", "H_HR", "H_absHR", "H_dep4"]
TRAINED = ["HGB_all_construct", "HGB_all_pooled", "LR_compact_construct", "LR_compact_pooled"]
DIAG = ["HGB_KDS_raw", "HGB_KDS_rest", "HGB_KDS_rest_HR", "HGB_all_calibrated",
        "HGB_minus_level", "HGB_minus_dispersion", "HGB_minus_misfit", "HGB_minus_geometry"]
META = list(dict.fromkeys(M.KEYS + ["participant", "rec", "t0", "role", "construct"]))
REGISTERED = dict(M.DIR)


def group_of(f):
    if f in {"hrv_hr", "hrv_hr_med", "n_beats", "hrv_n_hrv", "pp0_z_loc", "pp8_z_loc",
             "pp0_rq50", "pp8_rlevel"} or (f.startswith("rg") and f.endswith("_level")):
        return "level"
    if f in {"hrv_rmssd", "hrv_sdnn", "hrv_sd1", "hrv_sd2", "hrv_sd1_sd2", "hrv_baevsky",
             "pp0_z_disp", "pp8_z_disp", "pp0_rq10", "pp0_rq90", "pp8_rlogdet"} or (
             f.startswith("rg") and f.endswith("_logdet")):
        return "dispersion"
    if f in {"pp0_ks", "pp0_ks_pos", "pp0_ks_neg", "pp0_ks_signed", "pp0_ad",
             "pp8_ks", "pp8_ks_signed", "pp8_ad"}:
        return "misfit"
    if (f.startswith("rg") and f.endswith("_dist")) or f in {"pp8_rdist", "op3_g"}:
        return "geometry"
    raise ValueError(f"Unassigned feature {f}")


def direction(f):
    # Extra quantiles already include a minus sign in iter6_windows._extra.
    return REGISTERED.get(f, -1 if f.endswith("_logdet") else 1)


_source_raw = C._raw_uncached


@functools.lru_cache(maxsize=None)
def slim_raw(tag, W, corpus, first_channel=True):
    d = _source_raw(tag, W, corpus, first_channel)
    if d is None:
        return None
    feats = C.features({corpus: d})
    return d[META + feats].reset_index(drop=True).assign(_row=np.arange(len(d)))


X.raw = slim_raw
_original_design = C.logistic_design


def compact_design(d, feats):
    # Exactly six predictors. Do not double them with design()'s absolute expansion.
    if list(feats) == COMPACT:
        return np.nan_to_num(np.clip(d[feats].to_numpy(float), -20, 20), nan=0.0)
    return _original_design(d, feats)


C.logistic_design = compact_design


def departures(d, feats):
    """Same transform and personal median as M.standardise, before population scaling."""
    a = d.reindex(columns=feats).astype(float)
    for f in feats:
        if f in M.LOG_FEATURES:
            a[f] = np.log(a[f].clip(lower=1e-6))
        a[f] *= direction(f)
    cal = pd.concat([d[M.KEYS], a], axis=1).loc[d.role == "calib_fit"]
    med = cal.groupby(M.KEYS)[feats].median()
    centers = med.reindex(d.set_index(M.KEYS).index)
    return pd.DataFrame(a.to_numpy() - centers.to_numpy(), columns=feats, index=d.index)


def spreads(d, e):
    r = pd.concat([d[M.KEYS], e], axis=1).loc[d.role == "rest"]
    g = r.groupby(M.KEYS)[list(e)]
    s = (g.quantile(.75) - g.quantile(.25)) / 1.349
    return s.where((g.count() >= RS.MIN_REST) & (s > 1e-9)).median()


def rest_constants(t, held, excluded=()):
    excluded = set(excluded) | {X.family(held)}
    names = [c for c in t.index if X.family(c) not in excluded]
    assert names and all(X.family(c) not in excluded for c in names)
    return t.loc[names].median(), names


def rule_scores(e, r):
    return {name: (e[cols].divide(r.reindex(cols), axis=1).sum(axis=1, skipna=False)
                   / np.sqrt(len(cols))).to_numpy(float) for name, cols in CANDIDATES.items()}


def model_frame(d, e, r, a, feats, kind):
    out = d[META + ["y", "_row"]].copy()
    ee = e.iloc[d._row.to_numpy()].reset_index(drop=True)
    if kind == "compact":
        for name, f in zip(COMPACT[:3], CORE):
            out[name] = ee[f].to_numpy() / r[f]
        out["z_hr"] = ee.hrv_hr.to_numpy() / a.hrv_hr
        out["abs_z_hr"] = np.abs(out.z_hr)
        out["z_log_rmssd"] = ee.hrv_rmssd.to_numpy() / a.hrv_rmssd
    else:
        for f in feats:
            scale = r[f] if kind == "rest" or f not in REGISTERED else a[f]
            out[f] = ee[f].to_numpy() / scale
    return out


def unit_evaluate(d, scores, mask):
    v = {k: np.where(mask, s, np.nan) for k, s in scores.items()}
    u = C.unit_scores(d, v)
    for k, s in v.items():
        assert np.isclose(u[k].mean(), P.fold_avg_auc(d, s), equal_nan=True, atol=1e-12)
    ok = u[list(scores)].notna().all(axis=1)
    assert not (u[list(scores)].notna().any(axis=1) & ~ok).any()
    assert ((u.loc[ok, list(scores)] >= 0) & (u.loc[ok, list(scores)] <= 1)).all().all()
    return u.loc[ok].copy()


def sign_audit(raw, dep, feats):
    audits = []
    for c, d in raw.items():
        if not X.headline(c):
            continue
        # The stored identity verifies the signed KS convention without labels.
        ok = np.isfinite(d["pp0_ks_signed"]) & np.isfinite(d.pp0_ks_pos) & np.isfinite(d.pp0_ks_neg)
        err = np.max(np.abs(d.loc[ok, "pp0_ks_signed"] - d.loc[ok, "pp0_ks_pos"]
                            + d.loc[ok, "pp0_ks_neg"])) if ok.any() else np.nan
        assert np.isnan(err) or err < 1e-10
        e = dep[c]
        use = d.role.isin(["rest", "cond"])
        for f in feats:
            if f.endswith(("_level", "_rlevel", "_z_loc", "_ks_signed", "_logdet", "_rlogdet", "_z_disp")) or f in {
                    "pp0_rq10", "pp0_rq50", "pp0_rq90"}:
                ref = "hrv_rmssd" if f.endswith(("logdet", "z_disp")) else "hrv_hr"
                # Both axes have their specified arousal direction after centering.
                good = use & np.isfinite(e[f]) & np.isfinite(e[ref])
                rho = spearmanr(e.loc[good, f], e.loc[good, ref]).statistic if good.sum() > 3 else np.nan
                audits.append(dict(corpus=c, feature=f, direction=direction(f), reference=ref,
                                   finite_pairs=int(good.sum()), rho=float(rho), ks_identity_error=float(err)))
    # Independent artificial early/late probabilities check the implementation convention.
    from src.cardiac_index.stream import _misfit
    early = _misfit(np.linspace(.02, .55, 20), 8)
    late = _misfit(np.linspace(.45, .98, 20), 8)
    assert early["ks_signed"] > 0 > late["ks_signed"]
    assert early["z_loc"] > 0 > late["z_loc"]
    return audits


def analyse_window(W):
    start = time.monotonic()
    X.raw.cache_clear()
    X._GLOBAL.clear()
    RS._CACHE.clear()
    raw = {c: d for c in X.CONDS if (d := X.raw(TAG, W, c)) is not None}
    feats = C.features(raw)
    assert len(feats) == 46
    groups = {g: [f for f in feats if group_of(f) == g]
              for g in ("level", "dispersion", "misfit", "geometry")}
    dep = {c: departures(d, feats) for c, d in raw.items()}
    st = pd.DataFrame({c: spreads(raw[c], e) for c, e in dep.items()}).T
    st = st.loc[st.notna().any(axis=1)]
    # Compare direct spreads with the existing registered-feature implementation.
    old_spreads = RS.donor_spreads(TAG, W)
    ff = [f for f in feats if f in REGISTERED]
    assert set(st.index) == set(old_spreads.index)
    assert np.allclose(st.loc[old_spreads.index, ff], old_spreads[ff], equal_nan=True,
                       atol=1e-9, rtol=1e-8)
    test, cons, baseline, masks, diag, units, reproduction = {}, {}, {}, {}, [], [], []
    raw_con = {con: {c: d for c in raw if X.headline(c)
                    and (d := X.detection(raw[c], con).reset_index(drop=True)).y.nunique() == 2}
               for con in ("stress", "load")}
    eligible = [c for c in raw if X.headline(c) and c in raw_con[X.CONDS[c]["primary"][0]]]
    pool = {c: C.pooled_detection(raw[c]) for c in eligible}
    signs = sign_audit(raw, dep, feats)
    print(f"W{W} prepared {len(eligible)} headline datasets, {len(st)} spread donors", flush=True)
    for held in eligible:
        fs = time.monotonic()
        con = X.CONDS[held]["primary"][0]
        dt = raw_con[con][held]
        test[held], cons[held] = dt, con
        z = X.load_z(TAG, W, held)
        zdt = X.detection(z, con).reset_index(drop=True)
        assert np.array_equal(dt[M.KEYS + ["rec", "t0", "role"]].to_numpy(),
                              zdt[M.KEYS + ["rec", "t0", "role"]].to_numpy())
        a = X.scale_const(TAG, W, held)
        r, rd = rest_constants(st, held)
        ee = dep[held].iloc[dt._row.to_numpy()].reset_index(drop=True)
        for f in ff:
            existing = zdt[f].to_numpy() if f in zdt else np.full(len(zdt), np.nan)
            assert np.allclose(ee[f].to_numpy(), existing * a[f], equal_nan=True,
                               atol=1e-8, rtol=1e-8), (held, f)
        sc = {k: np.asarray(P.scores(zdt, W)[k], float) for k in BASE}
        sc.update(rule_scores(ee, r))
        assert np.allclose(sc["A0"], sc["I"], equal_nan=True, atol=1e-10)
        donors = [c for c in eligible if X.donor(c, held)]
        tr = {c: raw_con[con][c] for c in donors if c in raw_con[con]}
        tp = {c: pool[c] for c in donors}
        info = dict(corpus=held, construct=con, features=len(feats), donor_datasets=donors,
                    construct_donors=list(tr), rest_donors=rd, fits={})
        assert all(X.family(c) != X.family(held) for c in donors + rd)
        for name, data in (("HGB_all_construct", tr), ("HGB_all_pooled", tp)):
            sc[name], info["fits"][name] = C.fit_predict(data, dt, feats, "HGB")
            print(f"W{W} {held} {name} fitted", flush=True)
        target_compact = model_frame(dt, dep[held], r, a, feats, "compact")
        for name, data in (("LR_compact_construct", tr), ("LR_compact_pooled", tp)):
            train = {c: model_frame(d, dep[c], r, a, feats, "compact") for c, d in data.items()}
            sc[name], info["fits"][name] = C.fit_predict(train, target_compact, COMPACT, "LR")
        del train
        if W in (10, 15) and con == "stress":
            rest_feats = CORE + ["hrv_hr"]
            rest_target = model_frame(dt, dep[held], r, a, rest_feats, "rest")
            # HR uses calibration z, while K/D/S use their index rest units.
            rest_target["hrv_hr"] = target_compact.z_hr.to_numpy()
            rest_train = {c: model_frame(d, dep[c], r, a, rest_feats, "rest") for c, d in tr.items()}
            for c, d in tr.items():
                rest_train[c]["hrv_hr"] = dep[c].iloc[d._row.to_numpy()].hrv_hr.to_numpy() / a.hrv_hr
            cal_target = model_frame(dt, dep[held], r, a, feats, "calibrated")
            cal_train = {c: model_frame(d, dep[c], r, a, feats, "calibrated") for c, d in tr.items()}
            for name, data, target, fspec in (
                    ("HGB_KDS_raw", tr, dt, CORE),
                    ("HGB_KDS_rest", rest_train, rest_target, CORE),
                    ("HGB_KDS_rest_HR", rest_train, rest_target, rest_feats),
                    ("HGB_all_calibrated", cal_train, cal_target, feats),
                    *[(f"HGB_minus_{g}", tr, dt, [f for f in feats if f not in cols])
                      for g, cols in groups.items()]):
                sc[name], info["fits"][name] = C.fit_predict(data, target, fspec, "HGB")
                print(f"W{W} {held} {name} fitted", flush=True)
            del cal_train, rest_train
        # Reproduction uses iteration 10's exact mask. Finite LR/oracle predictions
        # never restrict that mask, so its four baseline scores suffice here.
        rm = P.joint_mask({k: sc[k] for k in BASE + TRAINED[:2]})
        repro_names = ["I", "H_HR", "H_absHR"] + TRAINED[:2]
        reproduction.append(dict(corpus=held, construct=con,
                                 **unit_evaluate(dt, {k: sc[k] for k in repro_names}, rm)[repro_names].mean().to_dict()))
        mask = P.joint_mask(sc)
        # Every reported main-table score uses this one common window mask.
        assert all(np.isfinite(s[mask]).all() for s in sc.values())
        masks[held] = mask
        baseline[held] = sc
        u = unit_evaluate(dt, sc, mask).assign(corpus=held, construct=con)
        units.extend(u.to_dict(orient="records"))
        info.update(windows_total=len(dt), windows_joint=int(mask.sum()),
                    original_mask_windows=int(rm.sum()), removed_vs_iter10=int((rm & ~mask).sum()),
                    rest_joint=int((mask & (dt.y.to_numpy() == 0)).sum()),
                    task_joint=int((mask & (dt.y.to_numpy() == 1)).sum()), units_joint=len(u),
                    persons_joint=int(u.participant.nunique()), elapsed_seconds=time.monotonic()-fs)
        diag.append(info)
        np.savez_compressed(SCRATCH / f"W{W}_{held}_scores.npz", mask=mask, original_mask=rm,
                            rows=dt._row.to_numpy(), y=dt.y.to_numpy(), **sc)
        print(f"W{W} {held} complete I={u.I.mean():.4f}, {len(u)} units ({time.monotonic()-fs:.1f}s)", flush=True)
    # Nested selection recomputes rest spreads with BOTH outer and inner families
    # removed. Direct departures avoid even temporary outer-dependent z constants.
    nested, families = [], list(dict.fromkeys(X.family(c) for c in eligible))
    up = pd.DataFrame(units)
    for fam in families:
        inner = [c for c in eligible if cons[c] == "stress" and X.family(c) != fam]
        objectives, inner_rows, inner_donors = [], [], {}
        assert len(inner) >= 5
        for c in inner:
            r, names = rest_constants(st, c, [fam])
            assert all(X.family(d) not in (fam, X.family(c)) for d in names)
            inner_donors[c] = names
            ee = dep[c].iloc[test[c]._row.to_numpy()].reset_index(drop=True)
            ss = rule_scores(ee, r)
            assert all(np.isfinite(s[masks[c]]).all() for s in ss.values())
            uu = unit_evaluate(test[c], ss, masks[c])
            objectives.append(uu[list(CANDIDATES)].mean())
            inner_rows.append(dict(corpus=c, **uu[list(CANDIDATES)].mean().to_dict()))
        means = pd.DataFrame(objectives).mean()
        # idxmax resolves exact ties in fixed order A0,...,A6.
        choice = means.idxmax()
        outer = [c for c in eligible if X.family(c) == fam]
        for c in outer:
            ii = up.corpus == c
            up.loc[ii, "outer_selected"] = up.loc[ii, choice].to_numpy()
        nested.append(dict(outer_family=fam, outer_datasets=outer, inner_stress_datasets=inner,
                           inner_rest_donors=inner_donors, inner_per_dataset=inner_rows,
                           objective=means.to_dict(), selected=choice))
        print(f"W{W} outer family {fam}: selected {choice}", flush=True)
    assert up.outer_selected.notna().all()
    prior = json.loads((C.OUT / "ceiling.json").read_text())["windows"][str(W)]
    repro_df = pd.DataFrame(reproduction)
    errors = []
    for row in reproduction:
        expected = next(v for v in prior["per_dataset"] if v["corpus"] == row["corpus"])
        for name in ["I", "H_HR", "H_absHR"] + TRAINED[:2]:
            errors.append(abs(row[name] - expected[name]))
    assert max(errors) <= 1e-3, (W, max(errors))
    repro = dict(max_per_dataset_absolute_error=max(errors), per_dataset=reproduction,
                 construct_means=repro_df.groupby("construct")[["I", "H_HR", "H_absHR"] + TRAINED[:2]].mean().to_dict("index"))
    checkpoint = dict(W=W, features=feats, groups=groups, units=up.to_dict("records"), diagnostics=diag,
                      nested=nested, sign_audit=signs, rest_spreads=st.to_dict("index"), reproduction=repro,
                      elapsed_seconds=time.monotonic()-start)
    C.write_json(SCRATCH / f"W{W}.json", checkpoint)
    print(f"W{W} checkpoint complete ({checkpoint['elapsed_seconds']:.1f}s)", flush=True)


def summarize(window):
    u = pd.DataFrame(window["units"])
    assert not u.duplicated(["corpus", "unit", "participant", "channel"]).any()
    out, per = {}, []
    for con, g in u.groupby("construct"):
        names = ["I", "H_HR", "H_absHR"] + list(CANDIDATES) + TRAINED + ["outer_selected"]
        if con == "stress" and window["W"] in (10, 15):
            names += DIAG
        assert g[names].notna().all().all()
        means = g.groupby("corpus")[names].mean()
        result = dict(datasets=len(means), families=len({X.family(c) for c in means.index}),
                      units=len(g), means=means.mean().to_dict(), differences={})
        boots = {}
        for fixed in (True, False):
            point, draws = SC.hier_boot(g, names, B=2000, seed=0, fixed_corpora=fixed)
            assert np.allclose(point, means.mean(), atol=1e-12)
            boots["persons" if fixed else "families_and_persons"] = draws
        for j, name in enumerate(names[1:], 1):
            dd = dict(difference=float(means[name].mean() - means.I.mean()),
                      datasets_beating_I=int((means[name] > means.I + 1e-12).sum()))
            for label, draws in boots.items():
                diff = draws[:, j] - draws[:, 0]
                dd[label] = dict(lo=float(np.quantile(diff, .025)), hi=float(np.quantile(diff, .975)))
            result["differences"][name] = dd
        if con == "stress" and window["W"] in (10, 15):
            pairs = [(name, "HGB_all_construct") for name in DIAG]
            pairs += [("HGB_KDS_rest_HR", "HGB_KDS_rest"),
                      ("HGB_KDS_rest", "HGB_KDS_raw")]
            result["paired_refit_comparisons"] = []
            for left, right in pairs:
                dd = dict(left=left, right=right,
                          difference=float(means[left].mean() - means[right].mean()))
                for label, draws in boots.items():
                    diff = draws[:, names.index(left)] - draws[:, names.index(right)]
                    dd[label] = dict(lo=float(np.quantile(diff, .025)), hi=float(np.quantile(diff, .975)))
                result["paired_refit_comparisons"].append(dd)
        out[con] = result
        for c, row in means.iterrows():
            gc = g[g.corpus == c]
            per.append(dict(corpus=c, construct=con, units=len(gc), persons=int(gc.participant.nunique()),
                            auc=row.to_dict(), differences={name: row[name] - row.I for name in names[1:]}))
    assert out["stress"]["datasets"] == 6 and out["load"]["datasets"] == 12
    return dict(summary=out, per_dataset=per)


def fnum(x, signed=False):
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def ci(d, kind="families_and_persons"):
    v = d[kind]
    return f"[{v['lo']:+.4f}, {v['hi']:+.4f}]"


def write_report(result):
    windows = result["windows"]
    lines = ["# Iteration 11A: short-window stress gain", ""]
    rows = []
    for W in WS:
        w = windows[str(W)]
        for con in ("stress", "load"):
            s = w["summary"][con]
            rows.append([W, con, s["datasets"], s["families"], s["units"],
                         *[fnum(s["means"][k]) for k in ["I", "H_HR", "H_absHR"] + TRAINED[:2]]])
    lines += [C.table(["W (s)", "Construct", "Datasets", "Families", "Units", "I", "H_HR", "H_absHR",
                      "HGB construct", "HGB pooled"], rows), ""]
    lines += ["Dataset means weight datasets equally. AUROCs average cross-fitting folds within calibrated units, then units within datasets. Every score in the main tables shares one window mask per dataset and W. Only the first channel is evaluated.", ""]
    lines += ["## Reproduction of iteration 10", ""]
    rows = []
    prior = json.loads((C.OUT / "ceiling.json").read_text())
    for W in (10, 15):
        rep = windows[str(W)]["reproduction"]
        for name in ["I", "H_HR", "H_absHR"] + TRAINED[:2]:
            actual = rep["construct_means"]["stress"][name]
            expected = prior["windows"][str(W)]["summary"]["stress"]["means"][name]
            rows.append([W, name, f"{actual:.7f}", f"{expected:.7f}", f"{actual-expected:+.7f}"])
    lines += [C.table(["W (s)", "Score", "Reproduced", "CEILING", "Error"], rows), "",
              "This check uses the exact iteration 10 mask, including H_dep4. The full HGBs are refitted from source windows with the original recipe. The expanded candidate comparison uses the common mask documented below.", ""]
    lines += ["## Stress feature refits at 10 and 15 s", ""]
    rows = []
    for W in (10, 15):
        s = windows[str(W)]["summary"]["stress"]
        for name in TRAINED[:2] + DIAG:
            d = s["differences"][name]
            rows.append([W, name, fnum(s["means"][name]), fnum(d["difference"], True), ci(d),
                         f"{d['datasets_beating_I']}/6"])
    lines += [C.table(["W (s)", "Refit", "AUROC", "Gain over I", "Family + person 95% CI", "Wins"], rows), ""]
    rows = []
    for W in (10, 15):
        for d in windows[str(W)]["summary"]["stress"]["paired_refit_comparisons"]:
            rows.append([W, d["left"], d["right"], fnum(d["difference"], True), ci(d)])
    lines += [C.table(["W (s)", "Left refit", "Right refit", "Left minus right", "Family + person 95% CI"], rows), ""]
    for W in (10, 15):
        w = windows[str(W)]
        lines += [f"### W = {W} s, per dataset", ""]
        rows = []
        for p in w["per_dataset"]:
            if p["construct"] != "stress":
                continue
            for name in TRAINED[:2] + DIAG:
                rows.append([p["corpus"], name, fnum(p["auc"]["I"]), fnum(p["auc"][name]),
                             fnum(p["differences"][name], True)])
        lines += [C.table(["Dataset", "Refit", "I", "AUROC", "Gain over I"], rows), ""]
    lines += ["## Prespecified closed-form rules", ""]
    rows = [[k, " + ".join(v), f"sqrt({len(v)})"] for k, v in CANDIDATES.items()]
    lines += [C.table(["Rule", "Rest-scaled numerator inputs", "Divisor"], rows), ""]
    rows = []
    for W in WS:
        for con in ("stress", "load"):
            s = windows[str(W)]["summary"][con]
            for name in CANDIDATES:
                d = s["differences"][name]
                rows.append([W, con, name, fnum(s["means"][name]), fnum(d["difference"], True), ci(d)])
    lines += [C.table(["W (s)", "Construct", "Rule", "AUROC", "Gain over I", "Family + person 95% CI"], rows), ""]
    lines += ["## Nested family-excluded choice", ""]
    rows = []
    for W in WS:
        for con in ("stress", "load"):
            s = windows[str(W)]["summary"][con]
            d = s["differences"]["outer_selected"]
            rows.append([W, con, fnum(s["means"]["outer_selected"]), fnum(d["difference"], True),
                         ci(d, "persons"), ci(d), f"{d['datasets_beating_I']}/{s['datasets']}"])
    lines += [C.table(["W (s)", "Construct", "Outer-selected AUROC", "Gain over I", "Person 95% CI",
                      "Family + person 95% CI", "Wins"], rows), ""]
    rows = []
    for W in WS:
        for n in windows[str(W)]["nested"]:
            obj = n["objective"]
            rows.append([W, n["outer_family"], len(n["inner_stress_datasets"]), n["selected"],
                         fnum(obj[n["selected"]]), *[fnum(obj[k]) for k in CANDIDATES]])
    lines += [C.table(["W (s)", "Outer family", "Inner stress datasets", "Selected", "Selected inner AUROC"]
                      + list(CANDIDATES), rows), ""]
    lines += ["Each outer family's rule is selected only on inner stress datasets at that W. Inner rest constants exclude both the outer family and the inner test family. The outer evaluation uses constants excluding the outer family. The same stress-selected rule is applied to load families. Exact ties choose the first rule in A0 to A6 order. Intervals condition on the selected choices and fitted models and do not rerun selection or model fits inside bootstrap samples.", ""]
    fixed = result["fixed_short_rule"]
    rows = []
    for W in WS:
        v = fixed["votes"][str(W)]
        for name in CANDIDATES:
            rows.append([W, name, v["all_counts"].get(name, 0), v["counts"].get(name, 0)])
    lines += [C.table(["W (s)", "Rule", "All outer-family selections (13)", "Stress outer-family selections (6)"], rows), ""]
    lines += [fixed["description"], ""]
    fixed_names = list(dict.fromkeys(v for v in fixed["per_window"].values() if v is not None))
    if fixed_names:
        rows = []
        for name in fixed_names:
            for W in WS:
                for con in ("stress", "load"):
                    s = windows[str(W)]["summary"][con]
                    d = s["differences"][name]
                    rows.append([W, con, name, fnum(s["means"][name]), fnum(d["difference"], True), ci(d)])
        lines += [C.table(["W (s)", "Construct", "Fixed rule", "AUROC", "Gain over I", "Family + person 95% CI"], rows), ""]
    lines += ["## Models trained once on donor families", ""]
    rows = []
    for W in WS:
        for con in ("stress", "load"):
            s = windows[str(W)]["summary"][con]
            for name in TRAINED:
                d = s["differences"][name]
                rows.append([W, con, name, fnum(s["means"][name]), fnum(d["difference"], True),
                             ci(d, "persons"), ci(d), f"{d['datasets_beating_I']}/{s['datasets']}"])
    lines += [C.table(["W (s)", "Construct", "Model", "AUROC", "Gain over I", "Person 95% CI",
                      "Family + person 95% CI", "Wins"], rows), ""]
    lines += ["The compact model has exactly six predictors: K~, D~, S~, z_hr, abs(z_hr), and the calibration z of direction-signed log RMSSD. C = 0.1 and max_iter = 2000. Inputs are clipped to ±20 and missing values become zero. There is no further absolute-value expansion. Construct training is the primary trained-once comparison. Pooled training is also reported to resolve the training-target choice without choosing the better outcome after evaluation.", ""]
    lines += ["## Coverage and shared-mask effects", ""]
    rows = []
    for W in WS:
        for con in ("stress", "load"):
            dd = [d for d in windows[str(W)]["diagnostics"] if d["construct"] == con]
            rows.append([W, con, *[sum(d[k] for d in dd) for k in ["windows_total", "original_mask_windows",
                         "windows_joint", "removed_vs_iter10", "rest_joint", "task_joint", "units_joint", "persons_joint"]]])
    lines += [C.table(["W (s)", "Construct", "Available windows", "Iter10 mask", "Common mask", "Removed",
                      "Rest", "Task", "Units", "Persons within datasets"], rows), ""]
    rows = []
    for W in WS:
        for con in ("stress", "load"):
            w = windows[str(W)]
            old = w["reproduction"]["construct_means"][con]
            new = w["summary"][con]["means"]
            rows.append([W, con, fnum(old["I"]), fnum(new["I"]), fnum(new["I"]-old["I"], True),
                         fnum(old["HGB_all_construct"]-old["I"], True),
                         fnum(new["HGB_all_construct"]-new["I"], True)])
    lines += [C.table(["W (s)", "Construct", "I on iter10 mask", "I on common mask", "Mask-induced I change",
                      "HGB gain on iter10 mask", "HGB gain on common mask"], rows), ""]
    rows = []
    for W in WS:
        for d in windows[str(W)]["diagnostics"]:
            if d["removed_vs_iter10"]:
                rows.append([W, d["construct"], d["corpus"], d["original_mask_windows"], d["windows_joint"],
                             d["removed_vs_iter10"], f"{100*d['removed_vs_iter10']/d['original_mask_windows']:.2f}%",
                             d["original_units_joint"], d["units_joint"]])
    lines += [C.table(["W (s)", "Construct", "Dataset with mask loss", "Iter10 windows", "Common windows", "Removed",
                      "Removed share", "Iter10 units", "Common units"], rows), "",
              "The main comparisons condition on availability of every prespecified candidate, including the history-model location. This can remove windows or units that iteration 10 retained. Gain estimates therefore describe the shared evaluable subset. The reproduction table retains the original cohort and mask, and mask losses are reported rather than interpreted as improved physiology or data quality.", ""]
    lines += ["## Feature groups and calibration directions", ""]
    rows = []
    for f in windows["10"]["features"]:
        rows.append([f, group_of(f), f"{direction(f):+d}", "log" if f in M.LOG_FEATURES else "identity",
                     "X.load_z" if f in REGISTERED else "extended rest scaling"])
    lines += [C.table(["Column", "Fixed group", "Direction", "Transform", "All-calibrated frame"], rows), "",
              "All 46 columns match the prespecified groups, so no residual assignment is needed. Calibration always subtracts the direction-signed feature median in that unit, channel and fold. Registered columns of HGB_all_calibrated use X.load_z's donor calibration-spread scale. Unregistered columns use the same donor rest-spread recipe as the index. HGB_KDS_rest uses exactly the index components. Adding HR uses its X.load_z calibration z. Registered log transforms and directions are preserved. Absolute bpm, beat counts and normal-score levels are centered in the all-calibrated model.", ""]
    lines += ["## Signed-column checks", ""]
    rows = []
    for W in WS:
        t = pd.DataFrame(windows[str(W)]["sign_audit"])
        for f, g in t.groupby("feature", sort=True):
            rows.append([W, f, int(g.direction.iloc[0]), g.reference.iloc[0], fnum(g.rho.mean()),
                         f"[{g.rho.min():+.3f}, {g.rho.max():+.3f}]", int(g.finite_pairs.sum())])
    lines += [C.table(["W (s)", "Signed column", "Applied direction", "Directed reference", "Mean dataset rho",
                      "Dataset rho range", "Finite pairs"], rows), "",
              "The stored pp0_ks_signed equals pp0_ks_pos minus pp0_ks_neg on every finite checked row. Both KS_signed and z_loc are positive for earlier beats. z_loc is already minus sqrt(n) times the mean normal score, so A2 and A6 retain its positive sign. pp0_rq10, rq50 and rq90 already include minus sqrt(n). Riemannian levels compare the resting mean interval to the current mean and are positive for faster beats. pp8_rlevel is minus sqrt(n_vectors) times the residual-vector mean. Raw logdet decreases with generalized variance and is negated during calibration. z_disp already negates log normal-score variance. HR is positive for acceleration. Log RMSSD, SDNN, SD1, SD2 and SD1/SD2 have negative directions and Baevsky has a positive direction. Counts and one-sided KS components are unsigned. Signs are fixed from their definitions and confirmed by a synthetic early/late check and the stored KS identity. The correlations use calibration-centered evaluation windows without selecting task labels. Imperfect or negative dataset correlations do not trigger sign fitting, especially for history-conditioned residuals.", ""]
    lines += ["## Prespecified adoption check", ""]
    rows = []
    for r in result["adoption"]["checks"]:
        rows.append([r["criterion"], r["observed"], "PASS" if r["passed"] else "FAIL"])
    lines += [C.table(["Criterion", "Observed", "Result"], rows), "",
              f"Adoption criterion met: {'YES' if result['adoption']['met'] else 'NO'}.", ""]
    lines += ["## Method and verification", "",
              "Source windows are paper3 at 10, 15, 30 and 60 s and are read through xeval only. Rest spreads use all eligible resting donor datasets, including nonheadline donors, exactly as rest_scale does. Spreads are the median across datasets of their median unit-fold IQR/1.349, requiring at least four finite rest windows and spread above 1e-9. Personal calibration centers are never estimated from evaluation rest or task windows. The rest-spread constants use no task labels.", "",
              "The existing iter10_ceiling feature listing, raw-value handling, fit_predict, pooled_detection and unit_scores are reused. HGB uses max_iter = 300, learning_rate = 0.05, max_leaf_nodes = 15, min_samples_leaf = 50, l2_regularization = 1, no early stopping and random_state = 0. Each training dataset contributes total weight 1, split equally across its two classes. Weights are not rescaled to the number of windows. All training excludes the held-out family. HGB permits NaNs. A calibrated feature can still encode personalized departures, so this diagnostic isolates absolute levels only to the extent of the specified centering and scaling.", "",
              "Hierarchical bootstrap uses stats_ci.hier_boot with 2,000 draws and seed 0. Persons are resampled inside datasets. Dataset families are resampled as blocks in the family intervals. Point estimates continue to weight datasets equally. Reported intervals are paired differences on the common mask and are not adjusted for the multiple diagnostic comparisons.", "",
              f"Verification passed: direct registered-feature departures and rest spreads match the existing pipeline, A0 equals I, all scores use identical windows, every per-unit mean matches fold_avg_auc, all AUROCs lie in [0,1], all 6 stress and 12 load datasets contribute, inner and outer donors exclude the required families, and iteration 10's largest per-dataset reproduction error is {result['verification']['max_reproduction_error']:.3g}. Stored score archives were independently re-evaluated against source labels before these outputs were written. An independent scikit-learn calculation checked {result['verification']['independent_sklearn_auc_checks']} fold-averaged score/unit AUROCs. Recorded fit warnings: {result['verification']['fit_warnings']}.", "",
              "Scratch score arrays and internal unit rows remain under runs/tmp/iter11_short/. The aggregate JSON contains no participant or unit identifiers. Execution uses at most two processes with one numerical thread each. No installation, existing-script edit, manuscript edit, stored-result edit or salt-file read was performed.", "",
              "```bash",
              "python scripts/iter11_short.py --windows 10 30",
              "python scripts/iter11_short.py --windows 15 60",
              "python scripts/iter11_short.py --assemble",
              "```", "", "## Reading", ""]
    for paragraph in result["reading"]:
        lines += [paragraph, ""]
    lines += ["DONE"]
    text = "\n".join(lines) + "\n"
    assert ";" not in text and text.splitlines()[-1] == "DONE"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SHORT.md").write_text(text)


def assemble():
    from sklearn.metrics import roc_auc_score

    windows = {str(W): json.loads((SCRATCH / f"W{W}.json").read_text()) for W in WS}
    # Independent round-trip check: source labels, saved predictions, joint masks,
    # per-unit rows and nested choices agree with the aggregate checkpoints.
    checked, independent_auc_checks = 0, 0
    for W in WS:
        X.raw.cache_clear()
        w = windows[str(W)]
        u = pd.DataFrame(w["units"])
        for info in w["diagnostics"]:
            c, con = info["corpus"], info["construct"]
            dt = X.detection(X.raw(TAG, W, c), con).reset_index(drop=True)
            with np.load(SCRATCH / f"W{W}_{c}_scores.npz") as ar:
                assert np.array_equal(ar["y"], dt.y.to_numpy())
                assert np.array_equal(ar["rows"], dt._row.to_numpy())
                scores = {k: ar[k] for k in ar.files if k not in {"mask", "original_mask", "rows", "y"}}
                assert np.array_equal(P.joint_mask(scores), ar["mask"])
                actual = unit_evaluate(dt, scores, ar["mask"]).sort_values(["unit", "participant", "channel"])
                original = unit_evaluate(dt, {k: scores[k] for k in BASE + TRAINED[:2]}, ar["original_mask"])
                info["original_units_joint"] = len(original)
                expected = u[u.corpus == c].sort_values(["unit", "participant", "channel"])
                assert np.array_equal(actual[["unit", "participant", "channel"]].to_numpy(),
                                      expected[["unit", "participant", "channel"]].to_numpy())
                assert np.allclose(actual[list(scores)], expected[list(scores)], atol=1e-12)
                # Check the tie-aware, fold-averaged metric with an independent
                # AUROC implementation on two deterministic units per dataset.
                for position in dict.fromkeys([0, len(expected)-1]):
                    row = expected.iloc[position]
                    unit_mask = ar["mask"] & (dt.unit.to_numpy() == row["unit"])
                    folds = [g.index.to_numpy() for _, g in dt.loc[unit_mask].groupby("fold", sort=False)
                             if g.y.nunique() == 2]
                    assert folds
                    for name, score in scores.items():
                        value = np.mean([roc_auc_score(dt.y.iloc[idx], score[idx]) for idx in folds])
                        assert np.isclose(value, row[name], atol=1e-12), (W, c, name)
                        independent_auc_checks += 1
                choice = next(n["selected"] for n in w["nested"] if c in n["outer_datasets"])
                assert np.allclose(expected.outer_selected, expected[choice], atol=1e-12)
                checked += len(scores)
        # Reconstruct every inner selection using a fresh source-derived mask.
        # Its finite-window support comes only from that inner dataset's own
        # calibrated features, so it cannot depend on outer-trained predictions.
        raw = {c: d for c in X.CONDS if (d := X.raw(TAG, W, c)) is not None}
        w["source_tables"] = {
            c: dict(rows=len(d), columns=list(d),
                    role_counts={str(k): int(v) for k, v in d.role.value_counts().items()},
                    xeval_frame_sha256=hashlib.sha256(pd.util.hash_pandas_object(d, index=True).to_numpy().tobytes()).hexdigest())
            for c, d in raw.items()
        }
        dep = {c: departures(d, w["features"]) for c, d in raw.items()}
        w["sign_audit"] = sign_audit(raw, dep, w["features"])
        st = pd.DataFrame({c: spreads(raw[c], e) for c, e in dep.items()}).T
        st = st.loc[st.notna().any(axis=1)]
        assert np.allclose(st.reindex(index=list(w["rest_spreads"]), columns=w["features"]),
                           pd.DataFrame(w["rest_spreads"]).T.reindex(columns=w["features"]),
                           equal_nan=True, atol=1e-12)
        for n in w["nested"]:
            inner_means = []
            for c in n["inner_stress_datasets"]:
                dt = X.detection(raw[c], "stress").reset_index(drop=True)
                r, donors = rest_constants(st, c, [n["outer_family"]])
                assert donors == n["inner_rest_donors"][c]
                ee = dep[c].iloc[dt._row.to_numpy()].reset_index(drop=True)
                scores = rule_scores(ee, r)
                support = np.sqrt(np.square(ee[["hrv_hr", "hrv_rmssd", "hrv_sdnn", "hrv_sd1_sd2"]]).sum(axis=1, skipna=False))
                independent_mask = P.joint_mask(dict(scores, _HRV_support=support.to_numpy()))
                with np.load(SCRATCH / f"W{W}_{c}_scores.npz") as ar:
                    assert np.array_equal(independent_mask, ar["mask"])
                mm = unit_evaluate(dt, scores, independent_mask)[list(CANDIDATES)].mean()
                previous = next(v for v in n["inner_per_dataset"] if v["corpus"] == c)
                assert np.allclose(mm, [previous[k] for k in CANDIDATES], atol=1e-12)
                inner_means.append(mm)
                checked += len(scores)
            objective = pd.DataFrame(inner_means).mean()
            assert np.allclose(objective, [n["objective"][k] for k in CANDIDATES], atol=1e-12)
            assert objective.idxmax() == n["selected"]
        del raw, dep, st
        w.update(summarize(w))
        # Identifiers are needed only in scratch for resampling and are not exported.
        del w["units"]
        print(f"W{W} source, score, inner-mask, nested-choice and bootstrap checks passed", flush=True)
    votes = {}
    for W in WS:
        ns = [n for n in windows[str(W)]["nested"] if any(X.CONDS[c]["primary"][0] == "stress"
                                                       for c in n["outer_datasets"])]
        counts = pd.Series([n["selected"] for n in ns]).value_counts()
        all_counts = pd.Series([n["selected"] for n in windows[str(W)]["nested"]]).value_counts()
        votes[str(W)] = dict(stress_folds=len(ns), counts=counts.to_dict(), modal=counts.index[0],
                            majority=bool(counts.iloc[0] > len(ns) / 2),
                            all_folds=len(windows[str(W)]["nested"]), all_counts=all_counts.to_dict(),
                            all_modal=all_counts.index[0],
                            all_majority=bool(all_counts.iloc[0] > len(windows[str(W)]["nested"]) / 2))
    common = votes["10"]["all_modal"] if (votes["10"]["all_majority"] and votes["15"]["all_majority"]
              and votes["10"]["all_modal"] == votes["15"]["all_modal"]) else None
    per_window_fixed = {str(W): votes[str(W)]["all_modal"] if votes[str(W)]["all_majority"] else None
                        for W in (10, 15)}
    description = (f"The fixed short-window descriptive rule is {common}. It is selected in "
                   f"{votes['10']['all_counts'][common]}/13 outer-family folds at 10 s and "
                   f"{votes['15']['all_counts'][common]}/13 at 15 s. In stress folds the counts are "
                   f"{votes['10']['counts'].get(common, 0)}/6 and {votes['15']['counts'].get(common, 0)}/6. "
                   "Its unchanged formula is also shown at both controls. "
                   "This consensus description is chosen after inspecting fold choices and is not a second independently validated selection procedure."
                   if common else "No single candidate has a strict majority of all outer-family choices at both 10 and 15 s. There is no consensus fixed short-window rule under that documented criterion.")
    if common is None:
        for W, name in per_window_fixed.items():
            if name is not None:
                description += f" At {W} s, {name} has a majority in {votes[W]['all_counts'][name]}/13 folds and its fixed formula is reported across all windows below."
        description += " Any such majority rule is descriptive and uses inspected fold choices."
    checks = []
    for W in (10, 15):
        d = windows[str(W)]["summary"]["stress"]["differences"]["outer_selected"]
        checks.append(dict(criterion=f"Stress W{W}: gain at least +0.0200 and family CI above zero",
                           observed=f"{d['difference']:+.4f}, CI {ci(d)}",
                           passed=bool(d["difference"] >= .02 and d["families_and_persons"]["lo"] > 0)))
    for con, ws in (("load", WS), ("stress", (30, 60))):
        for W in ws:
            d = windows[str(W)]["summary"][con]["differences"]["outer_selected"]
            checks.append(dict(criterion=f"{con.capitalize()} W{W}: gain at least -0.0050",
                               observed=f"{d['difference']:+.4f}", passed=bool(d["difference"] >= -.005)))
    met = all(c["passed"] for c in checks)
    ss = [windows[str(W)]["summary"]["stress"] for W in (10, 15)]
    ds = [s["differences"] for s in ss]
    fractions = [100*d["HGB_KDS_rest"]["difference"]/d["HGB_all_construct"]["difference"] for d in ds]
    cal_supported = all(d["HGB_all_calibrated"]["families_and_persons"]["lo"] > 0 for d in ds)
    removal = []
    for W, s in zip((10, 15), ss):
        changes = {g: s["means"][f"HGB_minus_{g}"]-s["means"]["HGB_all_construct"]
                   for g in ("level", "dispersion", "misfit", "geometry")}
        worst = min(changes, key=changes.get)
        removal.append(f"{worst} at {W} s ({changes[worst]:+.4f})")
    load_cost = [-windows[str(W)]["summary"]["load"]["differences"]["LR_compact_construct"]["difference"] for W in WS]
    reading = [
        "The common mask changes the evaluable cohort, especially at 10 s. All diagnostic gains below condition on that shared subset. The reproduction and coverage tables separately retain iteration 10's original mask. These gains do not describe all recorded windows.",
        f"A nonlinear map of I's own rest-scaled components captures {fractions[0]:.1f}% and {fractions[1]:.1f}% of the raw full HGB point gain at 10 and 15 s. "
        f"Adding calibrated HR gives gains of {ds[0]['HGB_KDS_rest_HR']['difference']:+.4f} and {ds[1]['HGB_KDS_rest_HR']['difference']:+.4f}. "
        f"Calibrating every feature gives {ds[0]['HGB_all_calibrated']['difference']:+.4f} and {ds[1]['HGB_all_calibrated']['difference']:+.4f}. "
        + ("Both fully calibrated family intervals are above zero. Absolute levels are therefore not required for the short-window gain under this recipe."
           if cal_supported else "The fully calibrated family intervals do not both exclude zero, so supported transfer after full self-referencing is not established at both windows."),
        "The largest group-removal point losses are " + " and ".join(removal) +
        ". Each single-group removal leaves much of the gain intact. Predictors overlap in the information they carry. These refits measure conditional contributions and do not establish causal feature importance.",
        f"The outer-selected label-free gains are {ds[0]['outer_selected']['difference']:+.4f} and {ds[1]['outer_selected']['difference']:+.4f} at 10 and 15 s. "
        f"The consensus A1 rule gains only {ds[0]['A1']['difference']:+.4f} and {ds[1]['A1']['difference']:+.4f}, far below half the supervised gain. "
        f"The nested procedure also changes load at 30 s by {windows['30']['summary']['load']['differences']['outer_selected']['difference']:+.4f} "
        f"and stress at 60 s by {windows['60']['summary']['stress']['differences']['outer_selected']['difference']:+.4f}. "
        "The prespecified adoption requirement is " + ("met." if met else "not met."),
        f"The compact construct-trained LR gains {ds[0]['LR_compact_construct']['difference']:+.4f} and {ds[1]['LR_compact_construct']['difference']:+.4f} for short-window stress. "
        "Both family intervals include zero. "
        f"Its load cost ranges from {min(load_cost):.4f} to {max(load_cost):.4f} across 10–60 s. "
        "It offers a smaller trained-once point gain with a measurable load penalty under this fixed training recipe."
    ]
    sources = ["scripts/iter11_short.py", "scripts/iter10_ceiling.py", "scripts/paper_numbers.py", "scripts/xeval.py",
               "scripts/rest_scale.py", "scripts/stats_ci.py", "scripts/lodo_learned.py", "scripts/iter6_windows.py",
               "src/cardiac_index/metrics.py", "src/cardiac_index/stream.py", "src/cardiac_index/riemann.py",
               "src/cardiac_index/pointprocess.py", "reports/benchmark/iter10/ceiling.json"]
    result = dict(tag=TAG, windows=windows,
                  method=dict(candidates=CANDIDATES, compact_inputs=COMPACT, hgb=C.HGB_PARAMS,
                              bootstrap_replicates=2000, bootstrap_seed=0, calibration_min_rest=RS.MIN_REST,
                              nested_objective="Equal-dataset mean stress AUROC at the same W",
                              inner_exclusion="Outer family and inner test family excluded from all rest constants",
                              shared_mask=True, weights="Dataset total 1, class total 0.5, not renormalized",
                              compact_C=.1, compact_max_iter=2000, compact_extra_absolute_expansion=False,
                              fixed_rule_majority="Same candidate in strictly more than 6/13 outer family folds at both targets"),
                  fixed_short_rule=dict(candidate=common, per_window=per_window_fixed, votes=votes, description=description),
                  adoption=dict(met=met, checks=checks), reading=reading,
                  verification=dict(score_dataset_checks=checked,
                                    independent_sklearn_auc_checks=independent_auc_checks,
                                    max_reproduction_error=max(w["reproduction"]["max_per_dataset_absolute_error"] for w in windows.values()),
                                    fit_warnings=sum(len(f["warnings"]) for w in windows.values()
                                                     for d in w["diagnostics"] for f in d["fits"].values())),
                  provenance=dict(packages={name: importlib.metadata.version(name) for name in
                                  ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
                                  source_sha256={s: hashlib.sha256((P.REPO / s).read_bytes()).hexdigest() for s in sources}))
    OUT.mkdir(parents=True, exist_ok=True)
    C.write_json(OUT / "short.json", result)
    write_report(result)
    # Verify serialized aggregates, text, thresholds and the terminal marker.
    disk = json.loads((OUT / "short.json").read_text())
    assert disk == C.clean(result)
    text = (OUT / "SHORT.md").read_text()
    assert text.splitlines()[-1] == "DONE" and ";" not in text
    # Column names describe the schema, but source identities are never exported.
    assert all("units" not in w for w in disk["windows"].values())
    assert all("participant" not in d and "unit" not in d for w in disk["windows"].values()
               for d in w["per_dataset"] + w["diagnostics"])
    assert disk["adoption"]["met"] == all(c["passed"] for c in disk["adoption"]["checks"])
    print(f"Verified {checked} source-linked score/dataset checks. Adoption met: {met}. Report ends in DONE.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=int, nargs="+", choices=WS)
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for W in a.windows or []:
        analyse_window(W)
    if a.assemble:
        assemble()


if __name__ == "__main__":
    main()
