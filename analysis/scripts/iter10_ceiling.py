"""Iteration 10A: fixed, family-held-out learned ceilings from stored beat statistics.

Run two independent workers at most, then assemble their scratch checkpoints:
  python scripts/iter10_ceiling.py --windows 10 30 90
  python scripts/iter10_ceiling.py --windows 15 60 120
  python scripts/iter10_ceiling.py --assemble
All source window access is through xeval. Existing results are never written.
"""
from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["TMPDIR"] = "runs/tmp"

import argparse
import functools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

import paper_numbers as P
import stats_ci as SC
import xeval as X
from lodo_learned import FAMILIES, design

TAG = P.TAG
X.SCALE_TAG = None
M = X.M
M.SCALE_MODE = "global"
M.CENTER_C0 = 0.0
WS = (10, 15, 30, 60, 90, 120)
SCRATCH = Path(os.environ["TMPDIR"]) / "iter10_ceiling"
OUT = P.REPO / "reports/benchmark/iter10"
BASE = ["I", "H_HR", "H_absHR", "H_dep4"]
LEARNERS = ["LR_all_construct", "HGB_all_construct", "LR_all_pooled", "HGB_all_pooled"]
ORACLES = ["oracle_dataset", "oracle_unit"]
HGB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                  min_samples_leaf=50, l2_regularization=1.0,
                  early_stopping=False, random_state=0)
_raw_uncached = X.raw
# Only one W is resident in a worker. Cached source frames are never mutated.
X.raw = functools.lru_cache(maxsize=None)(_raw_uncached)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")


def features(data):
    columns = set().union(*(d.columns for d in data.values()))
    return sorted(c for c in columns if c.startswith(("pp0_", "pp8_", "rg2_", "rg3_", "rg4_",
                  "rg8_", "rg4h_", "rg4s_", "rgp4_", "hrv_")) or c in ("op3_g", "n_beats"))


def values(d, feats):
    # Preserve NaNs for HGB and permit features absent in an individual dataset.
    a = d.reindex(columns=feats).to_numpy(float)
    a[~np.isfinite(a)] = np.nan
    return a


def logistic_design(d, feats):
    return design(d.reindex(columns=list(d.columns) + [f for f in feats if f not in d]), feats)


def pooled_detection(z):
    # Rest occurs once. Every stress/load task is positive, including nonprimary tasks.
    d = pd.concat([X.detection(z, con) for con in ("stress", "load")])
    return d.loc[~d.index.duplicated()].reset_index(drop=True)


def unit_scores(d, sc):
    meta = d.groupby(M.KEYS, sort=False).agg(unit=("unit", "first"),
              participant=("participant", "first"), channel=("channel", "first"))
    rows = meta.reset_index(drop=True)
    for key, score in sc.items():
        rows[key] = M.unit_aucs(d, score).reindex(range(len(rows))).to_numpy()
    return rows.groupby(["unit", "participant", "channel"], sort=False, as_index=False)[list(sc)].mean()


def fit_predict(train, dt, feats, kind):
    xs, ys, weights = [], [], []
    for d in train.values():
        y = d.y.to_numpy()
        assert len(np.unique(y)) == 2
        xs.append(logistic_design(d, feats) if kind == "LR" else values(d, feats))
        ys.append(y)
        weights.append(np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1-y).sum(), 1)))
    assert xs
    model = LogisticRegression(C=0.1, max_iter=2000) if kind == "LR" else HistGradientBoostingClassifier(**HGB_PARAMS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(weights))
    diag = {"datasets": len(train), "windows": int(sum(map(len, ys))),
            "weight_sum": float(sum(w.sum() for w in weights)),
            "warnings": [str(w.message) for w in caught]}
    xx = logistic_design(dt, feats) if kind == "LR" else values(dt, feats)
    score = model.decision_function(xx) if kind == "LR" else model.predict_proba(xx)[:, 1]
    return np.asarray(score, float), diag


def oracle_scores(d, feats, base_mask):
    """Test-label selection with a single common window mask and fold-averaged objective.

    A candidate must be finite on all common windows of the selected dataset/unit.
    Thus selection cannot improve its AUROC by silently dropping difficult windows.
    Direction and absolute-value choice are selected on the same test labels.
    """
    units = list(dict.fromkeys(d.unit))
    best_ds, best_ds_auc, best_ds_info = None, -np.inf, None
    best_u = {u: (-np.inf, None, None) for u in units}
    candidates = 0
    unit_masks = {u: base_mask & (d.unit.to_numpy() == u) for u in units}
    for feat in feats:
        x = values(d, [feat])[:, 0]
        for absolute in (False, True):
            v = np.abs(x) if absolute else x
            vm = np.where(base_mask, v, np.nan)
            per = unit_scores(d, {"v": vm}).set_index("unit").v
            complete_ds = np.isfinite(v[base_mask]).all()
            if complete_ds and per.notna().any():
                candidates += 1
                auc = P.fold_avg_auc(d, vm)
                direction = 1 if auc >= 0.5 else -1
                oriented = auc if direction == 1 else 1-auc
                if oriented > best_ds_auc:
                    best_ds_auc = oriented
                    best_ds = direction * vm
                    best_ds_info = dict(feature=feat, absolute=absolute, direction=direction)
            for u in units:
                auc = per.get(u, np.nan)
                if not np.isfinite(auc) or not np.isfinite(v[unit_masks[u]]).all():
                    continue
                direction = 1 if auc >= 0.5 else -1
                oriented = auc if direction == 1 else 1-auc
                if oriented > best_u[u][0]:
                    best_u[u] = (oriented, direction * vm,
                                 dict(feature=feat, absolute=absolute, direction=direction))
    assert best_ds is not None
    # Units without any two-class fold have undefined AUROC for every score.
    # Keep their windows on the same mask using the dataset choice as a fallback.
    out = best_ds.copy()
    selection = []
    for u, (auc, v, info) in best_u.items():
        if v is not None:
            um = d.unit.to_numpy() == u
            out[um] = v[um]
        selection.append(dict(unit=u, auc=auc, **(info or {})))
    return {"oracle_dataset": best_ds, "oracle_unit": out}, {
        "dataset": best_ds_info, "dataset_candidates": candidates, "units": selection}


def analyse_window(W):
    start = time.monotonic()
    X.raw.cache_clear()
    X._GLOBAL.clear()
    raw, test, cons = {}, {}, {}
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        z = X.load_z(TAG, W, c)
        if z is None:
            continue
        con = cfg["primary"][0]
        d = X.detection(z, con).reset_index(drop=True)
        if d.y.nunique() != 2:
            continue
        raw[c] = X.raw(TAG, W, c)
        test[c], cons[c] = d, con
    feats = features(raw)
    rows, diagnostics, reproduction, selections = [], [], [], []
    for held, dt in test.items():
        fold_start = time.monotonic()
        con = cons[held]
        donor_names = [c for c in test if X.donor(c, held)]
        assert all(X.family(c) != X.family(held) for c in donor_names)
        # Exactly the paper's training frame, including its default feature standardisation.
        donor_z = {c: X.load_z(TAG, W, c, frame=held) for c in donor_names}
        train_primary = {c: X.detection(z, cons[c]).reset_index(drop=True) for c, z in donor_z.items()}
        train_construct = {c: X.detection(z, con).reset_index(drop=True) for c, z in donor_z.items()
                           if X.detection(z, con).y.nunique() == 2}
        train_pooled = {c: pooled_detection(z) for c, z in donor_z.items()}
        raw_dt = X.detection(raw[held], con).reset_index(drop=True)
        assert np.array_equal(dt[M.KEYS + ["rec", "t0", "role"]].to_numpy(),
                              raw_dt[M.KEYS + ["rec", "t0", "role"]].to_numpy())
        train_raw_construct = {c: X.detection(raw[c], con).reset_index(drop=True) for c in train_construct}
        train_raw_pooled = {c: pooled_detection(raw[c]) for c in donor_names}
        sc = {k: np.asarray(P.scores(dt, W)[k], float) for k in BASE}
        diag = dict(corpus=held, construct=con, donor_datasets=donor_names,
                    construct_donors=list(train_construct), features=len(feats))
        if W in (30, 60):
            reference = {"I": sc["I"]}
            for fam, ff in FAMILIES.items():
                ff = [f for f in ff if f in dt.columns]
                s, dd = fit_predict(train_primary, dt, ff, "LR")
                reference[f"learned_{fam}"] = s
                sc[f"learned_{fam}"] = s
                diag[f"learned_{fam}"] = dd
            mask = P.joint_mask(reference)
            reproduction.append(dict(corpus=held, construct=con,
                **{k: P.fold_avg_auc(dt, np.where(mask, v, np.nan)) for k, v in reference.items()}))
        for name, tr, target, kind in (
            ("LR_all_construct", train_construct, dt, "LR"),
            ("HGB_all_construct", train_raw_construct, raw_dt, "HGB"),
            ("LR_all_pooled", train_pooled, dt, "LR"),
            ("HGB_all_pooled", train_raw_pooled, raw_dt, "HGB")):
            sc[name], diag[name] = fit_predict(tr, target, feats, kind)
            print(f"W{W} {held} {name} fitted ({time.monotonic()-fold_start:.1f}s)", flush=True)
        base_mask = P.joint_mask(sc)
        preliminary = unit_scores(dt, {k: np.where(base_mask, v, np.nan) for k, v in sc.items()})
        if not preliminary.I.notna().any():
            # joint_mask deliberately ignores scores undefined across a whole corpus.
            # Such a corpus cannot contribute a paired comparison against I.
            diag.update(windows_total=len(dt), windows_joint=int(base_mask.sum()),
                rest_joint=int(((dt.y.to_numpy() == 0) & base_mask).sum()),
                task_joint=int(((dt.y.to_numpy() == 1) & base_mask).sum()),
                units_total=int(len(preliminary)), units_joint=0, persons_joint=0,
                exclusion_reason="No calibrated unit has a defined I AUROC on the joint window mask",
                elapsed_seconds=time.monotonic()-fold_start)
            diagnostics.append(diag)
            selections.append(dict(corpus=held, construct=con, dataset=None,
                                   dataset_candidates=0, units=[]))
            print(f"W{W} {held} complete: no paired I AUROC, omitted from headline means", flush=True)
            continue
        oo, choice = oracle_scores(dt, feats, base_mask)
        sc.update(oo)
        mask = P.joint_mask(sc)
        # Oracles retain exactly the evaluation mask, including unscorable unit-folds.
        assert np.array_equal(mask, base_mask)
        masked = {k: np.where(mask, v, np.nan) for k, v in sc.items()}
        unit = unit_scores(dt, masked).assign(corpus=held, construct=con)
        # Confirm our exported per-unit means implement fold_avg_auc exactly.
        for k, v in masked.items():
            assert np.isclose(unit[k].mean(), P.fold_avg_auc(dt, v), equal_nan=True, atol=1e-12)
        names = list(sc)
        defined = unit[names].notna().all(axis=1)
        assert not (unit[names].notna().any(axis=1) & ~defined).any()
        rows.extend(unit.loc[defined].to_dict(orient="records"))
        diag.update(windows_total=len(dt), windows_joint=int(mask.sum()),
                    rest_joint=int(((dt.y.to_numpy() == 0) & mask).sum()),
                    task_joint=int(((dt.y.to_numpy() == 1) & mask).sum()),
                    units_total=int(len(unit)), units_joint=int(defined.sum()),
                    persons_joint=int(unit.loc[defined, "participant"].nunique()),
                    elapsed_seconds=time.monotonic()-fold_start)
        diagnostics.append(diag)
        selections.append(dict(corpus=held, construct=con, **choice))
        print(f"W{W} {held} complete: {defined.sum()} units, I={unit.I.mean():.4f}", flush=True)
    repro = {}
    if reproduction:
        t = pd.DataFrame(reproduction)
        actual = t.groupby("construct")[["I", "learned_index", "learned_hrv"]].mean().to_dict(orient="index")
        expected = json.loads((P.OUT / "numbers.json").read_text())["learned"][str(W)]
        differences = {con: {k: actual[con][k]-expected[con][k] for k in actual[con]} for con in actual}
        err = max(abs(v) for rr in differences.values() for v in rr.values())
        assert err <= 1e-3, (W, err, differences)
        repro = dict(actual=actual, expected=expected, differences=differences, max_absolute_error=err,
                     per_dataset=reproduction)
        print(f"W{W} paper reproduction maximum error {err:.3g}", flush=True)
    checkpoint = dict(W=W, features=feats, standardized_features=[f for f in feats if f in M.DIR],
        stored_unit_features=[f for f in feats if f not in M.DIR], units=rows, diagnostics=diagnostics,
        oracle_selections=selections, reproduction=repro, elapsed_seconds=time.monotonic()-start)
    write_json(SCRATCH / f"W{W}.json", checkpoint)
    print(f"W{W} checkpoint written ({checkpoint['elapsed_seconds']:.1f}s)", flush=True)


def summarize(window):
    p = pd.DataFrame(window["units"])
    assert (p.oracle_unit >= p.oracle_dataset - 1e-12).all()
    assert ((p[BASE + LEARNERS + ORACLES] >= 0) &
            (p[BASE + LEARNERS + ORACLES] <= 1)).all().all()
    assert not p.duplicated(["corpus", "unit", "participant", "channel"]).any()
    names = BASE + LEARNERS + ORACLES
    if "learned_index" in p:
        names += ["learned_index", "learned_hrv"]
    per = p.groupby(["construct", "corpus"], sort=True)[names].mean().reset_index()
    counts = p.groupby(["construct", "corpus"], sort=True).agg(units=("unit", "size"), persons=("participant", "nunique"))
    per = per.merge(counts.reset_index(), on=["construct", "corpus"])
    summaries = {}
    for con, g in p.groupby("construct"):
        cm = per[per.construct == con]
        result = {"datasets": int(len(cm)), "families": len({X.family(c) for c in cm.corpus}),
                  "units": len(g), "persons_within_datasets": int(cm.persons.sum()),
                  "means": cm[names].mean().to_dict(), "differences": {}}
        bootstrap = {}
        for fixed in (True, False):
            point, draws = SC.hier_boot(g, names, B=2000, seed=0, fixed_corpora=fixed)
            assert np.allclose(point, cm[names].mean(), atol=1e-12)
            bootstrap["persons" if fixed else "families_and_persons"] = (point, draws)
        for name in names[1:]:
            j = names.index(name)
            r = dict(difference=float(cm[name].mean()-cm.I.mean()),
                     datasets_beating_I=int((cm[name] > cm.I + 1e-12).sum()))
            for label, (point, draws) in bootstrap.items():
                diff = draws[:, j]-draws[:, 0]
                r[label] = dict(lo=float(np.nanquantile(diff, .025)), hi=float(np.nanquantile(diff, .975)))
            result["differences"][name] = r
        summaries[con] = result
    return dict(summary=summaries, per_dataset=per.to_dict(orient="records"))


def table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"] +
                      ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def assemble():
    import hashlib
    import importlib.metadata

    windows = {str(W): json.loads((SCRATCH / f"W{W}.json").read_text()) for W in WS}
    for window in windows.values():
        window.update(summarize(window))
    sources = ["scripts/iter10_ceiling.py", "scripts/paper_numbers.py", "scripts/lodo_learned.py",
               "scripts/xeval.py", "scripts/stats_ci.py", "scripts/rest_scale.py",
               "src/cardiac_index/metrics.py", "reports/paper/numbers.json"]
    provenance = dict(packages={name: importlib.metadata.version(name) for name in
        ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
        source_sha256={name: hashlib.sha256((P.REPO / name).read_bytes()).hexdigest() for name in sources})
    result = dict(tag=TAG, provenance=provenance, windows=windows, method=dict(bootstrap_replicates=2000, bootstrap_seed=0,
        baseline_scores=BASE, logistic_C=.1, logistic_max_iter=2000, hgb=HGB_PARAMS,
        train_family_exclusion=True, first_channel=True,
        LR_input="X.load_z in held-out frame, existing standardisation, design(values plus absolute values)",
        HGB_input="Stored raw beat statistics through X.raw, no clipping, no imputation, NaN allowed",
        oracle_input="X.load_z features, dataset/unit test-label selection of statistic, absolute value and direction",
        oracle_missingness="Each candidate must be finite on every joint window of its dataset/unit",
        construct_training="All donor headline datasets with rest and tasks of the target construct",
        pooled_training="All donor headline datasets, either stress or load task versus rest counted once",
        weights="Within each donor dataset: class mass 0.5 each, dataset total mass 1.0, no renormalisation",
        metric="Mean over datasets of mean over calibrated units, folds averaged inside each unit",
        limitations="Fixed-model transfer benchmark, not a mathematical upper bound on beat-series information"))
    OUT.mkdir(parents=True, exist_ok=True)
    text = ["# Iteration 10A: stored beat-statistic learned ceiling", "",
            "## Headline AUROC on one joint window mask", "",
            "Dataset means weight datasets equally. Dataset counts include only corpora with defined paired AUROCs. Units are calibrated sessions. Cross-fitting folds are averaged inside each unit. All scores, including the optimistic oracles, use the same windows. Only the first channel is used.", ""]
    rows = []
    for W, w in windows.items():
        for con, s in w["summary"].items():
            rows.append([W, con, s["datasets"], s["families"], s["units"]] +
                        [f"{s['means'][name]:.4f}" for name in BASE + LEARNERS + ORACLES])
    text += [table(["W (s)", "Construct", "Datasets", "Families", "Units"] + BASE + LEARNERS + ORACLES, rows), "",
             "## Paired differences from I and dataset wins", "",
             "95% percentile intervals use `stats_ci.hier_boot`, B = 2000 and seed = 0. Persons are resampled with all their sessions. The second interval also resamples dataset families as blocks. Wins count strictly higher dataset mean AUROC, without a significance threshold. Oracle intervals describe label-selected in-sample scores.", ""]
    for con in ("stress", "load"):
        rows = []
        for W, w in windows.items():
            s = w["summary"][con]
            comparison_names = LEARNERS + ORACLES
            if W in ("30", "60"):
                comparison_names += ["learned_index", "learned_hrv"]
            for name in comparison_names:
                d = s["differences"][name]
                a, b = d["persons"], d["families_and_persons"]
                rows.append([W, name, f"{d['difference']:+.4f}", f"[{a['lo']:+.4f}, {a['hi']:+.4f}]",
                             f"[{b['lo']:+.4f}, {b['hi']:+.4f}]", f"{d['datasets_beating_I']}/{s['datasets']}"])
        text += [f"### {con.capitalize()}", "", table(["W (s)", "Score", "Score − I", "Persons 95% CI",
                 "Families + persons 95% CI", "Dataset wins"], rows), ""]
    text += ["## Per-dataset AUROC at 30 and 60 s", ""]
    for W in ("30", "60"):
        names = BASE + LEARNERS + ORACLES + ["learned_index", "learned_hrv"]
        rows = [[r["construct"], r["corpus"], r["units"], r["persons"]] + [f"{r[n]:.4f}" for n in names]
                for r in windows[W]["per_dataset"]]
        text += [f"### W = {W} s", "", table(["Construct", "Dataset", "Units", "Persons"] + names, rows), ""]
    text += ["## Paper-model reproduction on the paper's original mask", "",
             "The two controls use all other-family headline datasets' primary constructs pooled, exactly as `a_learned()`. Their separate reproduction mask contains I and the two controls only. The expanded comparison above adds dHR, absolute dHR and the HRV norm.", ""]
    rows = []
    for W in ("30", "60"):
        r = windows[W]["reproduction"]
        for con, vals in r["actual"].items():
            for name, actual in vals.items():
                rows.append([W, con, name, f"{actual:.8f}", f"{r['expected'][con][name]:.8f}",
                             f"{r['differences'][con][name]:+.3g}"])
    text += [table(["W (s)", "Construct", "Score", "Reproduced", "numbers.json", "Error"], rows), "",
             "## Window coverage", "",
             "Available windows are held-out rest and primary-construct task windows, before the score mask. Calibration windows are not evaluated. A unit needs both classes within at least one cross-fitting fold to have a defined AUROC. The paper's joint_mask ignores scores unavailable across an entire corpus. Such a corpus is omitted from the paired headline comparison when I has no defined unit AUROC.", ""]
    rows = []
    for W, w in windows.items():
        for con in ("stress", "load"):
            ds = [d for d in w["diagnostics"] if d["construct"] == con]
            rows.append([W, con] + [sum(d[n] for d in ds) for n in
                ("windows_total", "windows_joint", "rest_joint", "task_joint", "units_total", "units_joint")])
    text += [table(["W (s)", "Construct", "Windows available", "Joint windows", "Rest", "Task", "Units available", "Joint units"], rows), ""]
    exclusions = [(W, d["corpus"], d["exclusion_reason"]) for W, w in windows.items()
                  for d in w["diagnostics"] if "exclusion_reason" in d]
    if exclusions:
        text += ["Datasets fitted but unavailable for a paired headline comparison:", "",
                 table(["W (s)", "Dataset", "Reason"], exclusions), ""]
    text += ["## Features and fixed analysis choices", ""]
    feats = sorted(set().union(*(w["features"] for w in windows.values())))
    text += [f"Across window lengths, ALL uses the {len(feats)} available stored beat-derived columns: " + ", ".join(f"`{f}`" for f in feats) + ".", "",
             table(["W (s)", "ALL columns", "Absent from eligible tables"],
                   [[W, len(w["features"]), ", ".join(sorted(set(feats)-set(w["features"]))) or "None"]
                    for W, w in windows.items()]), "",
             "The set includes the beat and valid-HRV interval counts. EDA, accelerometer, coverage, artefact fraction, time, task level, calibration duration, fold counts and identity columns are excluded. Requested family features absent from the stored tables are not invented.", "",
             "LR uses `lodo_learned.design()` exactly: clip at ±20, replace NaNs with zero, concatenate values and absolute values. C = 0.1 and max_iter = 2000. Existing features are calibrated and globally scaled through `X.load_z` in the held-out dataset's frame. Extra columns that the existing standardiser does not register remain in their stored units: " +
             ", ".join(f"`{f}`" for f in windows["30"]["stored_unit_features"]) + ".", "",
             "HGB uses the same ALL columns from `X.raw` in their stored units. It receives values without the absolute-value expansion, clipping or imputation. NaNs are allowed. Its prespecified parameters are max_iter = 300, learning_rate = 0.05, max_leaf_nodes = 15, min_samples_leaf = 50, l2_regularization = 1.0, early_stopping = False and random_state = 0.", "",
             "Each donor dataset has total sample-weight mass 1, split equally between rest and task. These weights are preserved without scaling them to the number of windows. LR and HGB therefore use exactly the requested weights, including their interaction with regularisation.", "",
             "Construct models train on donor headline datasets with rest and the target construct. Pooled models count rest once and accept either stress or load tasks. A held-out dataset and its entire family are excluded by `X.donor`. CLARE and CL-Drive share a family. The five AdVitam datasets share a family. At 120 s SenseCobot has no evaluable rest/task comparison and contributes neither test rows nor training windows.", "",
             "The optimistic dataset oracle selects one statistic, its optional absolute value, and its direction using that dataset's own labels to maximise the fold-averaged per-unit mean AUROC. The unit oracle makes the same selection separately within each calibrated unit, with folds averaged before selection. Oracles use the LR input feature frame. A candidate must be finite on every common window in its dataset or unit. Missingness cannot improve a candidate by removing test windows. Selections and candidate counts are included in ceiling.json.", "",
             "Bootstrap intervals condition on fitted models and oracle choices. They do not refit learners or reselect oracles. All source windows were accessed through xeval. The run used at most two analysis processes with OMP, OpenBLAS and MKL limited to one thread. Scratch checkpoints are under `runs/tmp/iter10_ceiling/`.", ""]
    warning_rows = [(W, d["corpus"], k, msg) for W, w in windows.items() for d in w["diagnostics"]
                    for k, v in d.items() if isinstance(v, dict) for msg in v.get("warnings", [])]
    text += [f"Recorded fit warnings: {len(warning_rows)}.", ""]
    if warning_rows:
        text += [table(["W", "Dataset", "Model", "Warning"], warning_rows), ""]
    text += ["## Reading of the ceiling", ""]
    for con in ("stress", "load"):
        pieces = []
        for W in ("30", "60"):
            s = windows[W]["summary"][con]
            best = max(LEARNERS, key=lambda k: s["means"][k])
            d = s["differences"][best]
            ci = d["families_and_persons"]
            pieces.append(f"At {W} s, the highest observed learner is {best} at {s['means'][best]:.4f}, "
                          f"versus I at {s['means']['I']:.4f} (difference {d['difference']:+.4f}, "
                          f"family-resampled 95% CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}])")
        text += [con.capitalize() + ": " + ". ".join(pieces) + ".", ""]
    exceptional = []
    for W, name in (("10", "HGB_all_construct"), ("10", "HGB_all_pooled"), ("120", "HGB_all_construct")):
        s = windows[W]["summary"]["stress"]
        d = s["differences"][name]
        ci = d["families_and_persons"]
        exceptional.append(f"{name} at {W} s gains {d['difference']:+.4f} "
            f"(family-resampled 95% CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}], "
            f"wins in {d['datasets_beating_I']}/{s['datasets']} datasets)")
    text += ["There is transportable information beyond I for stress: " + ". ".join(exceptional) +
             ". The 120 s comparison covers only five datasets and 130 defined units. These intervals are not adjusted for comparisons across window lengths or models.", ""]
    check = [windows[W]["summary"][con]["differences"][name]["families_and_persons"]
             for W in ("30", "60") for con in ("stress", "load") for name in LEARNERS]
    if all(d["lo"] <= 0 <= d["hi"] for d in check):
        text += ["All ALL-feature learner differences at 30 and 60 s have family-resampled 95% intervals that include zero. The unit-label oracles improve load AUROC over I by " +
                 " and ".join(f"{windows[W]['summary']['load']['differences']['oracle_unit']['difference']:.4f} at {W} s"
                              for W in ("30", "60")) + ".", ""]
    text += ["These fixed supervised learners measure how much extra discrimination the stored statistics can transport across dataset families under this training recipe. A small or negative gain supports I as a compact label-free summary relative to these learners. It does not establish that the beat series is information-exhausted. Larger label-selected oracle gains show dataset or person-specific choices that would require test labels and do not establish a deployable improvement. The ALL-feature LR retains the existing standardiser's treatment of extra features, and the prespecified HGB's weight scale affects its regularisation. Neither model search nor additional features extracted from the beat series were evaluated. The best observed learner is selected here only to describe the results and has no multiplicity-adjusted interval.", "", "DONE"]
    write_json(OUT / "ceiling.json", result)
    (OUT / "CEILING.md").write_text("\n".join(text) + "\n")
    print(f"Wrote {OUT / 'CEILING.md'} and ceiling.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", nargs="+", type=int, choices=WS, default=list(WS))
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if args.assemble:
        assemble()
    else:
        for W in args.windows:
            analyse_window(W)


if __name__ == "__main__":
    main()
