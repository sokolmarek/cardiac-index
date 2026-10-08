"""Iteration 12A. Fixed supervised benchmark using the paper3 windows through xeval.

Run: python scripts/iter12_ml.py --workers 3
Resume uses per-corpus score checkpoints and other-family model checkpoints.
Assemble and independently verify: python scripts/iter12_ml.py --assemble
"""
from __future__ import annotations
import os
import sys
sys.dont_write_bytecode = True
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['TMPDIR'] = 'runs/tmp'
import argparse
import hashlib
import inspect
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score, f1_score
import iter10_ceiling as C
P, X, M, SC = C.P, C.X, C.M, C.SC
RS = P.RS
SCRATCH = Path(os.environ['TMPDIR']) / 'iter12_ml'
OUT = P.REPO / 'reports/benchmark/iter12'
WS = (10, 30, 60)
MODELS = ('LR', 'LDA', 'GNB', 'KNN', 'LinearSVC', 'SVC', 'DT', 'RF', 'ET', 'AdaBoost', 'HGB', 'MLP')
SMALL = ('LR', 'RF', 'HGB', 'MLP')
RAW_MODELS = ('RF', 'HGB', 'MLP')
HRV = ('hrv_hr', 'hrv_hr_med', 'hrv_rmssd', 'hrv_sdnn', 'hrv_sd1', 'hrv_sd2', 'hrv_sd1_sd2', 'hrv_baevsky')
BASE = C.BASE
KEYS = ['corpus', 'unit', 'channel', 'fold', 'rec', 't0', 'role', 'name']
VERSION = '12A-v1'
TREE = ('DT', 'RF', 'ET', 'AdaBoost', 'HGB')


def variants(W, regime):
    models = SMALL if W == 10 or regime == 'R3' else MODELS
    return [(f'PERSONAL_{feat}_{model}', 'PERSONAL', feat, model) for feat in ('HRV', 'ALL') for model in models] + (
        [(f'RAW_{feat}_{model}', 'RAW', feat, model) for feat in ('HRV', 'ALL') for model in RAW_MODELS]
        if W != 10 and regime != 'R3' else [])


def estimator(kind):
    return {
        'LR': lambda: LogisticRegression(C=1, max_iter=2000, random_state=0),
        'LDA': lambda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'),
        'GNB': GaussianNB,
        'KNN': lambda: KNeighborsClassifier(n_neighbors=50, weights='distance', n_jobs=1),
        'LinearSVC': lambda: LinearSVC(C=.1, random_state=0, max_iter=2000),
        'SVC': lambda: SVC(C=1, kernel='rbf', gamma='scale', random_state=0),
        'DT': lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=0),
        'RF': lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features='sqrt', n_jobs=1, random_state=0),
        'ET': lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10, max_features='sqrt', n_jobs=1, random_state=0),
        'AdaBoost': lambda: AdaBoostClassifier(n_estimators=200, learning_rate=.5, random_state=0),
        'HGB': lambda: HistGradientBoostingClassifier(**C.HGB_PARAMS),
        'MLP': lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=300, random_state=0),
    }[kind]()


def cap_training(train, kind):
    # Iteration 10 dataset/class weighting, recomputed after the fixed caps.
    rng = np.random.default_rng(0)
    capped = {}
    for c in sorted(train):
        d = train[c]
        if d.y.nunique() < 2:
            continue
        idx = []
        for y in (0, 1):
            pos = np.flatnonzero(d.y.to_numpy() == y)
            idx.extend(rng.choice(pos, min(2000, len(pos)), replace=False))
        capped[c] = d.iloc[np.sort(idx)].copy()
    assert capped
    total = sum(map(len, capped.values()))
    if kind in ('SVC', 'KNN') and total > 20000:
        # Fixed proportional allocation with at least one window per dataset/class.
        cells = [(c, y, np.flatnonzero(d.y.to_numpy() == y)) for c, d in capped.items() for y in (0, 1)]
        target = np.array([len(p) for _, _, p in cells], float) * 20000 / total
        n = np.maximum(1, np.floor(target).astype(int))
        while n.sum() < 20000:
            j = int(np.argmax(target - n)); n[j] += 1
        while n.sum() > 20000:
            j = int(np.argmax(np.where(n > 1, n-target, -np.inf))); n[j] -= 1
        selected = {c: [] for c in capped}
        for (c, y, pos), k in zip(cells, n):
            selected[c].extend(rng.choice(pos, k, replace=False))
        capped = {c: d.iloc[np.sort(selected[c])].copy() for c, d in capped.items()}
    ds, weights, counts = [], [], {}
    for c, d in capped.items():
        y = d.y.to_numpy(int)
        w = np.where(y == 1, .5 / y.sum(), .5 / (1-y).sum())
        assert np.isclose(w[y == 0].sum(), .5) and np.isclose(w[y == 1].sum(), .5)
        ds.append(d); weights.append(w)
        counts[c] = {'rest': int((y == 0).sum()), 'task': int(y.sum()), 'persons': int(d.participant.nunique())}
    return pd.concat(ds, ignore_index=True), np.concatenate(weights), counts


class WindowData:
    def __init__(self, W):
        self.W = W
        X.raw.cache_clear(); X._GLOBAL.clear(); RS._CACHE.clear()
        self.raw = {c: X.raw(P.TAG, W, c) for c in X.CONDS if X.headline(c)}
        self.raw = {c: d for c, d in self.raw.items() if d is not None and X.detection(d, X.CONDS[c]['primary'][0]).y.nunique() == 2}
        self.features = C.features(self.raw)
        assert len(self.features) == 46 and set(HRV) <= set(self.features)
        self.extras = [f for f in self.features if f not in M.DIR]
        self.centered, spread = {}, {}
        # Additional stored features: own calibration median, other-family held-out rest spread.
        # No task labels enter these personal reference constants.
        for c in X.CONDS:
            raw = X.raw(P.TAG, W, c)
            if raw is None:
                continue
            a = raw.reindex(columns=M.KEYS + ['role'] + self.extras).copy()
            a[self.extras] = a[self.extras].replace([np.inf, -np.inf], np.nan)
            med = a[a.role == 'calib_fit'].groupby(M.KEYS)[self.extras].median()
            a[self.extras] = a[self.extras].to_numpy() - med.reindex(a.set_index(M.KEYS).index).to_numpy()
            self.centered[c] = a[self.extras].to_numpy()
            rest = a[a.role == 'rest'].groupby(M.KEYS)[self.extras]
            sp = (rest.quantile(.75) - rest.quantile(.25)) / 1.349
            sp = sp.where((rest.count() >= RS.MIN_REST) & (sp > 1e-9))
            spread[c] = sp.median()
        self.spread = pd.DataFrame(spread).T
        self.frames = {}
        self.tests = {}
        self.base = {}
        for c in self.raw:
            registered = [f for f in self.features if f in M.DIR]
            constants = X.scale_const(P.TAG, W, c).reindex(registered)
            assert np.isfinite(constants).all() and (constants > 0).all(), (W, c, 'Unavailable other-family registered-feature constants')
            z = X.load_z(P.TAG, W, c)
            d = X.detection(z, X.CONDS[c]['primary'][0]).reset_index(drop=True)
            self.tests[c] = d
            self.base[c] = {k: np.asarray(P.scores(d, W)[k], float) for k in BASE}

    def full(self, c, held, frame):
        if frame == 'RAW':
            return self.raw[c]
        key = (c, X.family(held))
        if key not in self.frames:
            z = X.load_z(P.TAG, self.W, c, frame=held)
            r = self.spread.loc[[other for other in self.spread.index if X.donor(other, held)]].median()
            # A feature with no estimable donor rest spread uses a fixed unit divisor.
            # This is not a test-derived fallback. Constant features are imputed subsequently.
            r = r.where(np.isfinite(r) & (r > 1e-9), 1.)
            z[self.extras] = self.centered[c] / r.reindex(self.extras).to_numpy()
            self.frames[key] = z
        return self.frames[key]

    def training(self, held, regime, frame):
        con = X.CONDS[held]['primary'][0]
        names = [c for c in self.raw if X.donor(c, held)]
        if regime == 'R3':
            names = [c for c in names if X.CONDS[c]['primary'][0] != con]
        out = {}
        for c in names:
            target = X.CONDS[c]['primary'][0] if regime == 'R3' else con
            d = X.detection(self.full(c, held, frame), target).reset_index(drop=True)
            if d.y.nunique() == 2:
                out[c] = d
        assert out and all(X.donor(c, held) for c in out)
        return out

    def index_in_frame(self, train, held):
        # Reuse paper components while correcting their corpus-specific scale arguments
        # for donor windows expressed in the evaluated family's frame.
        ah = X.scale_const(P.TAG, self.W, held)
        rh = RS.rest_const(P.TAG, self.W, held)
        values = []
        for c, d in train.items():
            comp = P.components(d, self.W)
            ac = X.scale_const(P.TAG, self.W, c)
            rc = RS.rest_const(P.TAG, self.W, c)
            v = sum(comp[k] * ah[f] / ac[f] * rc[f] / rh[f] for k, f in RS.COMPONENTS.items()) / np.sqrt(3)
            values.append(v)
        return np.concatenate(values)


def best_threshold(y, s):
    finite = np.isfinite(s)
    y, s = np.asarray(y)[finite], np.asarray(s)[finite]
    if len(np.unique(y)) < 2:
        return 0., {'eligible_training_windows': len(y), 'fallback': 'No two-class finite training index'}
    fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
    b = (tpr + 1-fpr) / 2
    j = int(np.argmax(b))
    # Replace +inf by the immediately greater finite value for JSON portability.
    t = thresholds[j]
    if not np.isfinite(t):
        t = np.nextafter(s.max(), np.inf)
    return float(t), {'eligible_training_windows': len(y), 'training_balanced_accuracy': float(b[j])}


def fit_model(train, feats, kind):
    start = time.monotonic()
    d, weights, counts = cap_training(train, kind)
    xx = C.values(d, feats)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    xx = imputer.fit_transform(xx)
    scaler = None
    if kind not in TREE:
        scaler = StandardScaler().fit(xx)
        xx = scaler.transform(xx)
    model = estimator(kind)
    y = d.y.to_numpy(int)
    weighted = 'sample_weight' in inspect.signature(model.fit).parameters
    resample_counts = None
    if not weighted:
        ix = np.random.default_rng(0).choice(len(y), len(y), replace=True, p=weights/weights.sum())
        xx, y = xx[ix], y[ix]
        rr = d.iloc[ix]
        resample_counts = {c: {'rest': int(((rr.corpus == c) & (rr.y == 0)).sum()), 'task': int(((rr.corpus == c) & (rr.y == 1)).sum())} for c in counts}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(xx, y, **({'sample_weight': weights} if weighted else {}))
    diag = {'kind': kind, 'windows': len(y), 'training_datasets': list(counts), 'counts': counts,
            'dataset_weight_sum': float(weights.sum()), 'sample_weight': weighted,
            'weighted_resample': resample_counts, 'all_missing_training_features': [feats[j] for j in np.flatnonzero(np.isnan(C.values(d, feats)).all(axis=0))],
            'warnings': [str(w.message) for w in caught], 'fit_seconds': time.monotonic()-start,
            'n_iter': np.asarray(model.n_iter_).tolist() if hasattr(model, 'n_iter_') else None, 'parameters': model.get_params()}
    return (imputer, scaler, model), diag


def predict(bundle, d, feats):
    imputer, scaler, model = bundle
    xx = imputer.transform(C.values(d, feats))
    if scaler is not None:
        xx = scaler.transform(xx)
    if isinstance(model, (LinearSVC, SVC)):
        s = model.decision_function(xx)
        pred = s >= 0
    else:
        s = model.predict_proba(xx)[:, 1]
        pred = s >= .5
    assert np.isfinite(s).all()
    return np.asarray(s, float), np.asarray(pred, bool)


def run_corpus(data, held, regime):
    W = data.W
    path = SCRATCH / f'part_W{W}_{regime}_{held}.parquet'
    diagpath = path.with_suffix('.json')
    if path.exists() and diagpath.exists():
        return
    start = time.monotonic()
    dt = data.tests[held]
    con = X.CONDS[held]['primary'][0]
    result = dt[KEYS + ['participant', 'y']].copy().assign(construct=con)
    for k, v in data.base[held].items():
        result[k] = v
    diag = {'W': W, 'regime': regime, 'corpus': held, 'construct': con, 'fits': {}, 'thresholds': []}
    personal = X.detection(data.full(held, held, 'PERSONAL'), con).reset_index(drop=True)
    raw = X.detection(data.full(held, held, 'RAW'), con).reset_index(drop=True)
    assert np.array_equal(dt[KEYS].to_numpy(), raw[KEYS].to_numpy())
    if regime == 'R2':
        groups = dt.participant.to_numpy()
        folds = list(GroupKFold(n_splits=min(5, dt.participant.nunique())).split(dt, dt.y, groups))
        result['evaluation_fold'] = -1
        result['I_pred'] = False
        for j, (tr, te) in enumerate(folds):
            assert set(groups[tr]).isdisjoint(set(groups[te]))
            assert set(dt.iloc[tr].unit).isdisjoint(set(dt.iloc[te].unit))
            result.loc[te, 'evaluation_fold'] = j
            capped, _, _ = cap_training({held: personal.iloc[tr]}, 'LR')
            # Same index as evaluation, referenced to that person's own calibration.
            s = P.scores(capped, W)['I']
            threshold, td = best_threshold(capped.y, s)
            result.loc[te, 'I_pred'] = data.base[held]['I'][te] >= threshold
            diag['thresholds'].append({'fold': j, 'threshold': threshold, **td, 'train_persons': len(set(groups[tr])), 'test_persons': len(set(groups[te]))})
        for name, frame, feat, kind in variants(W, regime):
            feats = list(HRV) if feat == 'HRV' else data.features
            target = personal if frame == 'PERSONAL' else raw
            scores, predictions, infos = np.full(len(dt), np.nan), np.zeros(len(dt), bool), []
            for j, (tr, te) in enumerate(folds):
                bundle, fd = fit_model({held: target.iloc[tr]}, feats, kind)
                scores[te], predictions[te] = predict(bundle, target.iloc[te], feats)
                infos.append({'fold': j, **fd})
            result[name], result[name + '__pred'] = scores, predictions
            diag['fits'][name] = infos
            print(f'W{W} {regime} {held} {name} ({time.monotonic()-start:.0f}s)', flush=True)
    else:
        train_personal = data.training(held, regime, 'PERSONAL')
        capped, _, _ = cap_training(train_personal, 'LR')
        # dict grouping order matches cap_training's concatenation order.
        capped_by = {c: g for c, g in capped.groupby('corpus', sort=False)}
        s = data.index_in_frame(capped_by, held)
        threshold, td = best_threshold(capped.y, s)
        result['I_pred'] = data.base[held]['I'] >= threshold
        result['evaluation_fold'] = -1
        diag['thresholds'].append({'threshold': threshold, **td})
        for name, frame, feat, kind in variants(W, regime):
            feats = list(HRV) if feat == 'HRV' else data.features
            train = train_personal if frame == 'PERSONAL' else data.training(held, regime, frame)
            signature = [VERSION, W, regime, X.family(held), con, name, sorted(train)]
            key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]
            cache = SCRATCH / f'model_{key}.joblib'
            reused = cache.exists()
            if reused:
                bundle, fd = joblib.load(cache)
            else:
                bundle, fd = fit_model(train, feats, kind)
                joblib.dump((bundle, fd), cache)
            target = personal if frame == 'PERSONAL' else raw
            result[name], result[name + '__pred'] = predict(bundle, target, feats)
            diag['fits'][name] = [{'reused_family_fit': reused, 'cache_key': key, **fd}]
            print(f'W{W} {regime} {held} {name} ({time.monotonic()-start:.0f}s)', flush=True)
    assert not result.duplicated(KEYS).any()
    assert (result.evaluation_fold >= 0).all() if regime == 'R2' else True
    result.to_parquet(path, index=False)
    diag['elapsed_seconds'] = time.monotonic()-start
    C.write_json(diagpath, diag)


def run_window(W):
    start = time.monotonic()
    data = WindowData(W)
    for regime in ('R1', 'R2', 'R3'):
        for held in data.tests:
            run_corpus(data, held, regime)
    C.write_json(SCRATCH / f'features_W{W}.json', {'W': W, 'features': data.features, 'extra_features': data.extras, 'extra_rest_spreads': data.spread.reset_index(names='corpus').to_dict('records'), 'elapsed_seconds': time.monotonic()-start})
    print(f'W{W} all fits complete ({time.monotonic()-start:.0f}s)', flush=True)


def secondary(d, names, mask):
    y = d.loc[mask, 'y'].to_numpy(int)
    rows = []
    for name in names:
        s = d.loc[mask, name].to_numpy(float)
        predname = name + '__pred' if name != 'I' else 'I_pred'
        row = {'score': name, 'pooled_auroc': float(roc_auc_score(y, s))}
        if predname in d:
            pred = d.loc[mask, predname].to_numpy(int)
            row.update(balanced_accuracy=float(balanced_accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, average='macro', zero_division=0)))
        rows.append(row)
    return rows


def summaries(units, names):
    per = units.groupby(['construct', 'corpus'], sort=True)[names].mean().reset_index()
    counts = units.groupby(['construct', 'corpus']).agg(units=('unit', 'size'), persons=('participant', 'nunique')).reset_index()
    per = per.merge(counts, on=['construct', 'corpus'])
    summary = {}
    for con, g in units.groupby('construct'):
        cm = per[per.construct == con]
        point, family_draws = SC.hier_boot(g, names, B=2000, seed=0, fixed_corpora=False)
        _, person_draws = SC.hier_boot(g, names, B=2000, seed=0, fixed_corpora=True)
        assert np.allclose(point, cm[names].mean(), atol=1e-12)
        differences = {}
        for j, name in enumerate(names[1:], 1):
            dif = {'difference': float(point[j]-point[0]), 'datasets_beating_I': list(cm.loc[cm[name] > cm.I + 1e-12, 'corpus'])}
            for label, draws in [('persons', person_draws), ('families_and_persons', family_draws)]:
                lo, hi = np.nanquantile(draws[:, j]-draws[:, 0], [.025, .975])
                dif[label] = {'lo': float(lo), 'hi': float(hi)}
            ci = dif['families_and_persons']
            dif['reading'] = 'model better' if ci['lo'] > 0 else ('I better' if ci['hi'] < 0 else 'no clear difference')
            differences[name] = dif
        summary[con] = {'datasets': len(cm), 'families': len({X.family(c) for c in cm.corpus}), 'units': len(g), 'persons_within_datasets': int(cm.persons.sum()), 'means': dict(zip(names, point)), 'differences': differences}
    return {'summary': summary, 'per_dataset': per.to_dict('records')}


def assemble_window(W):
    print(f'W{W} verification: rebuilding source frames', flush=True)
    data = WindowData(W)
    frames = {}
    diagnostics = []
    for regime in ('R1', 'R2', 'R3'):
        parts = []
        for c in data.tests:
            path = SCRATCH / f'part_W{W}_{regime}_{c}.parquet'
            d = pd.read_parquet(path)
            # Verify saved keys, labels and baseline values against fresh source access.
            src = data.tests[c]
            assert np.array_equal(d[KEYS + ['participant', 'y']].to_numpy(), src[KEYS + ['participant', 'y']].to_numpy())
            for k in BASE:
                assert np.allclose(d[k], data.base[c][k], atol=1e-12, equal_nan=True)
            for name, *_ in variants(W, regime):
                assert np.isfinite(d[name]).all()
                assert d[name + '__pred'].notna().all()
                threshold = 0 if name.endswith(('_SVC', '_LinearSVC')) else .5
                assert np.array_equal(d[name + '__pred'], d[name] >= threshold)
                if threshold == .5:
                    assert d[name].between(0, 1).all()
            if regime == 'R2':
                assert d.groupby('participant').evaluation_fold.nunique().eq(1).all()
                assert d.groupby('unit').evaluation_fold.nunique().eq(1).all()
                splits = GroupKFold(n_splits=min(5, src.participant.nunique())).split(src, src.y, src.participant)
                for j, (tr, te) in enumerate(splits):
                    assert (d.iloc[te].evaluation_fold == j).all()
                    assert set(src.iloc[tr].participant).isdisjoint(src.iloc[te].participant)
            parts.append(d)
            dg = json.loads(path.with_suffix('.json').read_text())
            for name, fits in dg['fits'].items():
                kind = name.rsplit('_', 1)[1]
                for fit in fits:
                    assert all(v['rest'] <= 2000 and v['task'] <= 2000 for v in fit['counts'].values())
                    assert fit['windows'] == sum(v['rest'] + v['task'] for v in fit['counts'].values())
                    assert np.isclose(fit['dataset_weight_sum'], len(fit['counts']))
                    assert fit['windows'] <= 20000 if kind in ('SVC', 'KNN') else True
                    if regime != 'R2':
                        assert all(X.donor(other, c) for other in fit['training_datasets'])
                    else:
                        assert fit['training_datasets'] == [c]
                if regime != 'R2':
                    # Independently reconstruct source feature rows and score a fixed
                    # sample with the saved fitted model, rather than trusting exports.
                    frame, feature_set, _ = name.split('_')
                    target = X.detection(data.full(c, c, frame), X.CONDS[c]['primary'][0]).reset_index(drop=True)
                    rng = np.random.default_rng(0)
                    sample = np.concatenate([rng.choice(np.flatnonzero(target.y.to_numpy() == label), min(16, int((target.y == label).sum())), replace=False) for label in (0, 1)])
                    bundle, cached_diag = joblib.load(SCRATCH / f"model_{fits[0]['cache_key']}.joblib")
                    feats = list(HRV) if feature_set == 'HRV' else data.features
                    score, prediction = predict(bundle, target.iloc[sample], feats)
                    assert np.allclose(d.iloc[sample][name], score, atol=1e-12, rtol=1e-12)
                    assert np.array_equal(d.iloc[sample][name+'__pred'], prediction)
            diagnostics.append(dg)
        frames[regime] = pd.concat(parts, ignore_index=True)
        print(f'W{W} {regime}: source keys, scores, grouping and fit diagnostics checked', flush=True)
    # One mask per dataset and W, shared by every model, frame and all three regimes.
    # Entirely missing I cannot participate in paired comparisons even though P.joint_mask ignores it.
    masks, coverage = {}, []
    for c in data.tests:
        ds = {r: f[f.corpus == c].reset_index(drop=True) for r, f in frames.items()}
        ref = ds['R1']
        all_scores = {k: ref[k].to_numpy(float) for k in BASE}
        for r, d in ds.items():
            assert np.array_equal(ref[KEYS].to_numpy(), d[KEYS].to_numpy())
            for name, *_ in variants(W, r):
                all_scores[r+'_'+name] = d[name].to_numpy(float)
        mask = P.joint_mask(all_scores) & np.isfinite(ref.I.to_numpy(float))
        masks[c] = mask
        preliminary = C.unit_scores(data.tests[c], {'I': np.where(mask, ref.I, np.nan)})
        coverage.append({'corpus': c, 'construct': X.CONDS[c]['primary'][0], 'windows_available': len(ref), 'windows_joint': int(mask.sum()), 'rest_joint': int(((ref.y == 0) & mask).sum()), 'task_joint': int(((ref.y == 1) & mask).sum()), 'units_available': len(preliminary), 'units_joint': int(preliminary.I.notna().sum()), 'persons_joint': int(preliminary.loc[preliminary.I.notna(), 'participant'].nunique()), 'exclusion': None if preliminary.I.notna().any() else 'No defined paired index AUROC'})
    output, unit_frames = {}, {}
    for regime, frame in frames.items():
        names = BASE + [v[0] for v in variants(W, regime)]
        rows, secondary_rows = [], []
        frame['joint_mask'] = False
        frame['paired_unit'] = False
        for c in data.tests:
            idx = np.flatnonzero(frame.corpus.to_numpy() == c)
            d = frame.iloc[idx].reset_index(drop=True)
            mask = masks[c]
            unit = C.unit_scores(data.tests[c], {k: np.where(mask, d[k], np.nan) for k in names})
            good = unit[names].notna().all(axis=1)
            assert not (unit[names].notna().any(axis=1) & ~good).any()
            for name in names:
                assert np.isclose(unit[name].mean(), P.fold_avg_auc(data.tests[c], np.where(mask, d[name], np.nan)), atol=1e-12, equal_nan=True)
            if good.any():
                row = unit.loc[good].assign(corpus=c, construct=X.CONDS[c]['primary'][0])
                rows.append(row)
                valid_units = set(row.unit)
                paired = d.unit.isin(valid_units).to_numpy()
                frame.loc[idx, 'paired_unit'] = paired
                ss = secondary(d, names, mask)
                secondary_rows.extend({'corpus': c, 'construct': X.CONDS[c]['primary'][0], **s} for s in ss)
            frame.loc[idx, 'joint_mask'] = mask
        units = pd.concat(rows, ignore_index=True)
        assert not units.duplicated(['corpus', 'unit', 'participant', 'channel']).any()
        assert ((units[names] >= 0) & (units[names] <= 1)).all().all()
        unit_frames[regime] = units
        output[regime] = {**summaries(units, names), 'secondary_per_dataset': secondary_rows}
        target = SCRATCH / f'scores_W{W}_{regime}.parquet'
        frame.to_parquet(target, index=False)
        units.to_parquet(SCRATCH / f'units_W{W}_{regime}.parquet', index=False)
        check = pd.read_parquet(target)
        assert check.equals(frame)
        print(f'W{W} {regime}: metrics, bootstrap summaries and score export checked', flush=True)
    common_names = [v[0] for v in variants(W, 'R1')]
    a, b = unit_frames['R1'], unit_frames['R2']
    merged = a.merge(b, on=['corpus', 'construct', 'unit', 'participant', 'channel'], suffixes=('_R1', '_R2'), validate='one_to_one')
    assert len(merged) == len(a) == len(b)
    assert np.array_equal(merged.I_R1, merged.I_R2)
    gap_rows = merged[['corpus', 'construct', 'unit', 'participant', 'channel']].copy()
    gap_rows['I'] = 0.
    for name in common_names:
        gap_rows[name] = merged[name+'_R2'] - merged[name+'_R1']
    gap = summaries(gap_rows, ['I'] + common_names)
    for con, s in gap['summary'].items():
        for name in common_names:
            expected = output['R2']['summary'][con]['means'][name] - output['R1']['summary'][con]['means'][name]
            assert np.isclose(s['means'][name], expected, atol=1e-12)
            difference = s['differences'][name]
            difference['datasets_positive_gap'] = difference.pop('datasets_beating_I')
            interval = difference['families_and_persons']
            difference['reading'] = 'within-dataset better' if interval['lo'] > 0 else ('transfer better' if interval['hi'] < 0 else 'no clear gap')
    reproduction = {}
    reference = P.REPO / 'reports/benchmark/iter10/ceiling.json'
    if reference.exists():
        old = json.loads(reference.read_text())['windows'][str(W)]['per_dataset']
        expected = {row['corpus']: row['I'] for row in old}
        errors = {row['corpus']: row['I'] - expected[row['corpus']] for row in output['R1']['per_dataset']}
        assert max(map(abs, errors.values())) < 1e-12, (W, errors)
        reproduction = {'reference': str(reference.relative_to(P.REPO)), 'index_per_dataset_errors': errors, 'maximum_absolute_error': max(map(abs, errors.values()))}
    print(f'W{W}: paired transfer gaps and iteration 10 index reproduction checked', flush=True)
    return {'features': data.features, 'extra_features': data.extras, 'coverage': coverage, 'regimes': output, 'transfer_gap': gap, 'diagnostics': diagnostics, 'source_frame_sha256': source_frame_hashes(W), 'iteration10_index_reproduction': reproduction,
            'verification': {'keys_labels_and_baselines_match_source': True, 'cached_transfer_models_reproduce_sampled_source_scores': True, 'participant_splits_and_classification_thresholds_checked': True, 'caps_and_family_exclusions_checked': True, 'unit_means_match_fold_avg_auc': True, 'R1_R2_index_identical': True, 'parquet_readback_equal': True}}


def fmt(x):
    return f'{x:.4f}' if x is not None else 'NA'


def source_frame_hashes(W):
    """Hash the exact first-channel frames accessed through xeval, including reference donors."""
    hashes = {}
    for c in X.CONDS:
        d = X.raw(P.TAG, W, c)
        if d is not None:
            digest = hashlib.sha256()
            digest.update(json.dumps([(str(k), str(v)) for k, v in d.dtypes.items()]).encode())
            digest.update(pd.util.hash_pandas_object(d, index=True).to_numpy().tobytes())
            hashes[f'W{W}/{c}'] = digest.hexdigest()
    return hashes


def ci(d):
    return f"[{d['lo']:+.4f}, {d['hi']:+.4f}]"


def report(result):
    text = ['# Iteration 12A: supervised ML accuracy and transfer', '']
    rows = []
    for W, w in result['windows'].items():
        for r in ('R1', 'R2', 'R3'):
            for con, s in w['regimes'][r]['summary'].items():
                rows.append([W, r, con, s['datasets'], s['families'], s['units']] + [fmt(s['means'][k]) for k in BASE])
    text += [C.table(['W (s)', 'Regime', 'Construct', 'Datasets', 'Families', 'Units'] + BASE, rows), '']
    # Tables first. Every requested model gets its estimate and both bootstrap intervals.
    for W, w in result['windows'].items():
        for r in ('R1', 'R2', 'R3'):
            for con, s in w['regimes'][r]['summary'].items():
                rows = []
                for name in s['means']:
                    if name == 'I':
                        continue
                    d = s['differences'][name]
                    rows.append([name, fmt(s['means'][name]), f"{d['difference']:+.4f}", ci(d['persons']), ci(d['families_and_persons']), f"{len(d['datasets_beating_I'])}/{s['datasets']}", d['reading']])
                text += [f'### W = {W} s, {r}, {con}', '', C.table(['Score', 'AUROC', 'Score − I', 'Persons 95% CI', 'Families + persons 95% CI', 'Dataset wins', 'Reading'], rows), '']
    rows = []
    for W, w in result['windows'].items():
        for con, s in w['transfer_gap']['summary'].items():
            for name, d in s['differences'].items():
                rows.append([W, con, name, f"{s['means'][name]:+.4f}", ci(d['persons']), ci(d['families_and_persons'])])
    text += ['### Transfer gaps on identical windows', '', C.table(['W (s)', 'Construct', 'Model', 'R2 − R1 AUROC', 'Persons 95% CI', 'Families + persons 95% CI'], rows), '']
    for W, w in result['windows'].items():
        for r in ('R1', 'R2', 'R3'):
            names = BASE + [v[0] for v in variants(int(W), r)]
            rows = [[d['construct'], d['corpus'], d['units'], d['persons']] + [fmt(d[n]) for n in names] for d in w['regimes'][r]['per_dataset']]
            text += [f'### Per-dataset AUROC, W = {W} s, {r}', '', C.table(['Construct', 'Dataset', 'Units', 'Persons'] + names, rows), '']
    rows = []
    for W, w in result['windows'].items():
        for r in ('R1', 'R2', 'R3'):
            for con, s in w['regimes'][r]['summary'].items():
                sec = pd.DataFrame(w['regimes'][r]['secondary_per_dataset'])
                for name in s['means']:
                    g = sec[(sec.construct == con) & (sec.score == name)]
                    rows.append([W, r, con, name, fmt(g.pooled_auroc.mean()), fmt(g.balanced_accuracy.mean()) if 'balanced_accuracy' in g and g.balanced_accuracy.notna().any() else 'NA', fmt(g.macro_f1.mean()) if 'macro_f1' in g and g.macro_f1.notna().any() else 'NA'])
    text += ['### Secondary metrics, equal dataset means', '', C.table(['W (s)', 'Regime', 'Construct', 'Score', 'Pooled AUROC', 'Balanced accuracy', 'Macro F1'], rows), '']
    rows = [[W, d['construct'], d['corpus'], d['windows_available'], d['windows_joint'], d['rest_joint'], d['task_joint'], d['units_joint'], d['persons_joint'], d['exclusion'] or 'Included'] for W, w in result['windows'].items() for d in w['coverage']]
    text += ['### Common-window coverage', '', C.table(['W (s)', 'Construct', 'Dataset', 'Available', 'Joint', 'Rest', 'Task', 'Units', 'Persons', 'Status'], rows), '']
    rows, warn_count = [], 0
    for W, w in result['windows'].items():
        for r in ('R1', 'R2', 'R3'):
            for name, *_ in variants(int(W), r):
                fits = [f for d in w['diagnostics'] if d['regime'] == r for f in d['fits'][name]]
                unique_fits = list({f.get('cache_key', f'within_{j}'): f for j, f in enumerate(fits)}.values())
                nw = sum(len(f['warnings']) for f in unique_fits)
                warn_count += nw
                rows.append([W, r, name, len(unique_fits), min(f['windows'] for f in fits), max(f['windows'] for f in fits), 'weight resample' if not fits[0]['sample_weight'] else 'sample_weight', nw])
    text += ['### Training sizes and warnings', '', C.table(['W (s)', 'Regime', 'Model', 'Unique fits', 'Minimum windows', 'Maximum windows', 'Balance method', 'Warnings'], rows), '']
    rows = []
    for W, w in result['windows'].items():
        for r in ('R1', 'R2', 'R3'):
            for con, s in w['regimes'][r]['summary'].items():
                for name, d in s['differences'].items():
                    if name not in BASE:
                        rows.append([W, r, con, name, ', '.join(d['datasets_beating_I']) or 'None'])
    text += ['### Datasets where each model exceeds I', '', C.table(['W (s)', 'Regime', 'Construct', 'Model', 'Datasets with strictly higher mean AUROC'], rows), '']
    text += ['### Fixed choices and verification', '',
        'R1 trains on all eligible other-family headline datasets with rest and the target construct. A donor can contribute a nonprimary target construct, as in iteration 10. R2 uses GroupKFold with min(5, participants) folds within each dataset. Both calibration folds and every session of a participant stay together. R3 trains on other-family headline datasets whose primary construct is the opposite construct. Only the first stored channel and the primary target construct are evaluated.', '',
        'The primary metric is the fold-averaged unit AUROC, averaged over units within each dataset and then equally over datasets. All models, frames and regimes share one joint evaluation-window mask at each W. A dataset with no defined index AUROC is excluded from paired summaries. Pooled AUROC, balanced accuracy and macro F1 use that same window mask, pool persons within each dataset and then weight datasets equally. Detailed secondary values for every dataset are in ml.json.', '',
        'PERSONAL uses X.load_z in the evaluated family’s frame. Registered columns retain the iteration 10 calibration-median, physiological direction and log-transform conventions. The 17 unregistered columns use their own unit/channel/calibration-fold median and the median other-family dataset resting departure IQR / 1.349, estimated from at least four finite rest windows per calibration fold. Undefined or zero extra-feature population spreads use a fixed divisor of one. These reference constants are label free and fixed across R1 and R2. They use the same paper reference pool as I, including other-family nonheadline corpora. Evaluation persons contribute only their allowed individual calibration medians and stored beat-model references. Population constants exclude their whole dataset family.', '',
        'RAW uses stored feature units. HRV contains the eight specified classical features. ALL contains the 46 iteration 10 stored beat statistics, including the index inputs. Neither feature set is expanded with absolute values. Median imputation is fitted on capped training windows. Entirely missing training columns are retained and imputed to zero. Non-tree models also use a StandardScaler fitted on capped training windows. No evaluated family or person enters supervised fitting, imputation, standard scaling, early stopping or parameter choice.', '',
        'All random seeds are zero. The training cap is 2,000 windows per dataset and class, sampled without replacement. SVC and KNN additionally have a total cap of 20,000, allocated proportionally across dataset/class cells with at least one window in every cell. Each training dataset has total sample-weight mass one, with 0.5 per class, recomputed after caps without further normalization. LDA and KNN lack sample_weight and use a fixed-seed weight-proportional resample of the capped training size. This installed MLP supports sample_weight and uses it directly. Its internal validation split is drawn only from the training persons’ windows.', '',
        'The fixed estimators are LR L2 C=1 and max_iter=2000. LDA uses lsqr with automatic shrinkage. GaussianNB uses its defaults. KNN uses k=50 and distance weights. LinearSVC uses C=0.1 and max_iter=2000. RBF SVC uses C=1 and gamma=scale. The decision tree has depth 8 and minimum leaf size 50. RF and ExtraTrees use 300 trees, minimum leaf size 10 and sqrt features. AdaBoost uses 200 estimators and learning rate 0.5. HGB uses the exact iteration 10 recipe, including early_stopping=False and unnormalized dataset weights. MLP has layers (64, 32), alpha=0.001, early_stopping=True and max_iter=300. Full estimator parameters and individual fit warnings are recorded in ml.json.', '',
        'Model classification uses probability >=0.5 or decision score >=0. The index retains its fixed score in all regimes. Only its secondary classification threshold is learned by maximizing pooled balanced accuracy on the common LR-cap training windows, using finite training index scores and the first maximizing ROC threshold. A no-two-class training-index case uses the fixed threshold zero and is recorded. Donor index scores are expressed in the target family’s rest scale by correcting paper_numbers.components for the donor frame. R2 index thresholds use only training persons. Thus index AUROC is exactly identical between R1 and R2, while its thresholded secondary metrics can differ.', '',
        'Intervals use stats_ci.hier_boot with 2,000 draws and seed zero. The persons interval fixes datasets and resamples complete persons. The family interval additionally resamples families as blocks. A model is better than I only when the family interval for model minus I lies above zero. I is better only when it lies below zero. Otherwise the table reports no clear difference. Dataset wins are point comparisons without significance testing. Intervals condition on fitted models and have no multiple-comparison correction. Transfer-gap intervals use paired R2 minus R1 unit AUROCs on identical windows.', '',
        'The analysis reuses iter10_ceiling.features, values, unit_scores, HGB_PARAMS and JSON handling, xeval data assembly and donor rules, paper_numbers.scores and components, and stats_ci.hier_boot. Source window reads occur only through xeval. The run uses at most three single-threaded analysis workers and one coordinating process. Each estimator has n_jobs=1 where applicable. No packages were installed.', '',
        'Exported score files are `runs/tmp/iter12_ml/scores_W<W>_<regime>.parquet`. They contain the eight requested window keys, participant and construct for grouping, the binary label, all raw scores, model classifications, the learned index classification, evaluation fold, joint_mask and paired_unit. Unmasked score rows are retained so the neural-network worker can form a later common mask. The joint_mask column identifies the current comparison windows. Score names encode frame, feature set and estimator.', '',
        'Assembly rereads source windows through xeval and checks every exported key, participant, label and baseline score. It reproduces sampled R1 and R3 scores from saved fitted models and freshly reconstructed feature rows. It verifies caps, donor family exclusions, recreated participant splits, classification thresholds, unique window keys, finite model scores, per-unit bounds, fold-averaged metric equality, exact index equality between R1 and R2 and Parquet readback. Index dataset AUROCs are also checked against iteration 10. Separate unit score files support reconstruction of bootstrap summaries. Source-frame and score SHA256 hashes and package versions are in ml.json.', '',
        f'Recorded unique-fit warnings: {warn_count}. Warnings describe completed fits and are retained without selecting replacement models.', '', '### Reading', '']
    for W in ('30', '60'):
        for con in ('stress', 'load'):
            w = result['windows'][W]
            s = w['regimes']['R1']['summary'][con]
            personal = [k for k in s['means'] if k.startswith('PERSONAL_')]
            best = max(personal, key=lambda k:s['means'][k])
            d = s['differences'][best]
            gap = w['transfer_gap']['summary'][con]['means'][best]
            within = w['regimes']['R2']['summary'][con]
            best_within = max(personal, key=lambda k:within['means'][k])
            dw = within['differences'][best_within]
            text += [f"At {W} s for {con}, the highest observed PERSONAL transfer model is {best} at {fmt(s['means'][best])}, versus I at {fmt(s['means']['I'])}. Model minus I is {d['difference']:+.4f}, with family-resampled 95% CI {ci(d['families_and_persons'])}, giving {d['reading']}. The highest observed PERSONAL within-dataset model is {best_within} at {fmt(within['means'][best_within])}, with model minus I {dw['difference']:+.4f} and family CI {ci(dw['families_and_persons'])}, giving {dw['reading']}. For the transfer-selected model, R2 minus R1 is {gap:+.4f}.", '']
    text += ['The highest observed model is selected here only to describe this fixed suite. The per-model interval rule governs conclusions. A positive transfer gap shows better discrimination when training on other persons of the evaluated dataset. It does not measure a change in I, whose score and AUROC require no supervised training. R3 estimates depend on the opposite construct’s training labels. Dataset composition, finite calibration coverage and the fixed weight scale limit generalization beyond this benchmark.', '', 'DONE']
    return '\n'.join(text) + '\n'


def assemble():
    import importlib.metadata
    result = {'iteration': '12A', 'tag': P.TAG, 'windows': {str(W): assemble_window(W) for W in WS}}
    source_paths = ['scripts/iter12_ml.py', 'scripts/iter10_ceiling.py', 'scripts/paper_numbers.py', 'scripts/xeval.py', 'scripts/stats_ci.py', 'scripts/rest_scale.py', 'src/cardiac_index/metrics.py', 'configs/benchmark/conditions.yaml']
    result['provenance'] = {'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'pyarrow')}, 'source_sha256': {p: hashlib.sha256((P.REPO / p).read_bytes()).hexdigest() for p in source_paths}, 'source_frame_sha256': {key: value for w in result['windows'].values() for key, value in w['source_frame_sha256'].items()}, 'score_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SCRATCH.glob('scores_*.parquet'))}}
    result['method'] = {'seed': 0, 'bootstrap_replicates': 2000, 'bootstrap_seed': 0, 'training_cap_per_dataset_class': 2000, 'SVC_KNN_total_cap': 20000, 'feature_sets': {'HRV': list(HRV), 'ALL': result['windows']['30']['features']}, 'joint_mask_across_regimes': True, 'baseline': BASE, 'primary_frame': 'PERSONAL', 'training_dataset_mass': 1., 'training_class_mass': .5, 'score_keys': KEYS}
    OUT.mkdir(parents=True, exist_ok=True)
    C.write_json(OUT / 'ml.json', result)
    saved = json.loads((OUT / 'ml.json').read_text())
    rendered = report(saved)
    assert rendered.splitlines()[-1] == 'DONE'
    (OUT / 'ML.md').write_text(rendered)
    assert (OUT / 'ML.md').read_text() == report(json.loads((OUT / 'ml.json').read_text()))
    print('Report and JSON written and checked. DONE', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--windows', nargs='+', type=int, choices=WS, default=list(WS))
    ap.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    ap.add_argument('--assemble', action='store_true')
    a = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if a.assemble:
        assemble()
    else:
        if a.workers == 1:
            for W in a.windows:
                run_window(W)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                list(pool.map(run_window, a.windows))
        if set(a.windows) == set(WS):
            assemble()

if __name__ == '__main__':
    main()
