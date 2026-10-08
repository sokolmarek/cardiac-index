"""Audit correction. New outputs only. Run --stage all with project .venv.
Stages are gated A (regression, corrected fits), C (paper and ceiling), B (nested tuning).
Five single-threaded ProcessPoolExecutor workers plus one coordinator at most.
"""
from __future__ import annotations
import os
import sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['TMPDIR'] = 'runs/tmp'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import copy
import hashlib
import inspect
import functools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
import iter12_ml as L
import iter12_nn as N
C, P, X, SC = L.C, L.P, L.X, L.SC
ROOT = Path(os.environ['TMPDIR']) / 'iter12_fix'
OUT = P.REPO / 'reports/benchmark/iter12'
KEYS = L.KEYS
UNITKEY = ['corpus', 'construct', 'unit', 'participant', 'channel']
CHANGED = {'LR', 'LinearSVC', 'SVC', 'HGB', 'MLP'}
VERSION = '12C-fix-v1'
_DATA = {}

def write(path, value):
    C.write_json(path, value)

def meanone(w):
    return w * (len(w) / w.sum())

def data_for(W):
    if W not in _DATA:
        _DATA.clear()
        _DATA[W] = L.WindowData(W)
    return _DATA[W]

def split_mlp(train):
    d = pd.concat(train.values(), ignore_index=True)
    lab = N.groups(d)
    unique = np.array(sorted(lab.unique()))
    assert len(unique) >= 2
    rng = np.random.default_rng(0)
    # Same family-prefixed person grouping and two-class safeguard as 12B.
    for attempt in range(100):
        val = set(rng.permutation(unique)[:max(1, int(np.ceil(.1*len(unique))))])
        m = lab.isin(val)
        tr, va = d.loc[~m], d.loc[m]
        if tr.groupby('corpus').y.nunique().eq(2).all() and va.groupby('corpus').y.nunique().eq(2).all() and va.y.nunique() == 2:
            assert set(N.groups(tr)).isdisjoint(N.groups(va))
            return ({c:g for c,g in tr.groupby('corpus', sort=False)},
                    {c:g for c,g in va.groupby('corpus', sort=False)},
                    dict(validation_persons=len(val), optimisation_persons=len(unique)-len(val), split_attempt=attempt))
    raise AssertionError('No two-class person-grouped 10 percent validation split')

def fitting_rows(train, kind, grouped=True):
    val = None
    extra = {}
    if kind == 'MLP' and grouped:
        train, validation, extra = split_mlp(train)
        val = L.cap_training(validation, kind)
    d, w, counts = L.cap_training(train, kind)
    if kind in ('LDA', 'KNN'):
        ix = np.random.default_rng(0).choice(len(d), len(d), replace=True, p=w/w.sum())
        d = d.iloc[ix].reset_index(drop=True)
    return d, w, counts, val, extra

def fit(train, feats, kind, corrected=True, params=None):
    start = time.monotonic()
    d, w, counts, validation, extra = fitting_rows(train, kind, grouped=corrected)
    origmass = float(w.sum())
    if corrected:
        w = meanone(w)
    a0 = C.values(d, feats)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    a = imputer.fit_transform(a0)
    scaler = None
    if kind not in L.TREE:
        scaler = StandardScaler().fit(a)
        a = scaler.transform(a)
    model = L.estimator(kind)
    if kind == 'SVC':
        model.set_params(cache_size=1000)
    if params:
        model.set_params(**params)
    y = d.y.to_numpy(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if kind == 'MLP' and corrected:
            model = MLPClassifier(hidden_layer_sizes=(64,32), alpha=1e-3,
                                  early_stopping=False, random_state=0, max_iter=300, tol=1e-4)
            vd, vw, vc = validation
            vw = meanone(vw)
            b = scaler.transform(imputer.transform(C.values(vd, feats)))
            rng = np.random.default_rng(0)
            best, stale, history, checkpoint, best_epoch = -np.inf, 0, [], None, 0
            for epoch in range(1,301):
                ix = rng.permutation(len(y))
                model.partial_fit(a[ix], y[ix], classes=np.array([0,1]), sample_weight=w[ix])
                score = accuracy_score(vd.y, model.predict(b), sample_weight=vw)
                stale = 0 if score > best + 1e-4 else stale+1
                if score > best:
                    best = score
                    checkpoint = (copy.deepcopy(model.coefs_), copy.deepcopy(model.intercepts_))
                    best_epoch = epoch
                history.append(float(score))
                if stale >= 10:
                    break
            model.coefs_, model.intercepts_ = checkpoint
            extra.update(epochs=epoch, best_epoch=best_epoch, best_validation_accuracy=float(best),
                         validation_counts=vc, validation_windows=len(vd), validation_weight_sum=float(vw.sum()),
                         validation_accuracy=history, person_overlap=False, preprocessing_optimisation_only=True)
        else:
            weighted = 'sample_weight' in inspect.signature(model.fit).parameters
            model.fit(a, y, **({'sample_weight':w} if weighted else {}))
    diag = dict(kind=kind, windows=len(y), counts=counts, training_datasets=list(counts),
                original_weight_sum=origmass, weight_sum=float(w.sum()), mean_one=corrected,
                n_iter=np.asarray(model.n_iter_).tolist() if hasattr(model,'n_iter_') else None,
                parameters=model.get_params(), fit_seconds=time.monotonic()-start,
                warnings=[str(t.message) for t in caught], **extra)
    return (imputer, scaler, model), diag, d

def index_threshold(d, W, held):
    # Key merge works for RAW and PERSONAL rows and preserves resampled duplicate rows.
    # N.training_index requires unique keys. Evaluate unique rows then reindex duplicates.
    unique = d.drop_duplicates(KEYS).reset_index(drop=True)
    score = N.training_index(unique, W, held)
    lookup = unique[KEYS].copy().assign(training_I=score)
    aligned = d[KEYS].merge(lookup, on=KEYS, how='left', validate='many_to_one').training_I.to_numpy()
    return L.best_threshold(d.y, aligned)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:24]

def run_A_group(task):
    W, regime, helds = task
    data = data_for(W)
    for held in helds:
        path = ROOT / f'A_W{W}_{regime}_{held}.parquet'
        if path.exists() and path.with_suffix('.json').exists():
            continue
        start = time.monotonic()
        original = pd.read_parquet(L.SCRATCH / f'part_W{W}_{regime}_{held}.parquet')
        out = original.copy()
        dt = data.tests[held]
        assert np.array_equal(out[KEYS+['participant','y']].to_numpy(), dt[KEYS+['participant','y']].to_numpy())
        con = X.CONDS[held]['primary'][0]
        targets = {f:X.detection(data.full(held, held, f), con).reset_index(drop=True) for f in ('PERSONAL','RAW')}
        splits = list(GroupKFold(n_splits=min(5,dt.participant.nunique())).split(dt,dt.y,dt.participant)) if regime=='R2' else [(None,np.arange(len(dt)))]
        fits, thresholds = {}, {}
        for name, frame, feature, kind in L.variants(W,regime):
            feats = list(L.HRV) if feature=='HRV' else data.features
            target = targets[frame]
            infos, ths = [], []
            out['threshold_I_'+name] = np.nan
            out['I__pred__'+name] = False
            for fold,(tr,te) in enumerate(splits):
                train = {held:target.iloc[tr]} if regime=='R2' else data.training(held,regime,frame)
                if regime=='R2':
                    assert set(N.groups(pd.concat(train.values()))).isdisjoint(set(N.groups(target.iloc[te])))
                else:
                    assert all(X.donor(c,held) for c in train)
                if kind in CHANGED:
                    cache = ROOT / ('A_model_'+digest([VERSION,W,regime,X.family(held),con,name,fold if regime=='R2' else None,held if regime=='R2' else None])+'.joblib')
                    if cache.exists():
                        bundle, fd, th, td = joblib.load(cache)
                    else:
                        bundle, fd, rows = fit(train,feats,kind)
                        th, td = index_threshold(rows,W,held)
                        joblib.dump((bundle,fd,th,td),cache)
                    out.loc[te,name], out.loc[te,name+'__pred'] = L.predict(bundle,target.iloc[te],feats)
                    infos.append(dict(fold=fold, **fd))
                else:
                    rows, _, _, _, _ = fitting_rows(train,kind)
                    th, td = index_threshold(rows,W,held)
                out.loc[te,'threshold_I_'+name] = th
                out.loc[te,'I__pred__'+name] = data.base[held]['I'][te] >= th
                ths.append(dict(fold=fold,threshold=th,**td))
            if infos:
                fits[name] = infos
            thresholds[name] = ths
        assert np.isfinite(out[[v[0] for v in L.variants(W,regime)]]).all().all()
        out.to_parquet(path,index=False)
        write(path.with_suffix('.json'),dict(W=W,regime=regime,corpus=held,fits=fits,thresholds=thresholds,elapsed_seconds=time.monotonic()-start))
        print(f'A W{W} {regime} {held} complete {time.monotonic()-start:.1f}s',flush=True)
    return str(task)

def hrvx_fit(train,test,feats,W,frame,kind,corrected):
    start = time.monotonic()
    train = N.capped(train.reset_index(drop=True))
    a,_,b,_ = N.tabular_arrays(train,None,test,feats,W,frame,hrvx=True)
    w = N.weights(train)
    if corrected:
        w = meanone(w)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if kind=='LR':
            model = make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=1,max_iter=2000))
            model.fit(a,train.y,logisticregression__sample_weight=w)
            final = model[-1]
        else:
            model = HistGradientBoostingClassifier(**C.HGB_PARAMS)
            model.fit(a,train.y,sample_weight=w)
            final = model
        score = model.predict_proba(b)[:,1]
    return score, dict(kind=kind,windows=len(train),weight_sum=float(w.sum()),mean_one=corrected,
                       n_iter=np.asarray(final.n_iter_).tolist(),fit_seconds=time.monotonic()-start,
                       warnings=[str(t.message) for t in caught])

def run_hrvx(task):
    W, regime = task
    d, feats = N.load(W)
    for jobid,train,test,frame in N.jobs(d,regime):
        for kind in ('LR','HGB'):
            path = ROOT / f'A_HRVX_W{W}_{regime}_{jobid}_{kind}.parquet'
            if path.exists() and path.with_suffix('.json').exists():
                continue
            score, diag = hrvx_fit(train,test,feats,W,frame,kind,True)
            name = 'HRVX_'+kind
            # Original HRVX thresholds already match unchanged capped fitting rows.
            old = pd.read_parquet(N.checkpoint(W,regime,jobid,name).with_suffix('.parquet'))
            out = test[KEYS].copy()
            assert np.array_equal(old[KEYS].to_numpy(),out.to_numpy())
            out[name] = score
            out['threshold_I_'+name] = old['threshold_I_'+name].to_numpy()
            out.to_parquet(path,index=False)
            write(path.with_suffix('.json'),dict(W=W,regime=regime,job=jobid,**diag))
            print(f'A HRVX W{W} {regime} {jobid} {kind} {diag["fit_seconds"]:.1f}s',flush=True)
    return str(task)

def regression():
    path = ROOT / 'regression.json'
    if path.exists():
        assert json.loads(path.read_text())['passed']
        return
    W, regime = 30,'R1'
    data = data_for(W)
    held = next(c for c in data.tests if X.CONDS[c]['primary'][0]=='stress')
    train = data.training(held,regime,'PERSONAL')
    target = X.detection(data.full(held,held,'PERSONAL'),'stress').reset_index(drop=True)
    original = pd.read_parquet(L.SCRATCH / f'part_W{W}_{regime}_{held}.parquet')
    checks = []
    for kind in ('LR','HGB','SVC'):
        name = 'PERSONAL_ALL_'+kind
        bundle,diag,_ = fit(train,data.features,kind,False)
        score,pred = L.predict(bundle,target,data.features)
        error = float(np.max(np.abs(score-original[name])))
        assert np.array_equal(score,original[name].to_numpy()), (kind,error)
        assert np.array_equal(pred,original[name+'__pred'])
        checks.append(dict(source='12A',W=W,regime=regime,corpus=held,model=name,rows=len(score),maximum_absolute_error=error,exact=True,diagnostics=diag))
    d,feats = N.load(W)
    jobid,train,test,frame = next(N.jobs(d,regime))
    for kind in ('LR','HGB'):
        name = 'HRVX_'+kind
        score,diag = hrvx_fit(train,test,feats,W,frame,kind,False)
        original = pd.read_parquet(N.checkpoint(W,regime,jobid,name).with_suffix('.parquet'))
        assert np.array_equal(original[KEYS].to_numpy(),test[KEYS].to_numpy())
        error = float(np.max(np.abs(score-original[name])))
        assert np.array_equal(score,original[name].to_numpy()), (name,error)
        checks.append(dict(source='12B',W=W,regime=regime,job=jobid,model=name,rows=len(score),maximum_absolute_error=error,exact=True,diagnostics=diag))
    write(path,dict(passed=True,checks=checks))
    print('Weight-off regression PASS: exact 12A LR/HGB/SVC and 12B HRVX LR/HGB scores',flush=True)

def pool(function,tasks,workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pending = {ex.submit(function,t):t for t in tasks}
        for f in as_completed(pending):
            f.result()


def stage_A(workers):
    regression()
    tasks=[]
    for W in L.WS:
        data=data_for(W)
        for regime in ('R1','R2','R3'):
            if regime=='R2':
                groups=[(c,) for c in data.tests]
            else:
                gg={}
                for c in data.tests:
                    gg.setdefault((X.family(c),X.CONDS[c]['primary'][0]),[]).append(c)
                groups=list(gg.values())
            tasks.extend((W,regime,tuple(cs)) for cs in groups)
    _DATA.clear()
    pool(run_A_group,tasks,workers)
    pool(run_hrvx,[(W,r) for W in (30,60) for r in ('R1','R2')],workers)
    from iter12_fix_report import assemble_A_B
    write(ROOT/'A_summary.json',assemble_A_B(include_tuned=False))
    write(ROOT/'A_done.json',dict(completed=True,time=time.time(),comparisons_complete=True))


def legacy_fit(train,target,feats,kind,corrected):
    start=time.monotonic()
    xs,ys,ws=[],[],[]
    for d in train.values():
        y=d.y.to_numpy()
        assert len(np.unique(y))==2
        xs.append(C.logistic_design(d,feats) if kind=='LR' else C.values(d,feats))
        ys.append(y)
        ws.append(np.where(y==1,.5/y.sum(),.5/(1-y).sum()))
    w=np.concatenate(ws)
    if corrected:
        w=meanone(w)
    model=LogisticRegression(C=.1,max_iter=2000) if kind=='LR' else HistGradientBoostingClassifier(**C.HGB_PARAMS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(np.concatenate(xs),np.concatenate(ys),sample_weight=w)
    xx=C.logistic_design(target,feats) if kind=='LR' else C.values(target,feats)
    score=model.decision_function(xx) if kind=='LR' else model.predict_proba(xx)[:,1]
    return score,dict(kind=kind,windows=len(w),weight_sum=float(w.sum()),mean_one=corrected,fit_seconds=time.monotonic()-start,
                      n_iter=np.asarray(model.n_iter_).tolist(),warnings=[str(t.message) for t in caught]), model

def run_C_group(task):
    W,helds=task
    data=data_for(W)
    old=json.loads((C.SCRATCH/f'W{W}.json').read_text())
    for held in helds:
        path=ROOT/f'C_W{W}_{held}.parquet'
        if path.exists() and path.with_suffix('.json').exists():
            continue
        dt=data.tests[held]
        con=X.CONDS[held]['primary'][0]
        donors=[c for c in data.tests if X.donor(c,held)]
        zz={c:X.load_z(P.TAG,W,c,frame=held) for c in donors}
        primary={c:X.detection(z,X.CONDS[c]['primary'][0]).reset_index(drop=True) for c,z in zz.items()}
        construct={c:X.detection(z,con).reset_index(drop=True) for c,z in zz.items() if X.detection(z,con).y.nunique()==2}
        pooled={c:C.pooled_detection(z) for c,z in zz.items()}
        rawconstruct={c:X.detection(data.raw[c],con).reset_index(drop=True) for c in construct}
        rawpooled={c:C.pooled_detection(data.raw[c]) for c in donors}
        rawdt=X.detection(data.raw[held],con).reset_index(drop=True)
        out=dt[KEYS+['participant','y']].copy().assign(construct=con)
        for k,v in data.base[held].items():
            out[k]=v
        specs=[(name,tr,tar,data.features,kind) for name,tr,tar,kind in (
            ('LR_all_construct',construct,dt,'LR'),('HGB_all_construct',rawconstruct,rawdt,'HGB'),
            ('LR_all_pooled',pooled,dt,'LR'),('HGB_all_pooled',rawpooled,rawdt,'HGB'))]
        if W in (30,60):
            specs += [('learned_'+fam,primary,dt,[f for f in feats if f in dt], 'LR') for fam,feats in C.FAMILIES.items()]
        diags={}
        for name,tr,tar,feats,kind in specs:
            for corrected in (False,True):
                label=name if corrected else 'original__'+name
                cache=ROOT/('C_model_'+digest([VERSION,W,X.family(held),con if name.endswith('construct') else 'pooled',name,corrected])+'.joblib')
                if cache.exists():
                    model,diag=joblib.load(cache)
                    xx=C.logistic_design(tar,feats) if kind=='LR' else C.values(tar,feats)
                    score=model.decision_function(xx) if kind=='LR' else model.predict_proba(xx)[:,1]
                else:
                    # Fit-predict wrapper keeps original design and row ordering exactly.
                    score,diag,model=legacy_fit(tr,tar,feats,kind,corrected)
                    joblib.dump((model,diag),cache)
                out[label]=score
                diags[label]=diag
        # Exact original ceiling mask, including original learned columns at 30/60.
        oldcols=L.BASE+C.LEARNERS+(['original__learned_index','original__learned_hrv'] if W in (30,60) else [])
        oldsc={n:out['original__'+n].to_numpy() if n in C.LEARNERS else out[n].to_numpy() for n in oldcols}
        ceilingmask=P.joint_mask(oldsc) & np.isfinite(out.I)
        out['ceiling_mask']=ceilingmask
        checks=[]
        us=C.unit_scores(dt,{n:np.where(ceilingmask,out[n] if n=='I' else out['original__'+n],np.nan) for n in ['I']+C.LEARNERS})
        stored=pd.DataFrame(old['units'])
        stored=stored[stored.corpus==held]
        if len(stored):
            merged=us.merge(stored,on=['unit','participant','channel'],suffixes=('_new','_stored'),validate='one_to_one')
            for n in ['I']+C.LEARNERS:
                err=float(np.max(np.abs(merged[n+'_new']-merged[n+'_stored'])))
                assert err < 1e-12,(W,held,n,err)
                checks.append(dict(model=n,maximum_absolute_unit_auc_error=err,passed=True))
        if W in (30,60):
            s4mask=P.joint_mask({n:out[n] if n=='I' else out['original__'+n] for n in ('I','learned_index','learned_hrv')}) & np.isfinite(out.I)
            out['s4_mask']=s4mask
        out.to_parquet(path,index=False)
        write(path.with_suffix('.json'),dict(W=W,corpus=held,fits=diags,ceiling_reproduction=checks))
        print(f'C W{W} {held} reproduced and corrected',flush=True)
    return str(task)

def stage_C(workers):
    assert (ROOT/'A_done.json').exists()
    tasks=[]
    for W in L.WS:
        data=data_for(W)
        gg={}
        for c in data.tests:
            gg.setdefault(X.family(c),[]).append(c)
        tasks.extend((W,tuple(cs)) for cs in gg.values())
    _DATA.clear()
    pool(run_C_group,tasks,workers)
    from iter12_fix_report import assemble_C
    checks=assemble_C()
    write(ROOT/'C_done.json',dict(completed=True,time=time.time(),reproduction=checks['reproduction']))


@functools.lru_cache(maxsize=2)
def inner_masks(W):
    frame=pd.read_parquet(L.SCRATCH/f"scores_W{W}_R1.parquet",columns=KEYS+["joint_mask"])
    return {c:d for c,d in frame.groupby("corpus",sort=False)}

def grid(kind):
    if kind=='LR':
        return [dict(C=v) for v in (.001,.01,.1,1,10)]
    if kind=='HGB':
        return [dict(max_leaf_nodes=l,max_iter=i) for l in (7,15,31) for i in (100,300)]
    return [dict(min_samples_leaf=l,max_features=f) for l in (50,10,1) for f in ('sqrt',.33)]

def run_B_group(task):
    W,helds=task
    data=data_for(W)
    representative=helds[0]
    con=X.CONDS[representative]['primary'][0]
    for feature in ('HRV','ALL'):
        feats=list(L.HRV) if feature=='HRV' else data.features
        train=data.training(representative,'R1','PERSONAL')
        families=sorted({X.family(c) for c in train})
        assert len(families)>=2
        for kind in ('LR','HGB','RF'):
            name=f'TUNED_PERSONAL_{feature}_{kind}'
            cache=ROOT/('B_model_'+digest([VERSION,W,X.family(representative),con,name])+'.joblib')
            if cache.exists():
                bundle,diag,th,td=joblib.load(cache)
            else:
                choices=[]
                for setting in grid(kind):
                    per_dataset=[]
                    fits=[]
                    for family in families:
                        inner={c:d for c,d in train.items() if X.family(c)!=family}
                        validation={c:d for c,d in train.items() if X.family(c)==family}
                        assert all(X.family(c)!=family for c in inner)
                        innerkey=digest([VERSION,W,X.family(representative),con,feature,kind,setting,family])
                        innerpath=ROOT/f'B_inner_{innerkey}.json'
                        if innerpath.exists():
                            result=json.loads(innerpath.read_text())
                        else:
                            bb,fd,_=fit(inner,feats,kind,True,setting)
                            scores=[]
                            for c,dt in validation.items():
                                pred,_=L.predict(bb,dt,feats)
                                # Training-only nested selection uses the paper's outer metric.
                                mask=dt[KEYS].merge(inner_masks(W)[c],on=KEYS,validate='one_to_one').joint_mask.to_numpy(bool)
                                auc=P.fold_avg_auc(dt,np.where(mask,pred,np.nan))
                                assert np.isfinite(auc),(W,c,kind,'undefined inner metric')
                                scores.append(dict(corpus=c,auroc=float(auc)))
                            result=dict(validation_family=family,per_dataset=scores,fit=fd)
                            write(innerpath,result)
                        per_dataset.extend(result['per_dataset'])
                        fits.append(result['fit'])
                    value=float(np.mean([r['auroc'] for r in per_dataset]))
                    choices.append(dict(parameters=setting,mean_dataset_auroc=value,per_dataset=per_dataset,inner_fits=fits))
                    print(f'B W{W} {X.family(representative)} {feature} {kind} {setting} inner={value:.5f}',flush=True)
                # Ordered strongest regularisation first. sqrt before .33 is the fixed RF secondary tie rule.
                selected=max(range(len(choices)),key=lambda j:choices[j]['mean_dataset_auroc'])
                bundle,fd,rows=fit(train,feats,kind,True,choices[selected]['parameters'])
                th,td=index_threshold(rows,W,representative)
                diag=dict(outer_fit=fd,chosen=choices[selected]['parameters'],inner_choices=choices,
                          training_families=families,inner_PERSONAL_constants='fixed outer evaluated-family frame',
                          outer_frame_family=X.family(representative),selection_equal_weight_over_left_out_datasets=True)
                joblib.dump((bundle,diag,th,td),cache)
            for held in helds:
                path=ROOT/f'B_W{W}_{held}_{feature}_{kind}.parquet'
                if path.exists() and path.with_suffix('.json').exists():
                    continue
                dt=X.detection(data.full(held,held,'PERSONAL'),con).reset_index(drop=True)
                score,pred=L.predict(bundle,dt,feats)
                out=dt[KEYS].copy()
                out[name]=score
                out[name+'__pred']=pred
                out['threshold_I_'+name]=th
                out.to_parquet(path,index=False)
                write(path.with_suffix('.json'),dict(W=W,corpus=held,model=name,**diag,threshold=th,threshold_diagnostics=td))
    return str(task)

def stage_B(workers):
    assert (ROOT/'A_done.json').exists() and (ROOT/'C_done.json').exists()
    tasks=[]
    for W in (30,60):
        data=data_for(W)
        gg={}
        for c in data.tests:
            gg.setdefault((X.family(c),X.CONDS[c]['primary'][0]),[]).append(c)
        tasks.extend((W,tuple(cs)) for cs in gg.values())
    _DATA.clear()
    pool(run_B_group,tasks,workers)
    write(ROOT/'B_done.json',dict(completed=True,time=time.time()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=('regression','A','C','B','assemble','all'),default='all')
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    assert 1<=args.workers<=5
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.stage=='regression':
        regression()
    if args.stage in ('A','all'):
        stage_A(args.workers)
    if args.stage in ('C','all'):
        stage_C(args.workers)
    if args.stage in ('B','all'):
        stage_B(args.workers)
    if args.stage in ('assemble','all'):
        from iter12_fix_report import assemble
        assemble()

if __name__=='__main__':
    main()
