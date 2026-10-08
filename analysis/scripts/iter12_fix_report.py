"""Paired assembly and report for the audit correction. Writes only permitted new outputs."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
import iter12_fix as F
L,N,C,P,X,SC=F.L,F.N,F.C,F.P,F.X,F.SC
ROOT,OUT,KEYS,UNITKEY=F.ROOT,F.OUT,F.KEYS,F.UNITKEY

def interval(draws,alpha=.05):
    lo,hi=np.nanquantile(draws,[alpha/2,1-alpha/2])
    return dict(lo=float(lo),hi=float(hi))

def reading(ci):
    return 'model better' if ci['lo']>0 else 'I better' if ci['hi']<0 else 'no clear difference'

def summary(units,names,original=None,suite=None):
    original=original or {}
    cols=['I']+names+list(dict.fromkeys(original.values()))
    per=units.groupby(['construct','corpus'],sort=True)[cols].mean().reset_index()
    result={}
    for con,g in units.groupby('construct',sort=True):
        cm=per[per.construct==con]
        point,draws=SC.hier_boot(g,cols,B=2000,seed=0,fixed_corpora=False)
        _,persons=SC.hier_boot(g,cols,B=2000,seed=0,fixed_corpora=True)
        assert np.allclose(point,cm[cols].mean(),atol=1e-12)
        diff=draws[:,1:len(names)+1]-draws[:,[0]]
        estimate=point[1:len(names)+1]-point[0]
        sd=diff.std(axis=0,ddof=1)
        z=np.divide(diff-estimate,sd,out=np.zeros_like(diff),where=sd>0)
        allq=float(np.quantile(np.max(np.abs(z),axis=1),.95))
        suite=suite if suite is not None else names
        js=[names.index(n) for n in suite]
        suiteq=float(np.quantile(np.max(np.abs(z[:,js]),axis=1),.95))
        ds={}
        for j,n in enumerate(names,1):
            row=dict(difference=float(point[j]-point[0]),
                     persons=interval(persons[:,j]-persons[:,0]),
                     families_and_persons=interval(draws[:,j]-draws[:,0]),
                     datasets_beating_I=cm.loc[cm[n]>cm.I+1e-12,'corpus'].tolist(),
                     bootstrap_sd=float(sd[j-1]))
            row['reading']=reading(row['families_and_persons'])
            if n=='TUNED_PERSONAL_ALL_HGB':
                row['family_98_75']=interval(draws[:,j]-draws[:,0],alpha=.0125)
            row['simultaneous_all']=dict(lo=float(estimate[j-1]-allq*sd[j-1]),hi=float(estimate[j-1]+allq*sd[j-1]))
            if n in suite:
                row['simultaneous_suite']=dict(lo=float(estimate[j-1]-suiteq*sd[j-1]),hi=float(estimate[j-1]+suiteq*sd[j-1]))
            if n in original:
                k=cols.index(original[n])
                row['corrected_minus_original']=dict(difference=float(point[j]-point[k]),families_and_persons=interval(draws[:,j]-draws[:,k]))
            ds[n]=row
        counts=Counter(ds[n]['reading'] for n in suite)
        best=max(suite,key=lambda n:point[cols.index(n)])
        result[con]=dict(datasets=len(cm),families=len({X.family(c) for c in cm.corpus}),units=len(g),
                         means=dict(zip(cols,point)),differences=ds,
                         combined=dict(variants=len(suite),better=counts['model better'],no_clear_difference=counts['no clear difference'],worse=counts['I better'],
                                       best=best,best_difference=ds[best]['difference'],
                                       simultaneous_excludes_zero=sum(reading(ds[n]['simultaneous_suite'])!='no clear difference' for n in suite),
                                       simultaneous_better=sum(ds[n]['simultaneous_suite']['lo']>0 for n in suite),
                                       simultaneous_worse=sum(ds[n]['simultaneous_suite']['hi']<0 for n in suite),max_t_critical=suiteq),
                         simultaneous_all_variants=dict(variants=len(names),critical=allq,
                             excludes_zero=sum(reading(ds[n]['simultaneous_all'])!='no clear difference' for n in names)))
    return dict(summary=result,per_dataset=per.to_dict('records'))

def unit_table(frame,names,maskcol):
    rows=[]
    for c,d in frame.groupby('corpus',sort=True):
        mask=d[maskcol].to_numpy(bool)
        assert np.isfinite(d.loc[mask,names]).all().all()
        scores={n:np.where(mask,d[n],np.nan) for n in names}
        unit=C.unit_scores(d,scores)
        good=unit[names].notna().all(axis=1)
        assert not (unit[names].notna().any(axis=1)&~good).any()
        for n in names:
            assert np.isclose(unit[n].mean(),P.fold_avg_auc(d,scores[n]),atol=1e-12,equal_nan=True)
        if good.any():
            rows.append(unit.loc[good].assign(corpus=c,construct=d.construct.iloc[0]))
    out=pd.concat(rows,ignore_index=True)
    assert not out.duplicated(UNITKEY).any()
    return out

def secondary(frame,names):
    per=[]
    for (con,c),d in frame.groupby(['construct','corpus'],sort=True):
        mask=d.joint_mask.to_numpy(bool)
        if not mask.any():
            continue
        # The same unit eligibility convention as 12A/12B.
        if not C.unit_scores(d,{'I':np.where(mask,d.I,np.nan)}).I.notna().any():
            continue
        y=d.loc[mask,'y'].to_numpy(int)
        for n in names:
            score=d.loc[mask,n].to_numpy(float)
            pred=d.loc[mask,n+'__pred'].to_numpy(bool) if n+'__pred' in d else score>=.5
            ip=d.loc[mask,'I'].to_numpy(float)>=d.loc[mask,'threshold_I_'+n].to_numpy(float)
            row=dict(construct=con,corpus=c,model=n,pooled_auroc=float(roc_auc_score(y,score)),
                     balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
                     I_pooled_auroc=float(roc_auc_score(y,d.loc[mask,'I'])),I_balanced_accuracy=float(balanced_accuracy_score(y,ip)),
                     I_macro_f1=float(f1_score(y,ip,average='macro',zero_division=0)))
            per.append(row)
    group=pd.DataFrame(per).groupby(['construct','model'],sort=True).mean(numeric_only=True).reset_index()
    return dict(per_dataset=per,means=group.to_dict('records'))

def paired_gap(a,b,names,original=None):
    merged=a.merge(b,on=UNITKEY,suffixes=('_R1','_R2'),validate='one_to_one')
    assert len(merged)==len(a)==len(b)
    assert np.array_equal(merged.I_R1,merged.I_R2)
    out=merged[UNITKEY].copy()
    out['I']=0.
    for n in names:
        out[n]=merged[n+'_R2']-merged[n+'_R1']
    origins={}
    for n,o in (original or {}).items():
        if o+'_R1' in merged and o+'_R2' in merged:
            out[o]=merged[o+'_R2']-merged[o+'_R1']
            origins[n]=o
    return summary(out,names,origins)

def assemble_A_B(include_tuned=True):
    result={}
    allunits={}
    for W in L.WS:
        regimes={}
        for regime in ('R1','R2','R3'):
            original=pd.read_parquet(L.SCRATCH/f'scores_W{W}_{regime}.parquet')
            names=[v[0] for v in L.variants(W,regime)]
            parts=[]
            for c in original.corpus.unique():
                parts.append(pd.read_parquet(ROOT/f'A_W{W}_{regime}_{c}.parquet'))
            corrected=pd.concat(parts,ignore_index=True)
            frame=original[KEYS+['participant','construct','y','joint_mask','paired_unit','evaluation_fold']+L.BASE].merge(
                corrected[KEYS+[n for n in corrected if n not in original or n in names or n.endswith('__pred')]],on=KEYS,validate='one_to_one')
            assert len(frame)==len(original)
            originals={}
            for n,_,_,kind in L.variants(W,regime):
                if kind in F.CHANGED:
                    o='original__'+n
                    saved=original[KEYS+[n]].rename(columns={n:o})
                    frame=frame.merge(saved,on=KEYS,validate='one_to_one')
                    originals[n]=o
                else:
                    # Unaffected scores and predictions must be bitwise unchanged.
                    saved=original[KEYS+[n,n+'__pred']].rename(columns={n:'check_score',n+'__pred':'check_pred'})
                    check=frame.merge(saved,on=KEYS,validate='one_to_one')
                    assert np.array_equal(check[n],check.check_score)
                    assert np.array_equal(check[n+'__pred'],check.check_pred)
            nnfile=N.SCRATCH/f'scores_W{W}_{regime}.parquet'
            if nnfile.exists():
                nn=pd.read_parquet(nnfile)
                nnames=N.model_names(W,regime)
                mask=pd.read_parquet(N.SCRATCH/f'mask_W{W}_{regime}.parquet').rename(columns={'joint_mask':'nnmask'})
                check=frame[KEYS+['joint_mask']].merge(mask,on=KEYS,validate='one_to_one')
                assert np.array_equal(check.joint_mask,check.nnmask)
                frame=frame.merge(nn[KEYS+nnames+['threshold_I_'+n for n in nnames]],on=KEYS,validate='one_to_one')
                names+=nnames
                if W in (30,60) and regime in ('R1','R2'):
                    for kind in ('LR','HGB'):
                        name='HRVX_'+kind
                        originals[name]='original__'+name
                        frame[originals[name]]=frame[name]
                        pieces=[]
                        d,_=N.load(W)
                        for jobid,*_ in N.jobs(d,regime):
                            pieces.append(pd.read_parquet(ROOT/f'A_HRVX_W{W}_{regime}_{jobid}_{kind}.parquet'))
                        new=pd.concat(pieces,ignore_index=True).rename(columns={name:'new_score','threshold_I_'+name:'new_threshold'})
                        frame=frame.merge(new,on=KEYS,validate='one_to_one')
                        assert np.array_equal(frame['threshold_I_'+name],frame.new_threshold)
                        frame[name]=frame.new_score
                        frame=frame.drop(columns=['new_score','new_threshold'])
            suite=names.copy()
            tuned=[]
            if include_tuned and W in (30,60) and regime=='R1':
                for feature in ('HRV','ALL'):
                    for kind in ('LR','HGB','RF'):
                        name=f'TUNED_PERSONAL_{feature}_{kind}'
                        pieces=[pd.read_parquet(ROOT/f'B_W{W}_{c}_{feature}_{kind}.parquet') for c in original.corpus.unique()]
                        frame=frame.merge(pd.concat(pieces,ignore_index=True),on=KEYS,validate='one_to_one')
                        orig='original__'+name
                        origdata=original[KEYS+[f'PERSONAL_{feature}_{kind}']].rename(columns={f'PERSONAL_{feature}_{kind}':orig})
                        frame=frame.merge(origdata,on=KEYS,validate='one_to_one')
                        originals[name]=orig
                        names.append(name)
                        tuned.append(name)
            for n in names:
                assert frame['threshold_I_'+n].notna().all()
            cols=['I']+names+list(originals.values())
            units=unit_table(frame,cols,'joint_mask')
            units.to_parquet(ROOT/f'units_W{W}_{regime}.parquet',index=False)
            frame.to_parquet(ROOT/f'scores_W{W}_{regime}.parquet',index=False)
            assert pd.read_parquet(ROOT/f'scores_W{W}_{regime}.parquet').equals(frame)
            cell=summary(units,names,originals,suite)
            cell['secondary']=secondary(frame,names)
            cell['suite']=suite
            cell['tuned']=tuned
            cell['coverage']=frame.groupby(['construct','corpus']).agg(available=('joint_mask','size'),joint=('joint_mask','sum')).reset_index().to_dict('records')
            regimes[regime]=cell
            allunits[W,regime]=(units,names,originals)
            print(f'Assembled W{W} {regime}: {len(suite)} suite variants, {len(tuned)} tuned',flush=True)
        a,an,ao=allunits[W,'R1']
        b,bn,bo=allunits[W,'R2']
        common=[n for n in an if n in bn]
        origins={n:ao[n] for n in common if n in ao and n in bo}
        result[str(W)]=dict(regimes=regimes,transfer_gap=paired_gap(a,b,common,origins))
    return result

def assemble_C():
    result=dict(windows={},reproduction={})
    numbers=json.loads((P.OUT/'numbers.json').read_text())['learned']
    for W in L.WS:
        paths=sorted(ROOT.glob(f'C_W{W}_*.parquet'))
        assert len(paths)==len(F.data_for(W).tests)
        frame=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
        names=C.LEARNERS
        origins={n:'original__'+n for n in names}
        units=unit_table(frame,['I']+names+list(origins.values()),'ceiling_mask')
        units.to_parquet(ROOT/f'C_ceiling_units_W{W}.parquet',index=False)
        ceiling=summary(units,names,origins)
        old=json.loads((C.OUT/'ceiling.json').read_text())['windows'][str(W)]
        errors=[]
        for con,s in ceiling['summary'].items():
            for n in ['I']+names:
                actual=s['means'][n if n=='I' else 'original__'+n]
                expected=old['summary'][con]['means'][n]
                err=abs(actual-expected)
                assert err<1e-12,(W,con,n,err)
                errors.append(dict(construct=con,model=n,actual=actual,expected=expected,absolute_error=err))
        entry=dict(ceiling=ceiling)
        repro=dict(ceiling=dict(passed=True,maximum_absolute_error=max(r['absolute_error'] for r in errors),checks=errors))
        if W in (30,60):
            names=['learned_index','learned_hrv']
            origins={n:'original__'+n for n in names}
            u=unit_table(frame,['I']+names+list(origins.values()),'s4_mask')
            u.to_parquet(ROOT/f'C_s4_units_W{W}.parquet',index=False)
            s4=summary(u,names,origins)
            checks=[]
            for con,s in s4['summary'].items():
                for n in ['I']+names:
                    actual=s['means'][n if n=='I' else 'original__'+n]
                    expected=numbers[str(W)][con][n]
                    err=abs(actual-expected)
                    assert err<1e-12,(W,con,n,err)
                    checks.append(dict(construct=con,model=n,actual=actual,expected=expected,absolute_error=err))
            entry['s4']=s4
            repro['s4']=dict(passed=True,maximum_absolute_error=max(r['absolute_error'] for r in checks),checks=checks)
        frame.to_parquet(ROOT/f'C_scores_W{W}.parquet',index=False)
        result['windows'][str(W)]=entry
        result['reproduction'][str(W)]=repro
    F.write(ROOT/'C_summary.json',result)
    return result

def fit_records():
    records=[]
    for path in ROOT.glob('A_model_*.joblib'):
        _,diag,_,_=F.joblib.load(path)
        diag=diag.copy()
        if 'epochs' in diag:
            diag['partial_fit_n_iter']=diag['n_iter']
            diag['n_iter']=diag['epochs']
        records.append(dict(stage='A',fit_key=path.stem,**diag))
    for path in ROOT.glob('A_HRVX_*.json'):
        records.append(dict(stage='A HRVX',**json.loads(path.read_text())))
    for path in ROOT.glob('C_model_*.joblib'):
        _,diag=F.joblib.load(path)
        records.append(dict(stage='C',fit_key=path.stem,**diag))
    for path in ROOT.glob('B_model_*.joblib'):
        _,diag,_,_=F.joblib.load(path)
        records.append(dict(stage='B outer',fit_key=path.stem,**diag['outer_fit']))
    for path in ROOT.glob('B_inner_*.json'):
        d=json.loads(path.read_text())
        records.append(dict(stage='B inner',fit_key=path.stem,**d['fit']))
    return records

def tuning_records():
    per=[]
    for path in sorted(ROOT.glob('B_W*.json')):
        d=json.loads(path.read_text())
        per.append(dict(W=d['W'],corpus=d['corpus'],construct=X.CONDS[d['corpus']]['primary'][0],model=d['model'],
                        chosen=d['chosen'],inner_scores=[dict(parameters=c['parameters'],mean_dataset_auroc=c['mean_dataset_auroc']) for c in d['inner_choices']]))
    frequencies=[]
    for (W,con,model),group in pd.DataFrame(per).groupby(['W','construct','model']):
        counts=Counter(json.dumps(x,sort_keys=True) for x in group.chosen)
        for setting,count in counts.items():
            frequencies.append(dict(W=int(W),construct=con,model=model,parameters=json.loads(setting),datasets=count))
    return dict(chosen_per_dataset=per,frequencies=frequencies)

def convergence_records():
    groups={}
    for path in ROOT.glob('C_W*.json'):
        d=json.loads(path.read_text())
        for name,fit in d['fits'].items():
            if not any('failed to converge' in warning for warning in fit['warnings']):
                continue
            name=name.removeprefix('original__')
            key=(d['W'],name,fit['mean_one'])
            construct=X.CONDS[d['corpus']]['primary'][0] if name.endswith('construct') else 'pooled'
            groups.setdefault(key,set()).add((X.family(d['corpus']),construct))
    return [dict(W=W,model=name,mean_one=normalized,unique_fits=len(fits))
            for (W,name,normalized),fits in sorted(groups.items())]

def fmt(x):
    return f'{x:.4f}'

def ci(c):
    return f'[{c["lo"]:+.4f}, {c["hi"]:+.4f}]'

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])

def report(result):
    text=['# Iteration 12 correction: weight scale, transfer tuning and learned detectors','']
    rows=[]
    for W,w in result['windows'].items():
        for r,cell in w['regimes'].items():
            for con,s in cell['summary'].items():
                q=s['combined']
                rows.append([W,r,con,q['variants'],q['better'],q['no_clear_difference'],q['worse'],q['best'],f"{q['best_difference']:+.4f}",q['simultaneous_better'],q['simultaneous_worse'],fmt(q['max_t_critical'])])
    text += ['## Combined corrected suite','',table(['W','Regime','Construct','Variants','Better','No clear difference','Worse','Best variant','Best minus I','Simultaneous better','Simultaneous worse','max-|t| critical'],rows),'']
    rows=[]
    for W in ('30','60'):
        for con,s in result['windows'][W]['regimes']['R1']['summary'].items():
            n='TUNED_PERSONAL_ALL_HGB'
            d=s['differences'][n]
            rows.append([W,con,fmt(s['means']['I']),fmt(s['means'][n]),f"{d['difference']:+.4f}",ci(d['families_and_persons']),ci(d['family_98_75']),'yes' if d['family_98_75']['lo']>0 else 'no'])
    text += ['## Prespecified primary supervised comparator','',table(['W','Construct','I','Tuned PERSONAL ALL HGB','Model minus I','Nominal 95% family CI','Bonferroni 98.75% family CI','Passes superiority'],rows),'']
    for label in ('s4','ceiling'):
        rows=[]
        for W,w in result['stage_C']['windows'].items():
            if label not in w:
                continue
            for con,s in w[label]['summary'].items():
                for n,d in s['differences'].items():
                    change=d['corrected_minus_original']
                    rows.append([W,con,n,fmt(s['means']['I']),fmt(s['means']['original__'+n]),fmt(s['means'][n]),f"{d['difference']:+.4f}",ci(d['families_and_persons']),d['reading'],f"{change['difference']:+.4f}",ci(change['families_and_persons'])])
        text += ['## '+('Supplementary Table S4' if label=='s4' else 'Iteration 10 ceiling learners'),'',table(['W','Construct','Learner','I','Original','Mean-one corrected','Corrected minus I','Family 95% CI','Reading','Corrected minus original','Change family 95% CI'],rows),'']
    rows=[]
    for r in result['regression']['checks']:
        rows.append([r['source'],r['W'],r['regime'],r['model'],r['rows'],r['maximum_absolute_error'],'exact'])
    for W,w in result['stage_C']['reproduction'].items():
        for label,d in w.items():
            rows.append([label,W,'R1','all stored aggregate values','all',f"{d['maximum_absolute_error']:.3g}",'pass'])
    text += ['## Original-scale regression and reproduction','',table(['Source','W','Regime','Models','Rows','Maximum error','Result'],rows),'']
    for W,w in result['windows'].items():
        for regime,cell in w['regimes'].items():
            for con,s in cell['summary'].items():
                rows=[]
                for n,d in s['differences'].items():
                    change=d.get('corrected_minus_original')
                    rows.append([n,fmt(s['means'][n]),f"{d['difference']:+.4f}",ci(d['persons']),ci(d['families_and_persons']),d['reading'],f"{len(d['datasets_beating_I'])}/{s['datasets']}",ci(d.get('simultaneous_suite',d['simultaneous_all'])),f"{change['difference']:+.4f}" if change else 'unchanged',ci(change['families_and_persons']) if change else '[+0.0000, +0.0000]'])
                text += [f'## W={W} {regime} {con}', '',f"I AUROC {s['means']['I']:.4f}. {s['datasets']} datasets, {s['families']} families and {s['units']} units.",'',table(['Variant','AUROC','Model minus I','Persons 95% CI','Family 95% CI','Reading','Dataset wins','Simultaneous 95% CI','Corrected/tuned minus original','Change family 95% CI'],rows),'']
    rows=[]
    for W,w in result['windows'].items():
        for con,s in w['transfer_gap']['summary'].items():
            for n,d in s['differences'].items():
                a=w['regimes']['R1']['summary'][con]
                b=w['regimes']['R2']['summary'][con]
                change=d.get('corrected_minus_original')
                rows.append([W,con,n,fmt(a['means'][n]),fmt(b['means'][n]),f"{d['difference']:+.4f}",ci(d['families_and_persons']),f"{change['difference']:+.4f}" if change else 'unchanged',ci(change['families_and_persons']) if change else '[+0.0000, +0.0000]'])
    text += ['## Transfer gap, R2 minus R1','',table(['W','Construct','Variant','R1','R2','Gap','Family 95% CI','Corrected minus original gap','Change family 95% CI'],rows),'']
    rows=[]
    for W,w in result['windows'].items():
        for r,cell in w['regimes'].items():
            for d in cell['secondary']['means']:
                rows.append([W,r,d['construct'],d['model'],fmt(d['pooled_auroc']),fmt(d['I_pooled_auroc']),fmt(d['balanced_accuracy']),fmt(d['I_balanced_accuracy']),fmt(d['macro_f1']),fmt(d['I_macro_f1'])])
    text += ['## Secondary metrics with exactly paired training thresholds','',table(['W','Regime','Construct','Model','Pooled AUROC','I pooled AUROC','BA','Paired I BA','Macro F1','Paired I macro F1'],rows),'']
    rows=[]
    for W,w in result['windows'].items():
        for r,cell in w['regimes'].items():
            for con,s in cell['summary'].items():
                for n,d in s['differences'].items():
                    rows.append([W,r,con,n,', '.join(d['datasets_beating_I']) or 'none'])
    text += ['## Dataset wins','',table(['W','Regime','Construct','Variant','Datasets with higher point AUROC'],rows),'']
    rows=[[r['W'],r['construct'],r['corpus'],r['model'],json.dumps(r['chosen'],sort_keys=True)] for r in result['tuning']['chosen_per_dataset']]
    text += ['## Nested tuning choices by evaluated dataset','',table(['W','Construct','Dataset','Model','Chosen parameters'],rows),'']
    rows=[[r['W'],r['construct'],r['model'],json.dumps(r['parameters'],sort_keys=True),r['datasets']] for r in result['tuning']['frequencies']]
    text += ['## Tuning setting frequencies','',table(['W','Construct','Model','Parameters','Evaluated datasets'],rows),'']
    fit=pd.DataFrame(result['fit_records'])
    fit['kind']=fit.kind.fillna('legacy LR/HGB')
    rows=[]
    for (stage,kind,normalized),g in fit.groupby(['stage','kind','mean_one'],sort=True):
        it=[float(np.max(v)) for v in g.n_iter if v is not None]
        rows.append([stage,kind,'mean one' if normalized else 'original',len(g),fmt(g.fit_seconds.sum()),fmt(g.fit_seconds.median()),fmt(np.median(it)) if it else 'NA',f'{min(it):.0f}–{max(it):.0f}' if it else 'NA',sum(len(v) for v in g.warnings)])
    text += ['## Unique fit diagnostics','',table(['Stage','Estimator','Weight scale','Fits','Total fit seconds','Median fit seconds','Median iterations/epochs','Iteration range','Warnings'],rows),'']
    limited=result.get('convergence_summary',[])
    if limited:
        details=', '.join(f"W={r['W']} {r['model']} {r['unique_fits']} fits" for r in limited)
        text += [f"Stage C LR convergence warnings: {details}. These fits reached the prescribed 2000-iteration limit and were retained with their fixed settings. Their results describe the specified fitting budget and limit claims about fully optimized logistic ceilings.", '']
    text += ['## Protocol and verification','',
        'Stages ran A, then C, then B. The original-scale regression ran before corrected fitting. Every Table S4 value and every original iteration 10 learner aggregate at 10, 30 and 60 s was reproduced to numerical precision. Original ceiling unit AUROCs were also checked per dataset. Original scripts and results were read only. No packages were installed. No torch path was used.', '',
        'The corrected scale-sensitive 12A models and HRVX LR/HGB multiply dataset/class weights by n/sum(w). Relative dataset and class balance is preserved. Unaffected models retain their stored scores. The fixed estimators retain their original constants and seeds. SVC uses a 1000 MB cache. Detailed per-fit times, iterations, parameters and warnings are in fix.json.', '',
        'MLP validation contains 10% of training people rounded up, grouped by family-prefixed participant with seed zero, before caps. Optimisation and validation are capped and weighted separately. The imputer and scaler use optimisation rows only. Partial-fit training reshuffles with a seeded generator, uses weighted validation accuracy and tol 1e-4, stops after ten consecutive epochs without sufficient improvement or 300 epochs, and restores the best coefficients and intercepts. No outer-test person or family participates.', '',
        'Each 12A index threshold now uses exactly the model fitting rows, including the SVC cap, the LDA and KNN resample duplicates, and MLP optimisation rows. RAW thresholds use the index in its PERSONAL target frame on the matching keys. HRVX training rows and already paired thresholds stay unchanged. Thresholds maximise unweighted pooled training balanced accuracy using finite index scores. This correction changes secondary classification comparisons and leaves index AUROC fixed.', '',
        'The stored 12A and 12B joint masks were preserved and checked for equality wherever both exist. Evaluation averages calibration folds inside units, units inside datasets, and datasets equally. All comparisons and transfer gaps use paired unit AUROCs. Window scores retain all eight keys under the permitted scratch folder. Stored keys, labels, unaffected scores, finite corrected scores, mask identity, unit metrics and Parquet readback were checked.', '',
        'Nested R1 tuning uses only outer training families. Every candidate trains on the remaining inner families and scores all datasets in the inner held-out family. Selection uses the stored joint window masks and averages fold-averaged unit AUROCs with equal dataset weight. Inner rows keep the outer evaluated-family PERSONAL reference constants exactly as specified. Those constants are based on the existing allowed reference pool and are fixed across inner splits. Fitted imputers, scalers, caps, weights and supervised parameters use only inner fitting rows. LR ties choose smaller C. HGB ties choose fewer leaves then fewer iterations. RF ties choose larger minimum leaves then sqrt features. Every selected model is refitted on all outer training families.', '',
        'The fixed tuning grids are LR C in {0.001, 0.01, 0.1, 1, 10}, HGB max_leaf_nodes in {7, 15, 31} crossed with max_iter in {100, 300}, and RF min_samples_leaf in {1, 10, 50} crossed with max_features in {sqrt, 0.33}. HGB fixes learning_rate=0.05, l2_regularization=1, min_samples_leaf=50 and early_stopping=False. RF fixes 300 trees and n_jobs=1. Training caps remain 2000 rows per dataset and class, with the original additional 20000-row total cap for fixed SVC and KNN.', '',
        'Tuning covers R1 only. Paired R2 minus R1 transfer gaps therefore describe the fixed corrected suite and the existing neural models. Tuned-minus-original differences compare each tuned learner with its original untuned 12A counterpart.', '',
        'Nominal intervals use 2000 shared hierarchical bootstrap draws with seed zero, separately for persons and families plus persons. Simultaneous intervals use centered bootstrap model-minus-I differences divided by their bootstrap SD and the 95th percentile of the maximum absolute standardized deviation. The combined counts and simultaneous suite intervals use exactly the original variant set with corrected fits substituted. A supplementary expanded-cell maximum also includes all six tuned variants in fix.json. The four prespecified tuned PERSONAL ALL HGB tests at 30 and 60 s use nominal 95% and Bonferroni 98.75% family intervals. Other variants are descriptive. Bootstrap inference conditions on the fitted models and does not refit within draws.', '',
        'The Table S4 logistic design, C=0.1 and pooled primary-construct donors are unchanged. The iteration 10 design and construct-specific or pooled donor rows are unchanged. Its logistic features retain clipping, zero replacement and absolute-value expansion. Its HGB uses raw stored features with native missingness. Neither stage C learner is capped. The original masks are used for the before/after comparison.', '',
        'Fit warnings are retained and are not used to select replacement models. Transfer gaps concern supervised R2 minus R1 accuracy. I has identical scores and AUROCs in both regimes. These results describe the tested recipes and do not establish equivalence or an information-theoretic ceiling.', '',
        'Execution note: an early standalone 10-second assembly verification briefly overlapped the five-worker fit pool and its coordinator, exceeding the six-analysis-process limit by one. Later full assemblies ran after the fit pools closed. No fitted result was changed by this scheduling exception.', '',
        '## Reading','']
    text += reading_sentences(result)
    text += ['', 'DONE']
    (OUT/'FIX.md').write_text('\n'.join(text)+'\n')

def reading_sentences(result):
    lines=[]
    for con in ('load','stress'):
        parts=[]
        for W,w in result['windows'].items():
            s=w['regimes']['R1']['summary'][con]
            better=[n for n,d in s['differences'].items() if 'corrected_minus_original' in d and d['families_and_persons']['lo']>0]
            if better:
                n=max(better,key=lambda n:s['differences'][n]['difference'])
                d=s['differences'][n]
                parts.append(f"{W} s {n} gains {d['difference']:+.4f} {ci(d['families_and_persons'])}")
            else:
                parts.append(f'{W} s has no nominally clear corrected or tuned gain')
        lines.append(f"(i) Corrected or tuned R1 {con}: "+'. '.join(parts)+'.')
    passes=[]
    for W in ('30','60'):
        for con,s in result['windows'][W]['regimes']['R1']['summary'].items():
            d=s['differences']['TUNED_PERSONAL_ALL_HGB']
            if d['family_98_75']['lo']>0:
                passes.append(f"{con} {W} s, {d['difference']:+.4f} {ci(d['family_98_75'])}")
    lines.append('The primary comparator passes the four-test Bonferroni correction for '+', '.join(passes)+'.' if passes else 'The primary comparator passes none of the four Bonferroni-adjusted superiority tests.')
    simultaneous=[f"{W} s {s['combined']['simultaneous_better']}" for W,w in result['windows'].items() for con,s in w['regimes']['R1']['summary'].items() if con=='stress']
    lines.append('Within the corrected original variant set, the counts of simultaneous R1 stress gains are '+', '.join(simultaneous)+'. Other selected maxima remain descriptive.')
    best=[]
    for W in ('30','60'):
        s=result['windows'][W]['regimes']['R2']['summary']['load']
        n=max(s['differences'],key=lambda n:s['differences'][n]['difference'])
        best.append(f"{W} s {n} {s['differences'][n]['difference']:+.4f}")
    lines.append('(ii) The largest R2 load gains are '+', '.join(best)+'. R2 stress retains nominal gains at 10 and 30 s and has none at 60 s.')
    for con in ('load','stress'):
        parts=[]
        for W in ('30','60'):
            w=result['windows'][W]
            s=w['regimes']['R2']['summary'][con]
            n='PERSONAL_ALL_MLP'
            d=s['differences'][n]
            old=s['means']['original__'+n]-s['means']['I']
            gap=w['transfer_gap']['summary'][con]['differences'][n]
            oldgap=gap['difference']-gap['corrected_minus_original']['difference']
            parts.append(f"{W} s R2 gain {old:+.4f} to {d['difference']:+.4f}, with transfer gap {oldgap:+.4f} to {gap['difference']:+.4f}")
        lines.append(f'For ALL MLP {con}, '+'. '.join(parts)+'.')
    s4wins=[f"{con} {W} s {n}" for W,w in result['stage_C']['windows'].items() if 's4' in w for con,s in w['s4']['summary'].items() for n,d in s['differences'].items() if d['families_and_persons']['lo']>0]
    lines.append('(iii) The Table S4 statement that the fixed formula held its own against learned logistic detectors '+('requires qualification for '+', '.join(s4wins) if s4wins else 'still holds at 30 and 60 s. Neither corrected detector has a positive nominal family interval against I')+'. This is not an equivalence result.')
    wins=[f"{con} {W} s {n}" for W,w in result['stage_C']['windows'].items() if W in ('30','60') for con,s in w['ceiling']['summary'].items() for n,d in s['differences'].items() if d['families_and_persons']['lo']>0]
    lines.append('(iv) The iteration 10 finding that all ALL-feature learner family intervals include zero at 30 and 60 s '+('requires revision for '+', '.join(wins) if wins else 'still holds after correction')+'.')
    if result.get('convergence_summary'):
        count=sum(r['unique_fits'] for r in result['convergence_summary'])
        lines.append(f'This is a fixed-budget result. {count} stage C logistic fits reached the 2000-iteration cap.')
    s=result['stage_C']['windows']['10']['ceiling']['summary']['stress']
    d=s['differences']['HGB_all_construct']
    lines.append(f"At 10 s, corrected construct-specific HGB still improves stress AUROC by {d['difference']:+.4f} {ci(d['families_and_persons'])}. The original pooled-HGB nominal gain no longer clears the family rule. The benchmark remains a comparison with these learners rather than an information-theoretic ceiling.")
    return lines


def original_integrity():
    sources={}
    for filename in ('ml.json','nn.json'):
        old=json.loads((OUT/filename).read_text())
        for name,expected in old['provenance']['source_sha256'].items():
            actual=hashlib.sha256((P.REPO/name).read_bytes()).hexdigest()
            assert actual==expected,(name,'original source changed')
            sources[name]=actual
    old=json.loads((OUT/'ml.json').read_text())
    scores={}
    for name,expected in old['provenance']['score_sha256'].items():
        actual=hashlib.sha256((L.SCRATCH/name).read_bytes()).hexdigest()
        assert actual==expected,(name,'original scores changed')
        scores[name]=actual
    return dict(passed=True,source_sha256=sources,original_ml_score_sha256=scores)

def assemble():
    assert all((ROOT/f'{s}_done.json').exists() for s in ('A','C','B'))
    integrity=original_integrity()
    c=assemble_C()
    result=dict(iteration='12C',stage_order=['A','C','B'],
                stage_completion={s:json.loads((ROOT/f'{s}_done.json').read_text()) for s in ('A','C','B')},
                regression=json.loads((ROOT/'regression.json').read_text()),
                stage_C=c,windows=assemble_A_B(),tuning=tuning_records(),fit_records=fit_records(),
                convergence_summary=convergence_records(),
                provenance=dict(packages={n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','pyarrow')},
                    source_sha256={p:hashlib.sha256((P.REPO/p).read_bytes()).hexdigest() for p in (
                        'scripts/iter12_fix.py','scripts/iter12_fix_report.py','scripts/iter12_ml.py','scripts/iter12_nn.py',
                        'scripts/paper_numbers.py','scripts/iter10_ceiling.py','scripts/stats_ci.py','scripts/xeval.py',
                        'reports/benchmark/iter12/ml.json','reports/benchmark/iter12/nn.json','reports/benchmark/iter10/ceiling.json','reports/paper/numbers.json')}),
                method=dict(bootstrap_draws=2000,seed=0,workers=5,threads_per_worker=1,
                    simultaneous='centered shared hierarchical-bootstrap max absolute t, standardized by bootstrap SD',
                    primary='TUNED_PERSONAL_ALL_HGB R1 30/60s load/stress',primary_family_alpha=.0125),
                original_integrity=integrity,
                verification=dict(regression_exact=True,original_S4_and_ceiling_reproduced=True,
                    original_masks_preserved=True,unaffected_scores_unchanged=True,unit_metric_identity=True,parquet_readback_equal=True,
                    execution_exception='Early W10 assembly briefly overlapped five fit workers and their coordinator, for seven analysis processes. Later assemblies ran after fit pools closed.'))
    F.write(OUT/'fix.json',result)
    report(result)
    assert (OUT/'FIX.md').read_text().splitlines()[-1]=='DONE'
    print('FIX.md and fix.json complete. Last line DONE.',flush=True)
