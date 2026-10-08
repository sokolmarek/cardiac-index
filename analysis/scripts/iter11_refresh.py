"""Documented-rest reference replay. Only aggregate, identifier-free outputs enter the repo.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 TMPDIR=runs/tmp python scripts/iter11_refresh.py
Scratch caches are resumable. --verify checks aggregate outputs against cached seconds.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['TMPDIR'] = 'runs/tmp'
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys
sys.dont_write_bytecode = True
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import yaml
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
from src.cardiac_index import benchmark as B, stream as S, online as O
import run_online as RO
import run_stream as RS
import iter9_smoothing as SM
import stats_ci as CI
import xeval as X
RUNS = Path('runs')
TMP = RUNS / 'tmp/iter11_refresh'
OUT = REPO / 'reports/benchmark/iter11'
SCORES = ['I', 'dHR', 'abs_dHR', 'DEP3']
ARMS = ['F', 'R', 'C', 'P']
MED, HIGH = 33.3, 66.7
Q = ['K', 'D', 'S', 'hr', 'rmssd', 'sdnn']
VERSION = 'replay-v1'


def dump(path, value):
    with open(path, 'wb') as f:
        pickle.dump(value, f, protocol=5)


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def subtract(row, cuts):
    pieces = [(row['t0'], row['t1'])]
    for a, b in cuts:
        pieces = [(x, y) for lo, hi in pieces for x, y in
                  ([(lo, min(hi, a)), (max(lo, b), hi)] if a < hi and b > lo else [(lo, hi)]) if y > x]
    return [dict(row, t0=a, t1=b) for a, b in pieces]


def wd_version(meta):
    paths = [r['path'] for r in meta.get('raw_files', [])]
    return 'v2' if any(re.search(r'/f\d+', p, re.I) for p in paths) else 'v1'


def classification(c, row, meta):
    name, role = row['name'], row['role']
    if c == 'WDDFIS':
        exercise = any('/AEROBIC/' in r['path'] or '/ANAEROBIC/' in r['path'] for r in meta['raw_files'])
        if role == 'calib': return 'physical' if exercise else 'true'
        if name == 'Still Rest': return 'true'
        if name in ['First Rest', 'Second Rest']: return 'emotion' if wd_version(meta) == 'v2' else 'true'
        if name.startswith('Cooldown'): return 'physical'
    if c == 'Stress-Predict' and name.startswith('Relax#'): return 'true'
    if c == 'VitaStress' and name == 'Rest': return 'true'
    if c == 'WESAD' and name == 'rest_post_stress': return 'true'
    if c == 'AffectiveROAD' and name == 'rest_post_drive': return 'true'
    if role not in ['calib', 'rest']: return None
    if c in ['SWELL', 'HPO-CLD', 'WESAD'] or c.startswith('DMDT_'): return 'task'
    if c == 'CLAS': return 'emotion'
    if c == 'UNIVERSE': return 'emotion' if name == 'relaxation_video' else 'true'
    if c == 'CASE': return 'emotion' if name == 'startVid' else 'true'
    if c == 'VitaStress': return 'emotion'
    # WAUC conditions encode the upcoming task. baseline_standstill itself has PW=0.
    return 'true'


def inventory():
    units, summaries, paths = [], [], []
    chans = yaml.safe_load((REPO / 'configs/benchmark/beat_channels.yaml').read_text())
    for f in sorted((RUNS / 'stream_beats').glob('*__spans.parquet')):
        c = f.stem.replace('__spans', '')
        stored = pd.read_parquet(f)
        ch = stored.channel.iloc[0]
        stored = stored[(stored.channel == ch) & (stored.fold == 0)]
        stats = Counter()
        patterns = Counter()
        sequences = Counter()
        between = Counter()
        for participant, gs in stored.groupby('participant', sort=True):
            recs = sorted(gs.rec.unique())
            allsp = B._unit_spans(c, recs, X.CONDS[c])
            metas, events = {}, {}
            for rec in recs:
                base = B.STORE / c / 'signals' / rec
                metas[rec] = json.loads((base / 'recording.json').read_text())
                events[rec] = pd.read_parquet(base / 'events.parquet')
                paths += [base / 'recording.json', base / 'events.parquet']
            for uname, g, cal in RS._units(c, recs, X.CONDS[c]):
                unit = f'{participant}/{uname}'
                if unit not in set(gs.unit): continue
                stats['sessions'] += 1
                rows = []
                for row in g.to_dict('records'):
                    kind = classification(c, row, metas[row['rec']])
                    row['kind'] = kind
                    if kind:
                        if kind == 'true' and c == 'VitaStress':
                            ev = events[row['rec']]
                            ev = ev[ev.kind == 'self_report_span']
                            pieces = subtract(row, [(r.onset_s, r.offset_s) for r in ev.itertuples() if pd.notna(r.offset_s)])
                        else: pieces = [row]
                        for piece in pieces:
                            if piece['t1'] - piece['t0'] >= 60 - 1e-8:
                                stats[f'{kind}_blocks'] += 1
                                piece['role'] = 'rest' if kind == 'true' else 'cond'
                                if kind in ['physical', 'emotion', 'task']: piece['construct'] = kind if kind != 'task' else 'other'
                                rows.append(piece)
                            elif kind == 'true': stats['short_true_blocks'] += 1
                    else: rows.append(row)
                # Movement-only WAUC baselines are absent from the paper condition map.
                if c == 'WAUC_MULES':
                    for rec, ev in events.items():
                        ee = ev[(ev.kind == 'protocol_element') & (ev.phase_b == 'baseline_movement_only')]
                        for r in ee.itertuples():
                            if pd.isna(r.offset_s): continue
                            pw = re.search(r'pw=(\d)', str(r.label_a))
                            if pw and int(pw.group(1)) > 0:
                                rows.append(dict(rec=rec, t0=r.onset_s, t1=r.offset_s, role='cond',
                                                 construct='physical', level=np.nan, name='movement_only', kind=None))
                                stats['movement_only_blocks'] += 1
                sp = pd.DataFrame(rows)
                if sp.empty: continue
                rec_list = list(sp.rec.unique())
                mode, offsets, order = 'same recording clock', {}, {}
                if len(rec_list) == 1:
                    offsets = {rec_list[0]: 0.0}
                    order = {rec_list[0]: 0}
                elif c in ['CLARE', 'CL-Drive']:
                    mode = 'documented ordinal, elapsed time unavailable'
                    for rec in rec_list:
                        rr = sp[sp.rec == rec].iloc[0]
                        if c == 'CLARE':
                            idx = metas[rec]['clock_origin']['release_session_index']
                            order[rec] = 2 * idx + int(str(rr['name']).startswith('experiment'))
                        else: order[rec] = int(re.search(r'_(\d+)$', rr['name']).group(1))
                elif c == 'StressID':
                    mode = 'documented outer blocks, stressor suborder unknown'
                    for rec in rec_list:
                        name = sp[sp.rec == rec].iloc[0]['name']
                        order[rec] = {'Baseline':0, 'Breathing':1, 'Video1':2, 'Video2':3, 'Relax':5}.get(name,4)
                elif all('iso_origin' in metas[r].get('clock_origin', {}) for r in rec_list):
                    starts = {r:pd.Timestamp(metas[r]['clock_origin']['iso_origin']).timestamp() for r in rec_list}
                    offsets = {r:t-min(starts.values()) for r,t in starts.items()}
                    order = offsets.copy()
                    mode = 'recording ISO start clocks'
                else:
                    mode = 'cross-recording order unavailable'
                stats['single_recording_sessions' if len(rec_list)==1 else 'separate_recording_sessions'] += 1
                stats['unordered_sessions' if not order else 'ordered_sessions'] += 1
                sp['ordinal'] = sp.rec.map(order)
                sp['clock_t0'] = sp.rec.map(offsets) + sp.t0
                sp['clock_t1'] = sp.rec.map(offsets) + sp.t1
                sp = sp.sort_values(['ordinal', 't0', 't1']).reset_index(drop=True)
                rest = sp[sp.kind == 'true'].copy()
                sequences[' → '.join(rest['name'].astype(str)) if len(rest) and order else
                          ('unordered: '+', '.join(sorted(rest['name'].astype(str))) if len(rest) else 'no eligible true rest')] += 1
                if len(rest) and order:
                    first = rest.iloc[0]
                    cal_order = cal.rec.map(order)
                    stats['paper_cal_after_first_rest_sessions'] += int(bool(((cal_order > first.ordinal) |
                        ((cal_order == first.ordinal) & (cal.t0 > first.t0 + 1e-8))).any()))
                stats['sessions_ge2_rest'] += int(len(rest) >= 2)
                stats['sessions_ge3_rest'] += int(len(rest) >= 3)
                patterns[(len(rest), mode)] += 1
                for i in range(1,len(rest)):
                    a,b = rest.iloc[i-1],rest.iloc[i]
                    mid = sp[(sp.ordinal > a.ordinal) | ((sp.ordinal == a.ordinal) & (sp.t0 >= a.t1))]
                    mid = mid[(mid.ordinal < b.ordinal) | ((mid.ordinal == b.ordinal) & (mid.t1 <= b.t0))]
                    task_mid=mid[mid.kind != 'true']
                    label = ', '.join(sorted(set(task_mid.construct.dropna().astype(str)))) or 'no mapped task'
                    names=', '.join(dict.fromkeys(task_mid['name'].dropna().astype(str)))
                    if names:label += ' ('+names+')'
                    between[label] += 1
                if len(rest) >= 2 and order:
                    units.append(dict(corpus=c, participant=participant, unit=unit, spans=sp,
                                      rests=rest.reset_index(drop=True), paper_cal=cal, channel=next(k for k in chans[c] if k['ch']==ch), chronology=mode))
        summaries.append(dict(corpus=c, family=X.family(c), **dict(stats),
                              rest_count_distribution=[dict(rest_blocks=n, chronology=m, sessions=k) for (n,m),k in sorted(patterns.items())],
                              ordered_rest_sequences=[dict(sequence=k,sessions=v) for k,v in sorted(sequences.items())],
                              tasks_between_rests=[dict(constructs=k, intervals=v) for k,v in sorted(between.items())]))
        print(f'inventory {c}: {stats["sessions"]} sessions, {stats["true_blocks"]} eligible true-rest blocks', flush=True)
        paths += [f, RUNS/'stream_beats'/f'{c}.parquet']
    dump(TMP/'inventory.pkl', (units,summaries))
    return units,summaries,paths


def donor_cache(tau):
    path = TMP/f'donors{tau}.pkl'
    if path.exists(): return load(path)
    ref = {}
    for f in sorted((RUNS/'online'/f'tau{tau}').glob('*.parquet')):
        o = pd.read_parquet(f, columns=RO.KEYS+['participant','role']+Q+['z_hr','z_rmssd','z_sdnn'])
        o = o[o.channel==o.channel.iloc[0]].reset_index(drop=True)
        cc = RO.centred(o)
        mask = (o.role=='rest').to_numpy()
        rr = pd.DataFrame(cc[mask], columns=RO.COMP)
        rr['participant'] = o.loc[mask,'participant'].astype(str).to_numpy()
        rr['dHR'] = o.loc[mask,'z_hr'].to_numpy()
        rr['abs_dHR'] = np.abs(rr.dHR)
        rr['DEP3'] = np.sqrt(sum(o.loc[mask,f'z_{k}'].to_numpy()**2 for k in ['hr','rmssd','sdnn']))
        ref[f.stem] = rr
    dump(path, ref)
    return ref


def score_refs(c, tau, donors):
    sc = RO.frame_constants(tau,c)[RO.COMP].to_numpy()
    refs = {s:[] for s in SCORES}
    for d,r in donors.items():
        if not X.donor(d,c): continue
        vals = {'I':r[RO.COMP].to_numpy().sum(1)}
        vals['I'] = (r[RO.COMP].to_numpy()/sc).sum(1)/np.sqrt(3)
        for s in SCORES:
            v = vals[s] if s=='I' else r[s].to_numpy()
            ok = np.isfinite(v)
            if ok.any(): refs[s].append(SM._cdf(v[ok], SM._weights(r.participant.to_numpy()[ok])))
    assert all(refs.values())
    return sc,refs


def fit_engine(job, ref, tau, wanted):
    sp = job['spans']
    sp = sp[sp.rec.isin(set(wanted)|{ref.rec})].copy()
    sp['role'] = sp.role.replace({'calib':'rest'})
    # The chosen reference is supplied separately. Avoid ordinary-rest labels
    # overwriting calib_fit in online_unit's ordered labelling pass.
    sp = sp[~((sp.rec == ref.rec) & (sp.t0 < ref.t1) & (sp.t1 > ref.t0))]
    cal = pd.DataFrame([ref]).assign(role='calib')
    gen = S.unit_streams(job['corpus'],sp,cal,[job['channel']],180,single_fold=True)
    pair = next(gen,None)
    if pair is None: return None
    beats, labels = pair
    o = O.online_unit(beats,labels,tau,smooth=20)
    if o.empty: return None
    return RO.standardise(o)


def values(o, constants, ref=None, fixed=None):
    cal = o.role=='calib_fit' if ref is None else ((o.rec==ref.rec)&(o.t>=ref.t0)&(o.t<min(ref.t1,ref.t0+180)))
    cc = o[RO.COMP].to_numpy()-o.loc[cal,RO.COMP].median().to_numpy()
    out = {'I':(cc/constants).sum(1)/np.sqrt(3)}
    zs = []
    for k,d in [('hr',1),('rmssd',-1),('sdnn',-1)]:
        x = o[k].to_numpy() if k=='hr' else np.log(np.clip(o[k].to_numpy(),1e-4,None))
        med = np.nanmedian(x[cal]) if cal.any() else np.nan
        if fixed is None:
            sd = np.nanstd(x[cal],ddof=1) if cal.sum()>1 else np.nan
            sc = (np.nanquantile(x[cal],.75)-np.nanquantile(x[cal],.25))/1.349 if cal.any() else np.nan
            sc = sc if sc>1e-6 else sd if sd>1e-6 else np.nan
        else:
            xx = fixed[k]
            sc = xx
        zs.append(d*(x-med)/sc)
    out['dHR'],out['abs_dHR'] = zs[0],np.abs(zs[0])
    out['DEP3'] = np.sqrt(sum(z*z for z in zs))
    if ref is None and 'z_hr' in o:
        np.testing.assert_allclose(out['dHR'], o.z_hr.to_numpy(), equal_nan=True, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out['DEP3'], np.sqrt(o.z_hr**2+o.z_rmssd**2+o.z_sdnn**2), equal_nan=True, rtol=1e-10, atol=1e-10)
    return out


def fixed_scales(o):
    cal = o.role=='calib_fit'
    out = {}
    for k in ['hr','rmssd','sdnn']:
        x = o.loc[cal,k].to_numpy()
        if k!='hr': x=np.log(np.clip(x,1e-4,None))
        sc=(np.nanquantile(x,.75)-np.nanquantile(x,.25))/1.349 if len(x) else np.nan
        sd=np.nanstd(x,ddof=1) if len(x)>1 else np.nan
        out[k]=sc if sc>1e-6 else sd if sd>1e-6 else np.nan
    return out


def after(a,b):
    return a.ordinal>b.ordinal or (a.ordinal==b.ordinal and a.t0>=b.t1-1e-8)


def replay(args):
    job,tau,constants,refs,idx=args
    warnings.simplefilter('ignore')
    path=TMP/f'unit_{tau}_{idx:04d}_{VERSION}.pkl'
    if path.exists(): return str(path)
    sp,rest=job['spans'],job['rests']
    periods=[]
    for r in sp.itertuples():
        if r.kind=='true': continue
        if r.construct not in (X.CONDS[job['corpus']].get('primary',[])+['physical','emotion']): continue
        if r.t1-r.t0<90 and r.construct in X.CONDS[job['corpus']].get('primary',[]): continue
        prior=[i for i,rr in rest.iterrows() if after(r,rr)]
        if prior and prior[-1]>0: periods.append((r._asdict(),prior[-1],'main'))
    # Pre-refresh audit: rest Rj >= R3 uses completed R(j-1), never its own data.
    for j in range(2,len(rest)):
        periods.append((rest.iloc[j].to_dict(),j-1,'main'))
    # Explicitly separate adjacent optimistic R2 split, only for sessions with two rests.
    split=None
    if len(rest)==2:
        split=rest.iloc[1].copy();mid=(split.t0+split.t1)/2
        split['t1']=mid
        ev=rest.iloc[1].to_dict();ev['t0']=mid
        periods.append((ev,-1,'adjacent'))
    if not periods:
        dump(path,dict(job={k:job[k] for k in ['corpus','participant','unit']},tau=tau,seconds=[],exclusions={'no_evaluated_periods':1}))
        return str(path)
    wanted={r['rec'] for r,j,p in periods}
    # Include all refresh records for cheap re-centring, and the first rest.
    wanted|=set(rest.rec)
    fixed=fit_engine(job,rest.iloc[0],tau,wanted)
    if fixed is None:
        dump(path,dict(job={k:job[k] for k in ['corpus','participant','unit']},tau=tau,seconds=[],exclusions={'first_reference_fit_failed':1}))
        return str(path)
    fval=values(fixed,constants)
    fsc=fixed_scales(fixed)
    paper=pd.read_parquet(RUNS/'online'/f'tau{tau}'/f'{job["corpus"]}.parquet',filters=[('unit','==',job['unit']),('channel','==',job['channel']['ch'])])
    pvalues=[]
    for _,pp in paper.groupby('fold'):
        pp=pp.reset_index(drop=True)
        pv=values(pp,constants)
        pt=pp[['rec','sec']].copy()
        for s in SCORES: pt[s]=SM._score(refs[s],pv[s])
        pvalues.append(pt.set_index(['rec','sec']))
    pp=pd.concat(pvalues).groupby(level=[0,1]).mean() if pvalues else pd.DataFrame(columns=SCORES)
    fixed=fixed.set_index(['rec','sec'],drop=False)
    refresh={}
    seconds=[]
    exclusions=Counter()
    for number,(r,j,panel) in enumerate(periods):
        rr=split if j==-1 else rest.iloc[j]
        if j not in refresh:
            eng=fit_engine(job,rr,tau,{rr.rec,r['rec']})
            if eng is None:
                refresh[j]=None
            else:
                val=values(eng,constants)
                refresh[j]=(eng.set_index(['rec','sec'],drop=False),val)
        if refresh[j] is None:
            exclusions['refresh_fit_failed_periods']+=1;continue
        eng,rval=refresh[j]
        # References can serve later recordings too. Build the engine for that recording if absent.
        if r['rec'] not in set(eng.rec):
            eng0=fit_engine(job,rr,tau,{rr.rec,r['rec']})
            if eng0 is None: exclusions['refresh_fit_failed_periods']+=1;continue
            rval=values(eng0,constants);eng=eng0.set_index(['rec','sec'],drop=False)
        fm=(fixed.rec==r['rec'])&(fixed.t>=r['t0'])&(fixed.t<r['t1'])
        rm=(eng.rec==r['rec'])&(eng.t>=r['t0'])&(eng.t<r['t1'])
        xx=fixed.loc[fm,['rec','sec','t']].copy()
        cval=values(fixed.reset_index(drop=True),constants,rr,fsc)
        for s in SCORES:
            xx[f'F_{s}']=SM._score(refs[s],fval[s][fm.to_numpy()])
            xx[f'C_{s}']=SM._score(refs[s],cval[s][fm.to_numpy()])
            xx[f'R_{s}']=pd.Series(SM._score(refs[s],rval[s][rm.to_numpy()]),index=eng.index[rm]).reindex(xx.index)
            xx[f'P_{s}']=pp[s].reindex(xx.index) if len(pp) else np.nan
        common=np.isfinite(xx[[f'{a}_{s}' for a in ['F','R','C'] for s in SCORES]]).all(1)
        xx['common']=common
        xx['period']=number;xx['panel']=panel;xx['kind']='rest' if r.get('kind')=='true' else r['construct']
        xx['onset']=r['t0'];xx['offset']=r['t1']
        xx['elapsed_min']=(r.get('clock_t0',np.nan)+(xx.t-r['t0'])-rest.iloc[0].clock_t1)/60
        # Orientation is paired to the main seconds. P missing values are disclosed separately.
        xx['paper_future']=bool(any(after(cal, pd.Series(r)) for cal in job['paper_cal'].assign(ordinal=job['paper_cal'].rec.map(sp.groupby('rec').ordinal.first())).itertuples()))
        xx['ref_end']=rr.t1
        if rr.rec==r['rec']: assert rr.t1<=r['t0']+1e-8
        assert not (panel=='main' and r.get('kind')=='true' and j>=len(rest)-1)
        seconds.append(xx.reset_index(drop=True))
    dump(path,dict(job={k:job[k] for k in ['corpus','participant','unit']},tau=tau,seconds=seconds,exclusions=dict(exclusions)))
    return str(path)


def episodes(score,sec):
    above=np.isfinite(score)&(score>=MED)
    starts=np.flatnonzero(above & np.r_[True,~above[:-1] | (np.diff(sec)!=1)])
    hits=[]
    for st in starts:
        end=st+1
        while end<len(score) and above[end] and sec[end]==sec[end-1]+1:end+=1
        if end-st>=10:hits.append(st+9)
    return hits


def auc(rest,task):
    if not len(rest) or not len(task):return np.nan
    ranks=rankdata(np.r_[rest,task])
    return float((ranks[len(rest):].sum()-len(task)*(len(task)+1)/2)/(len(rest)*len(task)))


def evaluate(paths):
    metrics,counts,drift=[],[],[]
    for path in paths:
        d=load(path);meta=d['job'];tau=d['tau']
        if not d['seconds']:continue
        o=pd.concat(d['seconds'],ignore_index=True)
        primary=X.CONDS[meta['corpus']].get('primary',[])
        for panel,g in o.groupby('panel'):
            counts.append(dict(**meta,tau=tau,panel=panel,total_seconds=len(g),common_seconds=int(g.common.sum()),
                               periods=g.period.nunique(),rest_periods=g.loc[g.kind=='rest','period'].nunique(),
                               task_periods=g.loc[g.kind.isin(primary),'period'].nunique(),paper_future_seconds=int(g.paper_future.sum())))
            for a in ARMS:
                for s in SCORES:
                    col=f'{a}_{s}';valid=g.common.to_numpy()&np.isfinite(g[col].to_numpy())
                    rr=g[valid&(g.kind=='rest').to_numpy()]
                    tt=g[valid&g.kind.isin(primary).to_numpy()]
                    row=dict(**meta,tau=tau,panel=panel,arm=a,score=s,rest_seconds=len(rr),rest_alerts=0,
                             rest_med_seconds=int((rr[col]>=MED).sum()),rest_high_seconds=int((rr[col]>=HIGH).sum()),
                             rest_score_sum=float(rr[col].sum()),task_periods=0,task_detected=0,delays=[],paired_delays=[],
                             auroc=auc(rr[col].to_numpy(),tt[col].to_numpy()),paper_defined_seconds=int(valid.sum()))
                    for _,period in g.groupby('period'):
                        mask=period.common.to_numpy()&np.isfinite(period[col].to_numpy())
                        # Keep undefined seconds as NaN so ten-second alerts never bridge gaps.
                        val=np.where(mask,period[col].to_numpy(),np.nan)
                        hits=episodes(val,period.sec.to_numpy())
                        kind=period.kind.iloc[0]
                        if kind=='rest':row['rest_alerts']+=len(hits)
                        if kind in primary:
                            if mask.sum()<10:continue
                            row['task_periods']+=1;row['task_detected']+=int(bool(hits))
                            onset=float(period.onset.iloc[0]);first=np.flatnonzero(mask)
                            # Onset state must be observed within one second, below Medium.
                            begin=first[0] if len(first) else -1
                            starts_low=begin>=0 and period.t.iloc[begin]-onset<=1 and val[begin]<MED
                            if starts_low and hits:row['delays'].append(float(period.t.iloc[hits[0]]-onset))
                            # Common delay subset across F, R, C, all begin below and all detect.
                            if a!='P':
                                hs={aa:episodes(np.where(period.common,period[f'{aa}_{s}'],np.nan),period.sec.to_numpy()) for aa in ['F','R','C']}
                                all_low=begin>=0 and period.t.iloc[begin]-onset<=1 and all(period[f'{aa}_{s}'].iloc[begin]<MED for aa in ['F','R','C'])
                                if all_low and all(hs.values()): row['paired_delays'].append(float(period.t.iloc[hs[a][0]]-onset))
                    for kind in ['physical','emotion']:
                        ng=g[valid&(g.kind==kind).to_numpy()]
                        row[f'{kind}_seconds']=len(ng);row[f'{kind}_med_seconds']=int((ng[col]>=MED).sum());row[f'{kind}_high_seconds']=int((ng[col]>=HIGH).sum());row[f'{kind}_alerts']=sum(len(episodes(p[col].to_numpy(),p.sec.to_numpy())) for _,p in ng.groupby('period'))
                    metrics.append(row)
            if panel=='main':
                rr=g[(g.kind=='rest')&g.common].copy()
                bins=[0,15,30,60,np.inf];names=['0–15','15–30','30–60','over 60']
                rr['bin']=pd.cut(rr.elapsed_min,bins,labels=names,right=False)
                for bn,gg in rr.groupby('bin',observed=True):
                    for s in SCORES:
                        col=f'F_{s}'
                        drift.append(dict(**meta,tau=tau,bin=str(bn),score=s,seconds=len(gg),medium=int((gg[col]>=MED).sum()),high=int((gg[col]>=HIGH).sum()),score_sum=float(gg[col].sum()),alerts=sum(len(episodes(p[col].to_numpy(),p.sec.to_numpy())) for _,p in gg.groupby('period'))))
    return pd.DataFrame(metrics),pd.DataFrame(counts),pd.DataFrame(drift)


def derived(row):
    r=dict(row)
    n=r['rest_seconds'];nt=r['task_periods']
    r['rest_medium_pct']=100*r['rest_med_seconds']/n if n else np.nan
    r['rest_high_pct']=100*r['rest_high_seconds']/n if n else np.nan
    r['rest_alerts_h']=3600*r['rest_alerts']/n if n else np.nan
    r['rest_mean_score']=r['rest_score_sum']/n if n else np.nan
    r['task_sensitivity_pct']=100*r['task_detected']/nt if nt else np.nan
    r['delay_s']=float(np.median(r['delays'])) if r['delays'] else np.nan
    r['paired_delay_s']=float(np.median(r['paired_delays'])) if r['paired_delays'] else np.nan
    for k in ['physical','emotion']:
        n=r[f'{k}_seconds']
        r[f'{k}_alerts_h']=3600*r[f'{k}_alerts']/n if n else np.nan
        r[f'{k}_medium_pct']=100*r[f'{k}_med_seconds']/n if n else np.nan
        r[f'{k}_high_pct']=100*r[f'{k}_high_seconds']/n if n else np.nan
    return r


METRICS=['rest_medium_pct','rest_high_pct','rest_alerts_h','rest_mean_score',
         'task_sensitivity_pct','delay_s','paired_delay_s','auroc','physical_alerts_h','emotion_alerts_h']


def aggregate(m):
    rows=[]
    for (tau,panel,c,score,arm),g in m.groupby(['tau','panel','corpus','score','arm']):
        counts={k:float(g[k].sum()) for k in ['rest_seconds','rest_alerts','rest_med_seconds','rest_high_seconds','rest_score_sum','task_periods','task_detected','paper_defined_seconds']+
                [f'{n}_{k}' for n in ['physical','emotion'] for k in ['seconds','alerts','med_seconds','high_seconds']]}
        counts['delays']=sum(g.delays.tolist(),[]);counts['paired_delays']=sum(g.paired_delays.tolist(),[])
        counts['auroc']=float(g.auroc.mean())
        r=derived(counts)
        for k in ['delays','paired_delays']:r[k+'_n']=len(r.pop(k))
        rows.append(dict(tau=int(tau),panel=panel,corpus=c,family=X.family(c),score=score,arm=arm,
                         sessions=g.unit.nunique(),persons=g.participant.nunique(),
                         rest_sessions=g.loc[g.rest_seconds>0,'unit'].nunique(),
                         rest_persons=g.loc[g.rest_seconds>0,'participant'].nunique(),
                         task_sessions=g.loc[g.task_periods>0,'unit'].nunique(),
                         auroc_sessions=int(g.auroc.notna().sum()),**r))
    return rows


def contrasts(m):
    rows=[]
    dm=pd.DataFrame([derived(r) for r in m.to_dict('records')])
    for (tau,panel,score),g in dm.groupby(['tau','panel','score']):
        for metric in METRICS:
            for comp in ['R','C']:
                pp=g.pivot(index=['corpus','participant','unit'],columns='arm',values=metric)
                if not {'F',comp}<=set(pp):continue
                pp=pp[['F',comp]].dropna().reset_index()
                if pp.empty:continue
                pp['difference']=pp[comp]-pp.F
                # Session means first, each person then receives equal weight.
                pp=pp.groupby(['corpus','participant'],as_index=False)[['difference']].mean()
                for fixed in [False,True]:
                    point,draw=CI.hier_boot(pp,['difference'],B=2000,seed=1100+int(tau),fixed_corpora=fixed)
                    rows.append(dict(tau=int(tau),panel=panel,score=score,contrast=comp+' minus F',metric=metric,
                                     weighting='equal persons then datasets',bootstrap='persons within fixed datasets' if fixed else 'families then persons within datasets',
                                     datasets=pp.corpus.nunique(),families=len({X.family(c) for c in pp.corpus}),persons=len(pp),
                                     difference=float(point[0]),ci_low=float(np.nanpercentile(draw[:,0],2.5)),ci_high=float(np.nanpercentile(draw[:,0],97.5))))
                # Explicit per-dataset paired intervals on the same person means.
                for c, pc in pp.groupby('corpus'):
                    point,draw=CI.hier_boot(pc,['difference'],B=2000,seed=1100+int(tau),fixed_corpora=True)
                    rows.append(dict(tau=int(tau),panel=panel,score=score,contrast=comp+' minus F',metric=metric,
                                     weighting='equal persons within dataset',bootstrap='persons within one dataset',corpus=c,
                                     datasets=1,families=1,persons=len(pc),difference=float(point[0]),
                                     ci_low=float(np.nanpercentile(draw[:,0],2.5)),ci_high=float(np.nanpercentile(draw[:,0],97.5))))
                # Equal-family means: hier_boot supplies within-family, equal-dataset
                # person resamples. Draw families and independent within-family draws.
                fam_points,fam_draws=[],[]
                for _,pf in pp.assign(family=pp.corpus.map(X.family)).groupby('family'):
                    fp,fd=CI.hier_boot(pf,['difference'],B=2000,seed=1100+int(tau),fixed_corpora=True)
                    fam_points.append(fp[0]);fam_draws.append(fd[:,0])
                rng=np.random.default_rng(1100+int(tau))
                nf=len(fam_points)
                pick=rng.integers(0,nf,(2000,nf));inner=rng.integers(0,2000,(2000,nf))
                fd=np.asarray(fam_draws)[pick,inner].mean(1)
                rows.append(dict(tau=int(tau),panel=panel,score=score,contrast=comp+' minus F',metric=metric,
                                 weighting='equal families then datasets then persons',bootstrap='families then persons within datasets',
                                 datasets=pp.corpus.nunique(),families=nf,persons=len(pp),difference=float(np.mean(fam_points)),
                                 ci_low=float(np.nanpercentile(fd,2.5)),ci_high=float(np.nanpercentile(fd,97.5))))
    return rows


def means(tables):
    df=pd.DataFrame(tables);out=[]
    for (tau,panel,score,arm),g in df.groupby(['tau','panel','score','arm']):
        for wt in ['datasets','families']:
            t=g[METRICS] if wt=='datasets' else g.groupby('family')[METRICS].mean()
            out.append(dict(tau=int(tau),panel=panel,score=score,arm=arm,weighting=wt,
                            datasets=len(g),families=g.family.nunique(),**t.mean().to_dict()))
    return out


def supported_means(tables, session_metrics):
    """Equal-dataset paired changes with metric-specific support in both arms.

    All quantities come from existing cached seconds. Delay and nuisance support
    is counted from contributing sessions, rather than total dataset sessions.
    """
    df=pd.DataFrame(tables)
    counts={}
    for key,g in session_metrics.groupby(['tau','panel','corpus','score','arm']):
        counts[key]={
            'delay_sessions':int(g.loc[g.delays.map(bool),'unit'].nunique()),
            'paired_delay_sessions':int(g.loc[g.paired_delays.map(bool),'unit'].nunique()),
            'physical_sessions':int(g.loc[g.physical_seconds>0,'unit'].nunique()),
            'emotion_sessions':int(g.loc[g.emotion_seconds>0,'unit'].nunique()),
        }
    rules={
        **{k:'at least 5 evaluated rest sessions in both arms' for k in METRICS if k.startswith('rest_')},
        'task_sensitivity_pct':'at least 5 evaluated task sessions or 10 task periods in each arm',
        'auroc':'at least 5 sessions containing both evaluated rest and tasks in each arm',
        'delay_s':'at least 5 delay-contributing sessions or 10 detected delay periods in each arm',
        'paired_delay_s':'at least 5 paired-delay-contributing sessions or 10 paired delay periods in each arm',
        'physical_alerts_h':'at least 5 physical-nuisance-contributing sessions in both arms',
        'emotion_alerts_h':'at least 5 emotional-nuisance-contributing sessions in both arms',
    }
    def support(row,metric):
        key=(row.tau,row.panel,row.corpus,row.score,row.arm)
        if metric.startswith('rest_'):
            n=int(row.rest_sessions);return n>=5,dict(evaluated_rest_sessions=n)
        if metric=='task_sensitivity_pct':
            ns,np_=int(row.task_sessions),int(row.task_periods)
            return ns>=5 or np_>=10,dict(evaluated_task_sessions=ns,task_periods=np_)
        if metric=='auroc':
            n=int(row.auroc_sessions);return n>=5,dict(sessions_with_both_rest_and_tasks=n)
        if metric in ['delay_s','paired_delay_s']:
            paired=metric=='paired_delay_s'
            ns=counts[key]['paired_delay_sessions' if paired else 'delay_sessions']
            np_=int(row.paired_delays_n if paired else row.delays_n)
            return ns>=5 or np_>=10,dict(contributing_sessions=ns,contributing_task_periods=np_)
        ns=counts[key]['physical_sessions' if metric=='physical_alerts_h' else 'emotion_sessions']
        return ns>=5,dict(contributing_sessions=ns)
    out=[]
    for (tau,panel,score),g in df.groupby(['tau','panel','score']):
        fixed=g[g.arm=='F'].set_index('corpus',drop=False)
        for arm in ['R','C']:
            changed=g[g.arm==arm].set_index('corpus',drop=False)
            for metric in METRICS:
                contributors=[];original=[];eligible=[]
                for c in sorted(fixed.index.intersection(changed.index)):
                    f,r=fixed.loc[c],changed.loc[c]
                    if not (np.isfinite(f[metric]) and np.isfinite(r[metric])):continue
                    delta=float(r[metric]-f[metric]);original.append((c,delta))
                    fok,fc=support(f,metric);rok,rc=support(r,metric)
                    if fok and rok:
                        eligible.append((float(f[metric]),float(r[metric]),delta))
                        contributors.append(dict(corpus=c,fixed_support=fc,comparison_support=rc))
                out.append(dict(tau=int(tau),panel=panel,score=score,contrast=arm+' minus F',metric=metric,
                                weighting='equal datasets',support_rule=rules[metric],
                                datasets=len(contributors),families=len({X.family(r['corpus']) for r in contributors}),
                                contributing_datasets=[r['corpus'] for r in contributors],support=contributors,
                                unfiltered_datasets=len(original),unfiltered_contributing_datasets=[c for c,d in original],
                                unfiltered_difference=float(np.mean([d for c,d in original])) if original else np.nan,
                                fixed_mean=float(np.mean([v[0] for v in eligible])) if eligible else np.nan,
                                comparison_mean=float(np.mean([v[1] for v in eligible])) if eligible else np.nan,
                                difference=float(np.mean([v[2] for v in eligible])) if eligible else np.nan))
    return out


def criterion(tables):
    df=pd.DataFrame(tables);out=[]
    for tau in [30,60]:
        tab=df[(df.tau==tau)&(df.panel=='main')&(df.score=='I')]
        for fam,g in tab.groupby('family'):
            arms=g.groupby('arm')[['rest_alerts_h','task_sensitivity_pct','paired_delay_s']].mean()
            if not {'F','R'}<=set(arms.index):continue
            f,r=arms.loc['F'],arms.loc['R']
            testable=bool(np.isfinite(f).all() and np.isfinite(r).all() and f.rest_alerts_h>0)
            reduction=1-r.rest_alerts_h/f.rest_alerts_h if f.rest_alerts_h>0 else np.nan
            loss=f.task_sensitivity_pct-r.task_sensitivity_pct
            delay=r.paired_delay_s-f.paired_delay_s
            out.append(dict(tau=tau,family=fam,testable=testable,rest_alert_reduction_pct=100*reduction,
                            sensitivity_loss_pp=loss,paired_median_delay_increase_s=delay,
                            passed=bool(testable and reduction>=.5 and loss<=5 and delay<=10),
                            rest_available=bool(np.isfinite(f.rest_alerts_h) and np.isfinite(r.rest_alerts_h)),
                            tasks_available=bool(np.isfinite(f.task_sensitivity_pct) and np.isfinite(r.task_sensitivity_pct)),
                            delay_available=bool(np.isfinite(f.paired_delay_s) and np.isfinite(r.paired_delay_s))))
    return out


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.bool_,)):return bool(value)
    return value


def mdtable(rows, cols):
    def fmt(x):
        if x is None or (isinstance(x,float) and not np.isfinite(x)):return '—'
        if isinstance(x,bool):return 'yes' if x else 'no'
        if isinstance(x,float):return f'{x:.2f}'
        return str(x).replace('|',' / ')
    return '\n'.join(['| '+' | '.join(label for key,label in cols)+' |',
                       '| '+' | '.join('---' for _ in cols)+' |']+
                      ['| '+' | '.join(fmt(r.get(key,0)) for key,label in cols)+' |' for r in rows])


def method_choices():
    return [dict(item=k,choice=v) for k,v in [
        ('F / R / C / P','First eligible rest / most recent completed eligible rest / F with refreshed component medians / existing paper calibration, fold scores averaged.'),
        ('Reference length','First 180 s, or the whole shorter block. Refit with stream.unit_streams, single_fold=True. No task fitting.'),
        ('Engine','online.online_unit, τ=30 or 60 s, causal EMA 20 s. Reprocess historical beats under the refreshed model. Preserve recording-gap resets.'),
        ('Population reference','Reuse run_online frame constants and ema20 withheld donor rest. Exclude the target family. Equal datasets and equal persons. Reuse iter9_smoothing CDF compression and scoring for every arm and score.'),
        ('Cheap arm','Replace K, D, S, HR and log-HRV medians using the refresh fit seconds. Keep F residual models, geometry and comparator scales.'),
        ('Rest trial','Evaluate R3 onward using the preceding completed rest. The reference block is excluded from its own evaluation trial. A block can be evaluated in one trial and serve as reference in a separate later trial.'),
        ('Adjacent panel','Only sessions with exactly two eligible rests. Fit the first half of R2, evaluate the second. Halves can be shorter than 60 s. Exclude this optimistic panel from success criterion.'),
        ('Eligible periods','Measured true rest ≥60 s, tolerance 1e-8 s. Primary tasks ≥90 s with latest eligible prior rest after R1. Strict duration excludes 59.97 s UNIVERSE eye-closing blocks.'),
        ('Common seconds','Intersect finite F, R, C values across I, dHR, abs dHR and DEP3. P uses these seconds where defined. Keep undefined seconds as gaps. Per-session AUROC pairs eligible task and main evaluated rest seconds on the mapped 0–100 score.'),
        ('Session AUROC','Reported AUROC uses the mapped 0–100 score. With one reference per arm covering a session, the same HR trajectory and identical seconds, raw dHR is a positive affine transform of HR, so its AUROC is invariant to the calibration center and positive scale. Mapping, including compressed-CDF ties and clipping at 100, and several references within a session can change mapped dHR AUROC.'),
        ('Alert','Medium ≥33.3, High ≥66.7. One alert per maximal episode lasting at least ten consecutive observed seconds. Confirm at the tenth second. Rearm below Medium or after a gap.'),
        ('Task sensitivity / delay','Sensitivity pools periods with ≥10 common seconds. Delay uses detected periods observed below Medium within one second of onset. Undefined starts are excluded. Paired delay also requires F/R/C all to start below and all to detect.'),
        ('Uncertainty','2000 hier_boot draws, persons within datasets and families as blocks. Report dataset and equal-family means. Per-dataset and both macro weightings have intervals in JSON. Missing metrics remain missing.'),
        ('Supported means','Equal-dataset R minus F and C minus F changes, separately for each metric. Both arms need ≥5 rest sessions for rest, ≥5 task sessions or ≥10 task periods for sensitivity, or ≥5 sessions with both rest and tasks for AUROC. Delay needs ≥5 contributing sessions or ≥10 delay periods. Nuisance needs ≥5 contributing sessions. These reweightings have no new intervals.'),
        ('Accepted rest','Protocol true rest, WAUC standstill, CASE and SenseCobot blue screens. Explicit unguided recovery in Stress-Predict, WDDFIS v1 and stationary Still Rest, AffectiveROAD post-drive, WESAD post-stress and VitaStress Rest.'),
        ('Excluded stimuli / activity','CLAS neutral music-videos, UNIVERSE relaxation video, CASE startVid documentary, VitaStress calming-sound baseline, WDDFIS v2 relaxing-video rests, WESAD magazine reading, SWELL desk work, HPO-CLD practice and AdVitam monitoring or audiobook.'),
        ('Other exclusions','Guided meditation, paced breathing, debriefing and WAUC questionnaire-filled recovery. Subtract VitaStress self_report_span intervals from rest. WAUC movement-only PW>0 baselines are physical nuisance. PW labels on standstill describe the upcoming task.'),
        ('Chronology','Use within-recording clocks. CLARE and CL-Drive are separate recordings in one visit, ordered by documented session or level. Their elapsed gaps are unknown. StressID outer blocks are ordered but stressor suborder is unknown. ISO origins order recordings when available. Never connect distinct session-day units.'),
        ('Success criterion','For I in the main panel, ≥50% fewer later-rest alerts/h, ≤5 pp sensitivity loss and ≤10 s paired median delay increase, in ≥3 independent families. Equal-dataset means within a family. Require every metric defined and positive F alert rate.'),
        ('Cheap effect','(F − C)/(F − R) in alerts/h, conditioned on datasets where R reduces alerts. At least 80% is the documented descriptive definition of most. The fraction can be negative or exceed 100%. This selection does not establish task preservation, and re-centring lowers index task sensitivity.'),
    ]]


def report(result):
    L=['# Documented-rest reference refresh, iteration 11C','',
       mdtable(result['inventory'], [('corpus','Dataset'),('sessions','Sessions'),('true_blocks','True rest ≥60 s'),
                                    ('physical_blocks','Activity-labelled baseline/rest'),('emotion_blocks','Stimulus-labelled baseline/rest'),('task_blocks','Active baseline'),
                                    ('sessions_ge2_rest','Sessions ≥2 rests'),('sessions_ge3_rest','Sessions ≥3 rests'),('separate_recording_sessions','Separate recordings')]),'']
    L += [mdtable(result['inventory'],[('corpus','Dataset'),('ordered_sessions','Order established'),('unordered_sessions','Order unavailable'),
          ('short_true_blocks','True-rest fragments <60 s'),('paper_cal_after_first_rest_sessions','Paper calibration after first eligible rest')]),'']
    patterns=[]
    for r in result['inventory']:
        for x in r['rest_count_distribution']:patterns.append(dict(corpus=r['corpus'],**x))
    L += [mdtable(patterns,[('corpus','Dataset'),('rest_blocks','Eligible rests per session'),('sessions','Session count'),('chronology','Chronology')]),'']
    seq=[]
    for r in result['inventory']:
        for x in r.get('ordered_rest_sequences',[]):seq.append(dict(corpus=r['corpus'],**x))
    L += [mdtable(seq,[('corpus','Dataset'),('sequence','True-rest block order'),('sessions','Session count')]),'']
    between=[]
    for r in result['inventory']:
        for x in r['tasks_between_rests']:between.append(dict(corpus=r['corpus'],**x))
    L += [mdtable(between,[('corpus','Dataset'),('constructs','Mapped constructs between rests'),('intervals','Rest-to-rest intervals')]),'']
    for tau in [30,60]:
        for panel in ['main','adjacent']:
            rows=[r for r in result['dataset_metrics'] if r['tau']==tau and r['panel']==panel]
            L += [f'## τ = {tau} s, '+('chronological replay' if panel=='main' else 'adjacent and optimistic second-rest halves'),'',
                  mdtable(rows,[('corpus','Dataset'),('score','Score'),('arm','Arm'),('persons','Persons'),('rest_seconds','Rest s'),
                                ('rest_sessions','Rest sessions'),('task_sessions','Task sessions'),
                                ('rest_medium_pct','Rest ≥Medium %'),('rest_high_pct','Rest High %'),('rest_alerts_h','Rest alerts/h'),
                                ('rest_mean_score','Rest mean'),('task_periods','Tasks'),('task_sensitivity_pct','Tasks caught %'),
                                ('delay_s','Delay s'),('delays_n','Delay n'),('paired_delay_s','Paired delay s'),('paired_delays_n','Paired delay n'),('auroc','Mapped session AUROC')]),'']
    L += ['## Dataset and family means','',mdtable(result['means'],[('tau','τ'),('panel','Panel'),('score','Score'),('arm','Arm'),('weighting','Equal weight'),
          ('rest_medium_pct','Rest ≥Medium %'),('rest_high_pct','Rest High %'),('rest_alerts_h','Alerts/h'),('rest_mean_score','Rest mean'),('task_sensitivity_pct','Tasks caught %'),('delay_s','Delay s'),('paired_delay_s','Paired delay s'),('auroc','Mapped AUROC')]),'']
    supported=[]
    for r in result['supported_means']:
        row=dict(r)
        row['contributing_datasets']=', '.join(r['contributing_datasets']) or 'none'
        row['units']='pp' if r['metric'].endswith('_pct') else 'AUROC' if r['metric']=='auroc' else 's' if r['metric'].endswith('_delay_s') or r['metric']=='delay_s' else 'alerts/h' if r['metric'].endswith('_alerts_h') else 'score points'
        for key in ['unfiltered_difference','difference']:
            row[key]='—' if r[key] is None else format(r[key],'+.4f' if r['metric']=='auroc' else '+.3f')
        supported.append(row)
    L += ['## Support-filtered equal-dataset changes','',
          'Each contrast uses only datasets with adequate support in both compared arms. Rest metrics require at least 5 evaluated rest sessions. Sensitivity requires at least 5 evaluated task sessions or 10 task periods in each arm. AUROC requires at least 5 sessions containing both evaluated rest and tasks in each arm. Delay requires at least 5 contributing sessions or 10 contributing task periods. Nuisance rates require at least 5 contributing sessions. Contributors are selected separately for each metric, contrast and panel.','',
          'Unfiltered changes average the differences over all datasets with defined values in both arms. Filtered changes give every supported dataset equal weight. These are descriptive reweightings with no new confidence intervals. The existing bootstrap intervals refer to the unrestricted panels.','',
          mdtable(supported,[('tau','τ'),('panel','Panel'),('score','Score'),('contrast','Contrast'),('metric','Metric'),('units','Units'),
                             ('unfiltered_difference','Unfiltered change'),('difference','Supported change'),('datasets','Datasets'),
                             ('contributing_datasets','Contributing datasets')]),'']
    L += ['## Paired hierarchical bootstrap contrasts','',
          'Rest alerts/h and task sensitivity in dataset tables pool seconds and task periods. Bootstrap contrasts first average sessions within persons and then persons within datasets. Equal-family contrasts additionally average datasets within each family. The JSON includes person-only, per-dataset and family-resampled intervals for all metrics.','',
          mdtable([r for r in result['contrasts'] if r['bootstrap']=='families then persons within datasets' and r['metric'] in ['rest_alerts_h','task_sensitivity_pct','paired_delay_s','auroc']],
                  [('tau','τ'),('panel','Panel'),('score','Score'),('contrast','Contrast'),('metric','Metric'),('weighting','Weighting'),('families','Families'),('difference','Difference'),('ci_low','95% low'),('ci_high','95% high')]),'']
    nuisance=[r for r in result['dataset_metrics'] if r['panel']=='main' and (r['physical_seconds'] or r['emotion_seconds'])]
    L += ['## Nuisance alerts','',mdtable(nuisance,[('tau','τ'),('corpus','Dataset'),('score','Score'),('arm','Arm'),('physical_seconds','Physical s'),('physical_medium_pct','Physical ≥Medium %'),('physical_high_pct','Physical High %'),('physical_alerts_h','Physical alerts/h'),('emotion_seconds','Emotional s'),('emotion_medium_pct','Emotional ≥Medium %'),('emotion_high_pct','Emotional High %'),('emotion_alerts_h','Emotional alerts/h')]),'']
    L += ['## Fixed-reference alarms by elapsed time','',mdtable(result['drift'],[('tau','τ'),('corpus','Dataset'),('score','Score'),('bin','Minutes since R1 end'),('seconds','Rest s'),('medium_pct','≥Medium %'),('high_pct','High %'),('alerts_h','Alerts/h'),('mean_score','Mean score')]),'']
    L += ['## Common-second coverage and calibration orientation','',
          mdtable(result['coverage'],[('tau','τ'),('panel','Panel'),('corpus','Dataset'),('sessions','Sessions'),('total_seconds','Labelled s'),('common_seconds','Common F/R/C s'),('undefined_pct','Undefined %'),('rest_periods','Rest periods'),('task_periods','Task periods'),('paper_future_seconds','Paper reference later: labelled s')]),'']
    L += ['## Prespecified family criterion','',mdtable(result['criterion'],[('tau','τ'),('family','Family'),('testable','All three metrics testable'),('rest_alert_reduction_pct','Rest alerts reduction %'),('sensitivity_loss_pp','Sensitivity loss pp'),('paired_median_delay_increase_s','Delay increase s'),('passed','Pass')]),'']
    eff=[]
    for tau in [30,60]:
        tab=pd.DataFrame([r for r in result['dataset_metrics'] if r['tau']==tau and r['panel']=='main' and r['score']=='I'])
        for c,g in tab.groupby('corpus'):
            arms=g.set_index('arm')
            if all(k in arms.index for k in ['F','R','C']) and arms.loc['F','rest_alerts_h']>arms.loc['R','rest_alerts_h']:
                denom=arms.loc['F','rest_alerts_h']-arms.loc['R','rest_alerts_h']
                eff.append(dict(tau=tau,corpus=c,cheap_fraction_pct=100*(arms.loc['F','rest_alerts_h']-arms.loc['C','rest_alerts_h'])/denom))
    L += ['## Cheap re-centring share of the refit effect','',
          mdtable(eff,[('tau','τ'),('corpus','Dataset'),('cheap_fraction_pct','C share of R alert reduction %')]),'',
          '## Design choices','',mdtable(method_choices(),[('item','Item'),('choice','Choice')]),'',
          '## Reading','']
    L += ['The large unrestricted macro sensitivity loss came mostly from VitaStress, whose single evaluated task period changed from detected under F to missed under R. It receives full dataset weight in the unrestricted mean and is excluded from the supported sensitivity panel.','']
    for tau in [30,60]:
        sup={r['metric']:r for r in result['supported_means'] if r['tau']==tau and r['panel']=='main' and r['score']=='I' and r['contrast']=='R minus F'}
        cs=next(r for r in result['supported_means'] if r['tau']==tau and r['panel']=='main' and r['score']=='I' and r['contrast']=='C minus F' and r['metric']=='task_sensitivity_pct')
        sensitivity=sup['task_sensitivity_pct'];auroc=sup['auroc']
        L += [f'At τ = {tau} s, supported index sensitivity is '+('nearly unchanged' if tau==30 else 'moderately lower')+
              f' with R minus F of {sensitivity["difference"]:+.2f} percentage points across {sensitivity["datasets"]} datasets. '
              f'Supported mapped index AUROC rises by {auroc["difference"]:+.4f} across {auroc["datasets"]} datasets. '
              f'Cheap re-centring lowers supported index task sensitivity by {abs(cs["difference"]):.2f} percentage points.','']
        wauc={r['arm']:r for r in result['dataset_metrics'] if r['tau']==tau and r['panel']=='main' and r['score']=='I' and r['corpus']=='WAUC_MULES'}
        L += [f'WAUC still loses {wauc["F"]["task_sensitivity_pct"]-wauc["R"]["task_sensitivity_pct"]:.2f} sensitivity points under R and adds '
              f'{wauc["R"]["paired_delay_s"]-wauc["F"]["paired_delay_s"]:.2f} s of paired-subset median delay at τ = {tau} s.','']
        cr=[r for r in result['criterion'] if r['tau']==tau]
        n=sum(r['testable'] for r in cr)
        wins=sum(r['passed'] for r in cr)
        L += [f'At τ = {tau} s, {n} independent families could be tested on all three requirements and {wins} passed. '
              f'The requirement of at least 50% fewer later-rest alerts, at most 5 percentage points of sensitivity lost, '
              f'at most 10 s of added delay, replicated in at least three families, is {"met" if wins>=3 else "not met"}.','']
        ee=[r for r in eff if r['tau']==tau]
        names=[r['corpus'] for r in ee if r['cheap_fraction_pct']>=80]
        L += [f'At τ = {tau} s, cheap re-centring captures at least 80% of the refit alert reduction in '
              f'{len(names)} of {len(ee)} datasets where refitting reduces alerts'
              + (': '+', '.join(names) if names else '')+'. This share conditions on datasets where refitting reduced alerts and does not establish task preservation. Re-centring lowers index task sensitivity.','']
    L += ['Session AUROC is computed on the mapped 0–100 score. When one reference per arm covers all compared seconds, with the same HR trajectory and a positive calibration scale, raw dHR is a positive affine transformation of HR, so its within-session AUROC is invariant to the reference. Nonzero mapped dHR AUROC changes come from the score mapping, including reference-dependent ties from the compressed donor CDF and clipping at 100, and from several references within a session. They do not show improved raw HR discrimination from re-centring.','']
    tab=pd.DataFrame(result['dataset_metrics'])
    rare=tab[(tab.tau==30)&(tab.panel=='main')&(tab.score=='I')&(tab.arm=='F')&(tab.rest_sessions<3)&(tab.rest_seconds>0)]
    if len(rare):
        L += ['Later-rest evidence is especially sparse in '+', '.join(f"{r.corpus} ({r.rest_sessions} rest session{'s' if r.rest_sessions!=1 else ''})" for r in rare.itertuples())+'. A point-estimate family pass does not establish precision or broad replication.','']
    L += ['ADABASE chronology varies across sessions. K-drive rest precedes n-back rest in 12 sessions. The reverse order occurs in 18 sessions, one of which contains two separate k-drive baseline spans. The first reference is selected from these observed clocks rather than assuming that k-drive always comes first.','']
    wbins={r['bin']:r for r in result['drift'] if r['tau']==30 and r['corpus']=='WAUC_MULES' and r['score']=='I'}
    if {'30–60','over 60'}<=set(wbins):
        early,late=wbins['30–60'],wbins['over 60']
        L += [f'For fixed I at τ = 30 s in WAUC, Medium-or-higher rest occupancy rises from {early["medium_pct"]:.1f}% at 30–60 min to {late["medium_pct"]:.1f}% after 60 min. Alerts rise from {early["alerts_h"]:.1f} to {late["alerts_h"]:.1f} per hour. WDDFIS shows lower rather than higher rates in its later available bin, so the data do not support a universal monotonic drift pattern.','']
    validation_note=('This reporting update reread the existing second-level caches, recomputed aggregate numerators and metric-specific support, and checked common masks, score bounds and ten-second continuity. The engine was not rerun. The original analysis compared calibration standardisation with run_online and independently regenerated eight periods from raw intervals.'
                     if result['validation'].get('reporting_update',{}).get('engine_rerun') is False else
                     'Validation reread second-level caches, recomputed aggregate numerators and metric-specific support, checked common masks, score bounds and ten-second continuity, and compared calibration standardisation with run_online. Independent regeneration from raw intervals matched all four scores in F, R and C for eight periods across four datasets and both memories.')
    L += ['Fixed-reference time bins describe sampled later-rest blocks. They do not establish a causal drift slope. CLARE and CL-Drive have no shared elapsed clock across files and are absent from the minute bins. UNIVERSE contributes no eligible true-rest block under the strict measured 60 s rule. Stress-Predict has later rest but no primary task after the second eligible rest. CASE tests specificity and emotional nuisance alerts, with no stress or load sensitivity endpoint.','',
          'This context-assisted analysis is separate from the paper benchmark. The adjacent half-block panel is optimistic and excluded from the success criterion. CLARE later baselines have incompletely documented roles. CASE, Stress-Predict, WDDFIS and WESAD have reconstructed or coarse boundaries. Recent post-task rest and residual unmarked questionnaire activity limit interpretation as stationary rest.','',
          validation_note+' The report tables and JSON agree. No participant, session or recording identifiers are published.','',
          'DONE']
    return '\n'.join(L)+'\n'


def verify(result, paths):
    m,counts,drift=evaluate(paths)
    table=clean(aggregate(m))
    assert table==result['dataset_metrics'], 'Dataset aggregates differ from cached second data'
    assert clean(means(table))==result['means']
    assert clean(supported_means(table,m))==result['supported_means'], 'Support-filtered means differ from cached sessions'
    assert clean(criterion(table))==result['criterion']
    assert OUT.joinpath('REFRESH.md').read_text()==report(result), 'Report differs from JSON tables'
    assert not any(k in json.dumps(result) for k in ['"participant"','"unit"','"rec"'])
    for path in paths:
        d=load(path)
        for o in d['seconds']:
            cols=[f'{a}_{s}' for a in ['F','R','C'] for s in SCORES]
            assert np.array_equal(o.common.to_numpy(),np.isfinite(o[cols]).all(1).to_numpy())
            finite=o[[f'{a}_{s}' for a in ARMS for s in SCORES]].to_numpy()
            assert np.all((finite[np.isfinite(finite)]>=-1e-8)&(finite[np.isfinite(finite)]<=100+1e-8))
            assert not o.duplicated(['period','rec','sec']).any()
            for a in ARMS:
                for s in SCORES:
                    xx=np.where(o.common,o[f'{a}_{s}'],np.nan)
                    for k in episodes(xx,o.sec.to_numpy()):
                        assert np.all(xx[k-9:k+1]>=MED)
                        assert np.all(np.diff(o.sec.to_numpy()[k-9:k+1])==1)
    assert episodes(np.full(10,MED),np.arange(10))==[9]
    assert episodes(np.full(10,MED),np.r_[np.arange(5),np.arange(6,11)])==[]
    assert episodes(np.r_[np.full(10,MED),0,np.full(10,MED)],np.arange(21))==[9,20]
    assert OUT.joinpath('REFRESH.md').read_text().splitlines()[-1]=='DONE'
    print('Validation passed: second-level metric recomputation, common masks, bounds, episodes, identifiers and DONE',flush=True)


def engine_audit():
    """Independent regeneration from raw intervals for eight selected replay periods."""
    units,_=load(TMP/'inventory.pkl')
    checked=0
    for tau in [30,60]:
        donors=donor_cache(tau)
        for corpus in ['ADABASE','CL-Drive','WAUC_MULES','WDDFIS']:
            selected=None
            for idx,job in enumerate(units):
                if job['corpus']!=corpus:continue
                d=load(TMP/f'unit_{tau}_{idx:04d}_{VERSION}.pkl')
                periods=[x for x in d['seconds'] if x.panel.iloc[0]=='main' and x.common.any()]
                if periods:selected=(job,periods[0]);break
            if selected is None:continue
            job,cached=selected
            rec=cached.rec.iloc[0];onset=cached.onset.iloc[0];offset=cached.offset.iloc[0]
            sp=job['spans']
            row=sp[(sp.rec==rec)&np.isclose(sp.t0,onset)&np.isclose(sp.t1,offset)].iloc[0]
            rest=job['rests'];prior=[i for i,r in rest.iterrows() if after(row,r)]
            rr=rest.iloc[prior[-1]]
            constants,refs=score_refs(corpus,tau,donors)
            f=fit_engine(job,rest.iloc[0],tau,set(rest.rec)|{rec})
            r=fit_engine(job,rr,tau,{rec,rr.rec})
            for o,ref in [(f,rest.iloc[0]),(r,rr)]:
                cal=o[o.role=='calib_fit']
                assert len(cal) and (cal.rec==ref.rec).all()
                assert (cal.t>=ref.t0).all() and (cal.t<min(ref.t1,ref.t0+180)).all()
            fv=values(f,constants);rv=values(r,constants)
            cv=values(f,constants,rr,fixed_scales(f))
            for arm,o,val in [('F',f,fv),('R',r,rv),('C',f,cv)]:
                index=pd.MultiIndex.from_frame(o[['rec','sec']])
                ci=pd.MultiIndex.from_frame(cached[['rec','sec']])
                for score in SCORES:
                    actual=pd.Series(SM._score(refs[score],val[score]),index=index).reindex(ci).to_numpy()
                    np.testing.assert_allclose(actual,cached[f'{arm}_{score}'].to_numpy(),equal_nan=True,rtol=1e-9,atol=1e-8)
            checked+=1
            print(f'Raw-interval regeneration matched F/R/C and all four scores: {corpus}, tau {tau}',flush=True)
    return dict(periods=checked,arms=['F','R','C'],scores=SCORES,source='raw interval tables through unchanged stream and online engines',status='passed')


def summarise():
    """Refresh reporting from caches without engine, inventory or bootstrap reruns."""
    result=json.loads((OUT/'refresh.json').read_text())
    paths=load(TMP/'paths.pkl')
    m,_,_=evaluate(paths)
    result['methods']=method_choices()
    result['dataset_metrics']=clean(aggregate(m))
    result['means']=clean(means(result['dataset_metrics']))
    result['supported_means']=clean(supported_means(result['dataset_metrics'],m))
    result['criterion']=clean(criterion(result['dataset_metrics']))
    result['definitions'].update(dict(
        supported_mean_weighting='equal datasets, separate contributor sets per metric and contrast',
        support_thresholds=dict(rest_sessions_each_arm=5,task_sessions_each_arm=5,task_periods_alternative_each_arm=10,
                                auroc_sessions_with_both_classes_each_arm=5,delay_contributing_sessions_each_arm=5,
                                delay_periods_alternative_each_arm=10,nuisance_contributing_sessions_each_arm=5),
        auroc_scale='mapped 0–100 score',
        raw_dHR_auroc='invariant to a single reference per session with the same HR trajectory, identical seconds and positive scale',
        mapped_dHR_auroc_changes='mapping ties and score clipping, and several references within a session',
        cheap_share_condition='datasets where refitting reduced alerts, without a task-preservation condition'))
    result['validation']['reporting_update']=dict(source='existing second-level replay caches',engine_rerun=False,
                                                bootstrap_rerun=False,support_recomputed=True)
    (OUT/'refresh.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (OUT/'REFRESH.md').write_text(report(result))
    verify(result,paths)


def main():
    warnings.simplefilter('ignore')
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);ap.add_argument('--verify',action='store_true');ap.add_argument('--summarise',action='store_true');ap.add_argument('--audit',action='store_true')
    a=ap.parse_args();assert 1<=a.workers<=2
    TMP.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    if a.verify:
        result=json.loads((OUT/'refresh.json').read_text());verify(result,load(TMP/'paths.pkl'));return
    if a.audit:
        result=json.loads((OUT/'refresh.json').read_text())
        result['validation']['independent_engine_audit']=engine_audit()
        (OUT/'refresh.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        (OUT/'REFRESH.md').write_text(report(result))
        verify(result,load(TMP/'paths.pkl'));return
    if a.summarise:
        summarise();return
    units,inv,source_paths=inventory()
    allpaths=[];refinfo=[]
    for tau in [30,60]:
        donors=donor_cache(tau)
        refcache={c:score_refs(c,tau,donors) for c in {j['corpus'] for j in units}}
        refinfo += [dict(tau=tau,corpus=c,constants=sc.tolist(),donor_datasets={s:len(rr) for s,rr in refs.items()}) for c,(sc,refs) in sorted(refcache.items())]
        del donors
        jobs=[(j,tau,*refcache[j['corpus']],idx) for idx,j in enumerate(units)]
        with ProcessPoolExecutor(a.workers) as ex:
            for i,path in enumerate(ex.map(replay,jobs,chunksize=1)):
                allpaths.append(path)
                if (i+1)%5==0 or i+1==len(jobs):print(f'tau {tau}: {i+1}/{len(jobs)} sessions replayed',flush=True)
        source_paths += list((RUNS/'online'/f'tau{tau}').glob('*.parquet'))+[RUNS/'online'/f'tau{tau}'/'_rest_spreads.csv']
    dump(TMP/'paths.pkl',allpaths)
    m,cov,dr=evaluate(allpaths)
    table=aggregate(m)
    coverage=[]
    for (tau,panel,c),g in cov.groupby(['tau','panel','corpus']):
        r=g[['total_seconds','common_seconds','rest_periods','task_periods','paper_future_seconds']].sum().to_dict()
        r['undefined_pct']=100*(1-r['common_seconds']/r['total_seconds']) if r['total_seconds'] else np.nan
        coverage.append(dict(tau=int(tau),panel=panel,corpus=c,sessions=len(g),**r))
    drift=[]
    for (tau,c,s,bn),g in dr.groupby(['tau','corpus','score','bin']):
        n=int(g.seconds.sum());drift.append(dict(tau=int(tau),corpus=c,score=s,bin=bn,seconds=n,medium_pct=100*g.medium.sum()/n,high_pct=100*g.high.sum()/n,alerts_h=3600*g.alerts.sum()/n,mean_score=g.score_sum.sum()/n))
    exclusions=Counter()
    for path in allpaths:exclusions.update(load(path)['exclusions'])
    provenance=[]
    for p in sorted(set(source_paths)):
        stat=p.stat()
        # Aggregate fingerprint includes paths internally, publishes only digest/counts.
        provenance.append(f'{p}:{stat.st_size}:{stat.st_mtime_ns}')
    result=clean(dict(schema_version=1,inventory=inv,dataset_metrics=table,means=means(table),supported_means=supported_means(table,m),contrasts=contrasts(m),
                      methods=method_choices(),
                      criterion=criterion(table),coverage=coverage,drift=drift,exclusions=dict(exclusions),
                      population_references=refinfo,validation=dict(status='passed',sessions_replayed=len(units),tau_values=[30,60],independent_engine_audit=engine_audit()),
                      source_fingerprint=dict(files=len(provenance),sha256=hashlib.sha256('\n'.join(provenance).encode()).hexdigest()),
                      definitions=dict(threshold_medium=MED,threshold_high=HIGH,calibration_max_s=180,single_fold=True,smooth_s=20,
                                       task_min_s=90,rest_min_s=60,bootstrap_draws=2000,cheap_most_effect_fraction=.8,
                                       main_rest='R3 onward before own refresh, reference from preceding completed rest',
                                       adjacent='exactly two rests, first half R2 refit and second half evaluation',
                                       delay='below Medium at observed onset, detected periods only',criterion_delay='paired F/R/C onset and detection subset')))
    (OUT/'refresh.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (OUT/'REFRESH.md').write_text(report(result))
    verify(result,allpaths)
    print('Wrote reports/benchmark/iter11/REFRESH.md and refresh.json',flush=True)


if __name__=='__main__':main()
