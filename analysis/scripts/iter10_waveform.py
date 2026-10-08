"""Iteration 10B waveform extraction and paired evaluation. Only new outputs are written.

Run --validate first, inspect the scratch plots, then run --reuse. One process,
three numerical thread limits set to one, per-recording beat and per-corpus
window checkpoints. No source stores or existing analyses are changed.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['TMPDIR'] = 'runs/tmp'
os.environ['MPLCONFIGDIR'] = 'runs/iter10_waveform/scratch/mpl'
import argparse
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, periodogram

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
import xeval as X
import rest_scale as RS
from src.cardiac_index import metrics as M
from src.data import tier_s_access as A
from iter9_multimodal import read_channel, aligned, md_table

OUT = Path('runs/iter10_waveform')
REPORT = REPO / 'reports/benchmark/iter10/WAVEFORM.md'
SCRATCH = OUT / 'scratch'
STORE = REPO / 'data/processed'
BEATS = REPO / 'data/derived/beats_v2'
HEAD = [c for c in X.CONDS if X.headline(c)]
CORPORA = HEAD + ['CASE', 'CLAS', 'K-EmoCon', 'PPG-DaLiA', 'StressID', 'SWELL', 'WAUC_MULES']
assert len(HEAD) == 18
FEATURES = {'ppg_log_amplitude': -1, 'ppg_rise_time': -1,
            'ecg_log_t_amplitude': -1, 'ecg_breathing_rate': 1}
META = ['corpus', 'participant', 'unit', 'channel', 'fold', 'rec', 't0', 'role', 'construct', 'site', 'modality']
B = 2000
PAIR_MAP = {}
for _group in json.loads((REPO/'data/manifests/splits/SUITE_v18.json').read_text()).get('cross_corpus_person_groups',{}).values():
    for _pair in _group.get('pairs',[]):
        for _corpus in _group.get('corpora',[]):
            PAIR_MAP[(_corpus,_pair[_corpus])] = 'shared:' + _pair['person_id']

def person_key(c, p):
    return PAIR_MAP.get((c,p), c + ':' + p)

VERSION = 'waveform-v2'


def save_json(path, value):
    # Strict JSON without NaN or Infinity.
    def clean(v):
        if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [clean(x) for x in v]
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (float, np.floating)): return float(v) if np.isfinite(v) else None
        if isinstance(v, np.bool_): return bool(v)
        return v
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2))
    tmp.replace(path)


def site_name(s):
    s = str(s).lower()
    for name in ('finger', 'wrist', 'chest', 'ear', 'forehead'):
        if name in s: return name
    return s


def inventory_corpus(c):
    """Inventory every Tier S cardiac waveform, including unselected leads."""
    man = pd.read_parquet(BEATS / c / '_manifest.parquet')
    raw = X.raw('paper3', 60, c, False)
    used = set(raw.channel) if raw is not None else set()
    rows = []
    for p in sorted((STORE / c / 'signals').glob('**/channels.parquet')):
        rel = str(p.parent.relative_to(STORE / c / 'signals'))
        meta = pd.read_parquet(p)
        if meta.empty or 'kind' not in meta: continue
        for ch, g in meta[meta.kind.isin(['ecg', 'ppg', 'bvp'])].groupby('channel_id'):
            r = g.iloc[0]
            proc = sorted({str(x) for v in g.release_processing for x in v})
            beat = man[(man.rec == rel) & (man.ch == ch)]
            rates = sorted(set(pd.to_numeric(g.rate_observed_hz,errors='coerce').dropna().round(6)))
            rate_text=','.join(map(str,rates))
            if not rates:
                doc=sorted(set(pd.to_numeric(g.rate_documented_hz,errors='coerce').dropna().round(6)))
                rate_text=(','.join(map(str,doc))+' (documented)') if doc else 'unknown'
                if int(g.n_samples.max())==0: rate_text+=' (no samples)'
            note = 'Gain control not documented. Relative amplitude remains exploratory.'
            if 'Empatica' in str(r.device):
                note = 'Proprietary processed E4 BVP. Adaptive gain unknown. Empirical variability checked before evaluation.'
            elif 'z_scored' in proc:
                note = 'Released z score and moving average filtering. Constant gain cancels in log departures. Normalization span unknown.'
            elif 'filtered' in proc:
                note = 'Release filtered. Passband/gain effects may affect morphology. Adaptive gain not documented.'
            rows.append(dict(corpus=c, rec=rel, channel=ch, kind=r.kind, site=site_name(r.site),
                site_detail=str(r.site), device=str(r.device), fs_hz=rate_text,
                tier_kind=str(r.tier_kind), processing=','.join(proc) or 'none declared',
                units=str(r.units), alignment=','.join(sorted(set(g.alignment_status))),
                present_segments=int((g.channel_state == 'present').sum()),
                stored_beats=bool(not beat.empty and (beat.status == 'ok').any()),
                benchmark_channel=ch in used, amplitude_note=note))
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f'{c}_inventory.parquet', index=False)
    return df


def robust_reject(a):
    s = pd.Series(a)
    med = s.rolling(11, center=True, min_periods=5).median().to_numpy()
    # MAD is computed about the same local median, rather than a second smooth.
    sd = s.rolling(11, center=True, min_periods=5).apply(
        lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))), raw=True).to_numpy()
    return (np.isfinite(a) & (a > 0) & np.isfinite(sd)
            & (np.abs(a - med) <= 5 * np.maximum(sd, np.maximum(np.abs(med) * 1e-8, 1e-12))))


def signal_blocks(t, x, fs):
    ok = np.isfinite(x)
    breaks = np.r_[True, np.diff(t) > 1.5 / fs]
    starts = np.flatnonzero(ok & (np.r_[True, ~ok[:-1]] | breaks))
    ends = np.flatnonzero(ok & (np.r_[~ok[1:], True] | np.r_[breaks[1:], True])) + 1
    return [(i, j) for i, j in zip(starts, ends) if j - i >= 3 * fs]


def extract_segment(t, x, fs, bt, run, kind):
    """Filters never cross masked samples, clock gaps or release segments."""
    y = np.full(len(x), np.nan)
    yt = np.full(len(x), np.nan) if kind == 'ecg' else None
    high = 40 if kind == 'ecg' else 8
    if not np.isfinite(fs) or fs <= 2 * high: return pd.DataFrame(), None
    for i, j in signal_blocks(t, x, fs):
        a = sosfiltfilt(butter(4, [0.5, high], btype='bandpass', fs=fs, output='sos'), x[i:j])
        edge = int(np.ceil(fs))
        y[i + edge:j - edge] = a[edge:-edge]
        if kind == 'ecg':
            a = sosfiltfilt(butter(4, [0.5, 15], btype='bandpass', fs=fs, output='sos'), x[i:j])
            yt[i + edge:j - edge] = a[edge:-edge]
    # Infer ECG lead polarity from anchored deflections without any task labels.
    probe = []
    if kind == 'ecg':
        for b in bt[::max(1, len(bt)//500)]:
            i,j = np.searchsorted(t, [b - .05, b + .05])
            v = y[i:j]
            if len(v) and np.isfinite(v).all(): probe.append(v[np.argmax(np.abs(v))])
    polarity = -1 if probe and np.median(probe) < 0 else 1
    rows = []
    for k, b in enumerate(bt):
        if k == 0 or run[k] != run[k-1]: continue
        rr = b - bt[k-1]
        if not .3 <= rr <= 2: continue
        r = dict(t=float(b), run_id=int(run[k]), rr=float(rr), amplitude=np.nan,
                 rise_time=np.nan, t_signed=np.nan, peak_t=np.nan, foot_t=np.nan,
                 baseline=np.nan, qrs_onset=np.nan, t_peak_t=np.nan, t_baseline=np.nan)
        rows.append(r)
        margin = .15 if kind != 'ecg' else .05
        i,j = np.searchsorted(t, [b-margin,b+margin])
        if j <= i or not np.isfinite(y[i:j]).all(): continue
        peak = i + np.argmax(y[i:j] if kind != 'ecg' else polarity*y[i:j])
        if kind != 'ecg':
            lo = np.searchsorted(t, t[peak]-.4*rr)
            v = y[lo:peak+1]
            if len(v) < 2 or not np.isfinite(v).all(): continue
            foot = lo + np.argmin(v)
            r.update(amplitude=float(y[peak]-y[foot]), rise_time=float(t[peak]-t[foot]),
                     peak_t=float(t[peak]), foot_t=float(t[foot]))
        else:
            # QRS onset = last 10%-height crossing in R's preceding 120 ms.
            lo = np.searchsorted(t, t[peak]-.12)
            if peak-lo < 3 or not np.isfinite(y[lo:peak+1]).all(): continue
            v = polarity*y[lo:peak+1]
            pre = np.median(v[:max(1,int(.02*fs))])
            crossed = np.flatnonzero(v <= pre + .1*(v[-1]-pre))
            onset = lo + (crossed[-1] if len(crossed) else 0)
            bi,bj = np.searchsorted(t, [t[onset]-.1,t[onset]])
            if bj-bi < .08*fs or not np.isfinite(y[bi:bj]).all(): continue
            base = np.median(y[bi:bj])
            r.update(amplitude=float(polarity*(y[peak]-base)), peak_t=float(t[peak]),
                     baseline=float(base), qrs_onset=float(t[onset]))
            # Same baseline interval on the T-filtered signal. Exclude next QRS.
            end = t[peak]+.45
            if k+1 < len(bt) and run[k+1] == run[k]: end = min(end,bt[k+1]-.08)
            ti,tj = np.searchsorted(t,[t[peak]+.15,end])
            if tj-ti >= .05*fs and np.isfinite(yt[ti:tj]).all() and np.isfinite(yt[bi:bj]).all():
                tv = yt[ti:tj]-np.median(yt[bi:bj])
                r['t_signed'] = float(tv[np.argmax(np.abs(tv))])
                r['t_peak_t'] = float(t[ti+np.argmax(np.abs(tv))])
                r['t_baseline'] = float(np.median(yt[bi:bj]))
    d = pd.DataFrame(rows)
    if len(d):
        if kind != 'ecg':
            keep = np.zeros(len(d),bool)
            for _, idx in d.groupby('run_id').indices.items():
                keep[idx] = robust_reject(d.amplitude.to_numpy()[idx])
            d.loc[~keep,['amplitude','rise_time']] = np.nan
            d.loc[d.rise_time <= 0,'rise_time'] = np.nan
        else: d.loc[d.amplitude <= 0,'amplitude'] = np.nan
    return d, (y, yt)


def plot_beats(c, ch, t, x, filt, d, name, preferred):
    if d.empty or filt is None: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid = d[np.isfinite(d.amplitude)&(d.t>=preferred)&(d.t<preferred+60)]
    if len(valid) < 8: return
    anchor = valid.iloc[4].t
    lo,hi = anchor-1.5,anchor+3
    sl = (t>=lo)&(t<=hi)
    fig,ax = plt.subplots(2,1,figsize=(11,6),sharex=True)
    ax[0].plot(t[sl]-anchor,x[sl],lw=.7)
    ax[0].set_ylabel('released signal')
    ax[1].plot(t[sl]-anchor,filt[0][sl],lw=.8,label='PPG 0.5–8 / ECG 0.5–40 Hz')
    if filt[1] is not None: ax[1].plot(t[sl]-anchor,filt[1][sl],lw=.8,label='T 0.5–15 Hz')
    for r in d[(d.t>=lo)&(d.t<=hi)].itertuples():
        ax[1].axvline(r.t-anchor,color='gray',alpha=.3)
        ii=np.searchsorted(t,r.peak_t)
        if ii<len(t): ax[1].plot(r.peak_t-anchor,filt[0][ii],'ro',ms=4)
        if np.isfinite(r.foot_t):
            ii=np.searchsorted(t,r.foot_t); ax[1].plot(r.foot_t-anchor,filt[0][ii],'go',ms=4)
        elif np.isfinite(r.qrs_onset): ax[1].axvline(r.qrs_onset-anchor,color='green',alpha=.3)
        if np.isfinite(r.t_peak_t):
            ax[1].plot(r.t_peak_t-anchor,r.t_signed+r.t_baseline,'mo',ms=4)
    ax[1].legend();ax[1].set_xlabel('seconds from stored beat');fig.suptitle(f'{c} {ch} {name}')
    fig.tight_layout();fig.savefig(SCRATCH/f'{c}_{ch}_{name}.png',dpi=130);plt.close(fig)


def beat_coverage(d, col, t0, W):
    v = d[(d.t>=t0)&(d.t<t0+W)]
    q = v[np.isfinite(v[col])]
    if len(q)<10 or len(q)<.7*len(v): return None
    if q.t.iloc[-1]-q.t.iloc[0]<.7*W: return None
    if np.max(np.diff(np.r_[t0,q.t.to_numpy(),t0+W]))>2.5: return None
    return q


def window_values(d,t0,W,kind):
    out = dict.fromkeys(FEATURES,np.nan)
    out.update(ecg_r_log_amplitude=np.nan,ecg_t_signed=np.nan, valid_beats=0)
    if d.empty: return out
    q = beat_coverage(d,'amplitude',t0,W)
    if q is not None:
        out['valid_beats']=len(q)
        if kind=='ppg':
            out['ppg_log_amplitude']=float(np.log(np.median(q.amplitude)))
            qr=beat_coverage(d,'rise_time',t0,W)
            if qr is not None: out['ppg_rise_time']=float(np.median(qr.rise_time))
        else:
            out['ecg_r_log_amplitude']=float(np.log(np.median(q.amplitude)))
            # 4 Hz series, detrended spectrum. Never bridge a gap > 2.5 s.
            grid=np.arange(t0,t0+W,.25)
            support=(grid>=q.t.iloc[0])&(grid<=q.t.iloc[-1])
            if support.sum()>=.7*len(grid):
                vals=np.interp(grid[support],q.t,q.amplitude)
                f,p=periodogram(vals,fs=4,window='hann',detrend='linear',nfft=4096)
                band=(f>=.1)&(f<=.5)
                peak=f[band][np.argmax(p[band])]
                if peak*(grid[support][-1]-grid[support][0])>=4 and np.ptp(vals)>1e-12:
                    out['ecg_breathing_rate']=float(peak*60)
    qt=beat_coverage(d,'t_signed',t0,W) if kind=='ecg' else None
    if qt is not None: out['ecg_t_signed']=float(np.median(qt.t_signed))
    return out


def extract_corpus(c, reuse=True, plots=False):
    done=OUT/f'{c}_complete.json'
    if reuse and done.exists() and json.loads(done.read_text()).get('version')==VERSION:
        print(f'reused {c}',flush=True);return
    errors=[];stats=[]
    raw={W:X.raw('paper3',W,c,False).reset_index(drop=True) for W in (30,60)}
    frames={W:r[META].copy() for W,r in raw.items()}
    for d in frames.values():
        for f in list(FEATURES)+['ecg_r_log_amplitude','ecg_t_signed','valid_beats']: d[f]=np.nan
    man=pd.read_parquet(BEATS/c/'_manifest.parquet')
    seen=0
    combined=pd.concat(list(raw.values()),ignore_index=True)
    for (rel,ch),g in combined.groupby(['rec','channel'],sort=False):
        fp=OUT/'beats'/c/rel/f'{ch}.parquet'
        kind=str(g.modality.iloc[0])
        if kind not in ('ecg','ppg'): continue
        try:
            if reuse and fp.exists():
                d=pd.read_parquet(fp)
            else:
                meta=pd.read_parquet(STORE/c/'signals'/rel/'channels.parquet')
                if meta.empty or 'channel_id' not in meta:
                    raise ValueError('recording has no Tier S channels')
                chosen=meta[(meta.channel_id==ch)&(meta.channel_state=='present')&meta.alignment_status.map(aligned)]
                bm=man[(man.rec==rel)&(man.ch==ch)&(man.status=='ok')]
                if chosen.empty or bm.empty:
                    errors.append(dict(corpus=c,rec=rel,channel=ch,reason='no aligned present channel or no successful beat manifest'))
                    d=pd.DataFrame()
                else:
                    beats=pd.read_parquet(BEATS/c/rel/f'{ch}.parquet')
                    chunks=[]
                    for _,seg in chosen.groupby('segment_id',sort=False):
                        t,x,fs=read_channel(STORE/c/'signals'/rel,seg)
                        use=(beats.t>=t[0])&(beats.t<=t[-1])
                        dd,filt=extract_segment(t,x,fs,beats.loc[use,'t'].to_numpy(),beats.loc[use,'run_id'].to_numpy(),kind)
                        if len(dd): chunks.append(dd)
                        if plots:
                            for label,role in [('calibration','calib_fit'),('task','cond')]:
                                starts=g.loc[(g.role==role)&(g.t0>=t[0])&(g.t0+30<=t[-1]),'t0']
                                if len(starts) and not (SCRATCH/f'{c}_{ch}_{label}.png').exists():
                                    plot_beats(c,ch,t,x,filt,dd,label,float(starts.iloc[0]))
                    d=pd.concat(chunks,ignore_index=True).sort_values('t') if chunks else pd.DataFrame()
                fp.parent.mkdir(parents=True,exist_ok=True)
                d.to_parquet(fp,index=False)
            if not d.empty:
                stats.append(dict(corpus=c,channel=ch,rec=rel,beats=len(d),valid_amplitude=int(d.amplitude.notna().sum()),
                    valid_t=int(d.t_signed.notna().sum())))
            for W in (30,60):
                rg=raw[W][(raw[W].rec==rel)&(raw[W].channel==ch)]
                vals={s:window_values(d,float(s),W,kind) for s in rg.t0.unique()}
                if len(rg):
                    for f in list(FEATURES)+['ecg_r_log_amplitude','ecg_t_signed','valid_beats']:
                        frames[W].loc[rg.index,f]=[vals[s][f] for s in rg.t0]
            seen+=1
            if seen%10==0: print(f'{c}: {seen} recording/channel groups',flush=True)
        except (OSError, ValueError, A.NoTimeAxis, A.TimeAxisMismatch) as exc:
            errors.append(dict(corpus=c,rec=rel,channel=ch,reason=type(exc).__name__,detail=str(exc)))
    for W,d in frames.items():
        # Fix T polarity using only the person's calibration-window median.
        centers=d[d.role=='calib_fit'].groupby(M.KEYS).ecg_t_signed.median()
        sign=np.sign(centers.reindex(pd.MultiIndex.from_frame(d[M.KEYS])).to_numpy())
        amp=d.ecg_t_signed.to_numpy()*sign
        d['ecg_log_t_amplitude']=np.log(np.where(amp>0,amp,np.nan))
        d.to_parquet(OUT/f'{c}_W{W}.parquet',index=False)
    save_json(OUT/f'{c}_errors.json',errors);save_json(OUT/f'{c}_beat_qc.json',stats)
    save_json(done,dict(version=VERSION,windows={str(W):len(d) for W,d in frames.items()},errors=len(errors)))
    print(f'completed extraction {c}: {len(errors)} exclusions/errors',flush=True)


def departures(df):
    cal=df[df.role=='calib_fit'].groupby(M.KEYS)[list(FEATURES)].median()
    centers=cal.reindex(pd.MultiIndex.from_frame(df[M.KEYS])).to_numpy()
    return pd.DataFrame(df[list(FEATURES)].to_numpy()-centers,index=df.index,columns=FEATURES)


def donor_table(frames):
    rows={}
    for c,d in frames.items():
        if c not in HEAD: continue
        dep=departures(d)
        rest=d[M.KEYS].join(dep).loc[d.role=='rest'].groupby(M.KEYS)
        n=rest[list(FEATURES)].count()
        sp=(rest[list(FEATURES)].quantile(.75)-rest[list(FEATURES)].quantile(.25))/1.349
        rows[c]=sp.where((n>=RS.MIN_REST)&(sp>1e-9)).median()
    return pd.DataFrame(rows).T


def evaluate(W):
    X.SCALE_TAG=None;X.FAMILY_EXCLUDE=True;M.SCALE_MODE='global';M.CENTER_C0=0
    frames={c:pd.read_parquet(OUT/f'{c}_W{W}.parquet') for c in CORPORA}
    spreads=donor_table(frames);spreads.to_parquet(OUT/f'donor_spreads_W{W}.parquet')
    rows=[];constants=[];available=[];variability=[]
    for c,df in frames.items():
        donor=spreads.loc[[o for o in spreads.index if X.donor(o,c)]]
        sigma=donor.median()
        dep=departures(df)
        scaled=dep.divide(sigma).multiply(pd.Series(FEATURES))
        raw=X.raw('paper3',W,c,False).reset_index(drop=True)
        pd.testing.assert_frame_equal(df[META],raw[META],check_dtype=False)
        for f in FEATURES:
            constants.append(dict(W=W,corpus=c,feature=f,sigma=sigma[f],
                donors=donor.index[donor[f].notna()].tolist(),
                families=sorted({X.family(o) for o in donor.index[donor[f].notna()]})))
        for ch,g in df.groupby('channel',sort=False):
            z=X.load_z('paper3',W,c,False).reset_index(drop=True).loc[g.index].copy()
            I=RS.index(z,'paper3',W,c)
            hr=z.hrv_hr.to_numpy(float)
            # Audit raw amplitude variation and held-out rest/task shifts before AUROC interpretation.
            physical=g.drop_duplicates(['rec','t0','role','construct'])
            for (role,con),pg in physical.groupby(['role','construct'],sort=False):
                a=pg.ppg_log_amplitude
                within=pg.groupby('unit').ppg_log_amplitude
                iqr=within.quantile(.75)-within.quantile(.25)
                variability.append(dict(W=W,corpus=c,channel=ch,site=site_name(g.site.iloc[0]),role=role,
                    construct=con,finite_windows=int(a.notna().sum()),
                    units=int(pg.loc[pg.ppg_log_amplitude.notna()].unit.nunique()),
                    log_amplitude_iqr=float(a.quantile(.75)-a.quantile(.25)),
                    median_within_unit_log_iqr=float(iqr.median()),
                    varying_units=int((iqr>1e-6).sum()),
                    median_log_departure=float(dep.loc[pg.index,'ppg_log_amplitude'].groupby(pg.unit).median().median())))
            for feat in FEATURES:
                v=scaled.loc[g.index,feat].to_numpy(float)
                available.append(dict(W=W,corpus=c,channel=ch,site=site_name(g.site.iloc[0]),feature=feat,
                    observed_windows=int(g[feat].notna().sum()),finite_windows=int(np.isfinite(v).sum()),
                    calibration_windows=int(g.loc[g.role=='calib_fit',feat].notna().sum()),
                    rest_windows=int(np.sum(np.isfinite(v)&(g.role=='rest').to_numpy()))))
                if not np.isfinite(v).any(): continue
                cons=X.CONDS[c].get('primary',[]) or sorted(set(g.loc[g.role=='cond','construct']))
                # CLAS also supplies stress, though neither contrast has held-out rest at these lengths.
                if c=='CLAS': cons=['load','stress']
                for con in cons:
                    take=(g.role=='rest')|((g.role=='cond')&(g.construct==con))
                    mask=take.to_numpy()&np.isfinite(v)&np.isfinite(I)&np.isfinite(hr)
                    d=g.loc[mask].copy().reset_index(drop=True)
                    if d.empty: continue
                    d['y']=(d.role=='cond').astype(int)
                    vs=v[mask]; ii=I[mask]; hh=hr[mask]
                    for keys,idx in d.groupby(M.KEYS,sort=False).indices.items():
                        gg=d.iloc[idx];y=gg.y.to_numpy();a=vs[idx];i=ii[idx];h=hh[idx]
                        if len(np.unique(y))<2: continue
                        design=np.c_[np.ones(len(h)),h,np.abs(h)]
                        def residual(s):
                            return s-design@np.linalg.lstsq(design,s,rcond=None)[0] if len(s)>=6 else np.full(len(s),np.nan)
                        fusion=(np.sqrt(3)*i+a)/2
                        scores={'I':i,'signed':a,'absolute':np.abs(a),'I + feature':fusion,
                            'signed residual':residual(a),'absolute residual':residual(np.abs(a)),
                            'I residual':residual(i),'I + feature residual':residual(fusion)}
                        r=dict(W=W,corpus=c,headline=c in HEAD,construct=con,site=site_name(gg.site.iloc[0]),
                            channel=ch,unit=keys[1],fold=keys[3],participant=gg.participant.iloc[0],feature=feat,
                            rest_windows=int((y==0).sum()),task_windows=int((y==1).sum()))
                        for name,s in scores.items(): r[name]=M._auc(y,s) if np.isfinite(s).all() else np.nan
                        for label,yy in [('rest',0),('task',1)]:
                            keep=y==yy
                            r[f'corr_{label}']=float(np.corrcoef(a[keep],h[keep])[0,1]) if keep.sum()>=4 and np.std(a[keep])>0 and np.std(h[keep])>0 else np.nan
                        rows.append(r)
        print(f'evaluated W{W} {c}',flush=True)
    fold=pd.DataFrame(rows)
    fold.to_parquet(OUT/f'fold_results_W{W}.parquet',index=False)
    ids=['W','corpus','headline','construct','site','channel','unit','participant','feature']
    scores=['I','signed','absolute','I + feature','signed residual','absolute residual','I residual','I + feature residual','corr_rest','corr_task']
    unit=fold.groupby(ids,as_index=False)[scores+['rest_windows','task_windows']].mean()
    unit.to_parquet(OUT/f'unit_results_W{W}.parquet',index=False)
    save_json(OUT/f'scale_constants_W{W}.json',constants)
    pd.DataFrame(available).to_parquet(OUT/f'availability_W{W}.parquet',index=False)
    pd.DataFrame(variability).to_parquet(OUT/f'ppg_variability_W{W}.parquet',index=False)
    return unit,constants,available,variability


def bootstrap(g, rng):
    """Persons resampled jointly within a family, including genuine shared people.

    Datasets remain fixed in the final mean. Every sampled person retains all
    units. For families containing several datasets the union of person keys is
    resampled and each dataset mean uses its own retained unit denominator.
    """
    arrays=[]
    for fam,fg in g.groupby(g.corpus.map(X.family)):
        fg=fg.copy()
        fg['delta']=fg['I + feature']-fg.I
        fg['person_key']=[person_key(c,p) for c,p in zip(fg.corpus,fg.participant)]
        persons=sorted(set(fg.person_key))
        n=len(persons)
        sums=[];counts=[]
        for c,cg in fg.groupby('corpus'):
            agg=cg.groupby('person_key').delta.agg(['sum','count']).reindex(persons,fill_value=0)
            sums.append(agg['sum'].to_numpy());counts.append(agg['count'].to_numpy())
        sums=np.array(sums);counts=np.array(counts)
        accepted=[]
        while sum(len(v) for v in accepted)<B:
            draws=rng.multinomial(n,np.full(n,1/n),size=B)
            denom=draws@counts.T
            ok=(denom>0).all(axis=1)
            accepted.append((draws[ok]@sums.T)/denom[ok])
        family_draws=np.concatenate(accepted,axis=0)[:B]
        arrays.extend(family_draws[:,j] for j in range(family_draws.shape[1]))
    delta=np.mean([gg['I + feature'].mean()-gg.I.mean() for _,gg in g.groupby('corpus')])
    bs=np.mean(arrays,axis=0)
    return float(delta),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))


def summarize(unit):
    rng=np.random.default_rng(100010)
    rows=[]
    for scope,take in [('headline',unit.headline),('additional',~unit.headline)]:
        uu=unit[take]
        if uu.empty: continue
        for grouping in [('construct','feature'),('construct','site','feature')]:
            for keys,g in uu.groupby(list(grouping)):
                r=dict(zip(grouping,keys));r['site']=r.get('site','all sites');r['scope']=scope
                r['W']=int(g.W.iloc[0]);r['datasets']=g.corpus.nunique();r['persons']=len({person_key(c,p) for c,p in zip(g.corpus,g.participant)})
                r['units']=g[['corpus','unit']].drop_duplicates().shape[0]
                # Average channels per unit before averaging units. No duplicate channel weighting.
                ids=['corpus','participant','unit']
                numeric=['I','signed','absolute','I + feature','signed residual','absolute residual','I residual','I + feature residual','corr_rest','corr_task']
                av=g.groupby(ids,as_index=False)[numeric].mean()
                for score in numeric:r[score]=float(av.groupby('corpus')[score].mean().mean())
                r['delta'],r['lo'],r['hi']=bootstrap(av,rng)
                rows.append(r)
    dataset=[]
    for keys,g in unit.groupby(['W','corpus','headline','construct','site','channel','feature']):
        r=dict(zip(['W','corpus','headline','construct','site','channel','feature'],keys))
        for s in ['I','signed','absolute','I + feature','signed residual','absolute residual','I residual','I + feature residual','corr_rest','corr_task']:r[s]=float(g[s].mean())
        r['units']=g.unit.nunique();r['persons']=g.participant.nunique();r['delta'],r['lo'],r['hi']=bootstrap(g,rng)
        r['rest_windows']=float(g.rest_windows.sum());r['task_windows']=float(g.task_windows.sum())
        dataset.append(r)
    return rows,dataset


def synthetic_validation():
    fs=256.;t=np.arange(0,90,1/fs);bt=np.arange(1.,89.,1.);run=np.zeros(len(bt),int)
    x=np.sin(2*np.pi*t)
    d,_=extract_segment(t,x,fs,bt,run,'ppg')
    assert len(d)>70 and d.amplitude.notna().sum()>70
    # Both amplitude and rise time invariant to constant offset/gain (log amplitude shifts).
    d2,_=extract_segment(t,3*x+17,fs,bt,run,'ppg')
    ok=d.amplitude.notna()&d2.amplitude.notna()
    assert np.allclose(d2.loc[ok,'amplitude'],3*d.loc[ok,'amplitude'],rtol=1e-7)
    assert np.allclose(d2.loc[ok,'rise_time'],d.loc[ok,'rise_time'])
    bad=np.ones(50);bad[25]=100
    assert not robust_reject(bad)[25]
    y=np.ones(20);y[5:8]=np.nan
    assert all(not (i<5 and j>8) for i,j in signal_blocks(np.arange(20)/4,y,4))
    # Known 0.25 Hz amplitude modulation should yield 15 breaths/minute.
    tt=np.arange(0,60,.8)
    edr=pd.DataFrame({'t':tt,'amplitude':2+.3*np.sin(2*np.pi*.25*tt),'t_signed':.2,'rr':.8})
    rate=window_values(edr,0,60,'ecg')['ecg_breathing_rate']
    assert abs(rate-15)<.2,rate
    # Four-cycle gate rejects 0.10 Hz breathing in W30.
    tt=np.arange(0,30,.8);edr=pd.DataFrame({'t':tt,'amplitude':2+.3*np.sin(2*np.pi*.10*tt),'t_signed':.2,'rr':.8})
    assert not np.isfinite(window_values(edr,0,30,'ecg')['ecg_breathing_rate'])
    save_json(SCRATCH/'synthetic_validation.json',dict(gain_offset_invariance=True,hampel_outlier=True,gap_filtering=True,edr_15_bpm=rate,four_cycle_gate=True))


def write_report(summary,datasets,constants,availability,variability,inventories,elapsed):
    inv=pd.concat(inventories,ignore_index=True)
    # Collapse metadata repeats across recordings while retaining every distinct channel/setup.
    cols=['corpus','channel','kind','site','device','fs_hz','processing','alignment','stored_beats','benchmark_channel']
    audit=inv.groupby(cols,dropna=False).size().reset_index(name='recordings')
    extraction=[]
    all_errors=[]
    for c in CORPORA:
        done=json.loads((OUT/f'{c}_complete.json').read_text())
        errs=json.loads((OUT/f'{c}_errors.json').read_text())
        all_errors.extend(errs)
        extraction.append(dict(corpus=c,version=done['version'],W30_windows=done['windows']['30'],W60_windows=done['windows']['60'],exclusions_or_errors=len(errs)))
    payload=dict(extraction=extraction,exclusions_or_errors=all_errors,protocol_version=VERSION,tag='paper3',windows=[30,60],directions=FEATURES,
        donor_pool=HEAD,family_exclusion=True,bootstrap=dict(draws=B,seed=100010,cluster='person within family, shared persons joined, fixed dataset set'),
        summary=summary,per_dataset=datasets,scale_constants=constants,availability=availability,
        ppg_amplitude_variability=variability,channel_audit=audit.to_dict('records'),
        amplitude_notes=inv[['corpus','channel','amplitude_note']].drop_duplicates().to_dict('records'),
        elapsed_seconds=elapsed)
    save_json(REPORT.parent/'waveform.json',payload)
    ss=pd.DataFrame(summary);dd=pd.DataFrame(datasets)
    lines=['# Waveform components alongside the cardiac index','', '## Raw-channel audit','',
        'All 18 headline datasets and the seven additional datasets were audited across all Tier S recordings. Sampling rates are observed stored rates in Hz unless marked documented. Channels without samples are identified explicitly. Each row is a distinct channel/setup. Stored beats indicates a successful beats_v2 manifest entry. Benchmark channel identifies streams used in paper3. Only channels with their own stored beats and exact matching benchmark windows enter extraction.', '',md_table(audit),'',
        'Every extracted feature uses the waveform that supplied that channel’s benchmark beat times. No ECG beat times are substituted for PPG. Unaligned segments are excluded as in iteration 9, including MAUS PixArt wrist PPG. Additional unselected ECG leads and optical wavelengths remain audit entries only. Device sites come from Tier S metadata, with chest, finger and wrist normalized for grouping.', '',
        'Empatica describes its exported BVP as the output of a proprietary combination of green and red optical measurements. A calibrated pulse-volume amplitude or absence of adaptive gain cannot be established from this export. [Empatica signal documentation](https://www.empatica.com/blog/decoding-wearable-sensor-signals-what-to-expect-from-your-e4-data/) supports treating E4 amplitude as an exploratory signal feature. The empirical rest/task audit below checks variability rather than claiming that all changes are vascular.', '',
        'Simultaneous_CogPhysLoad’s first four ECG channels are moving-average filtered and z-score normalized in the release. The selected Faros filtered channel is one of these. A constant multiplicative normalization cancels in log departures, but the unknown normalization span and smoothing remain limitations. Raw ECG copies are present but do not have matching stored beat series. [PhysioNet release documentation](https://www.physionet.org/content/simultaneous-measurements/1.0.0/) documents the processing.', '',
        md_table(inv[['corpus','channel','amplitude_note']].drop_duplicates()), '',
        '## Prespecified extraction and evaluation','',
        'Filters are fourth-order Butterworth zero-phase filters at native sample rates. PPG uses 0.5–8 Hz. Each stored peak is refined within ±0.15 s, then the foot is the preceding minimum within 0.4 of its stored RR interval. Pulse amplitude is peak minus foot and rise time is their elapsed time. Beats beyond five local robust SDs from an 11-beat centered median are rejected. Robust SD is 1.4826 times the local MAD. Filters operate separately on each release segment and contiguous finite sample block, with one second removed at each edge. No masked samples or clock gaps are bridged.', '',
        'ECG R amplitude uses 0.5–40 Hz, a peak refinement within ±0.05 s and lead polarity inferred from anchored waveform deflections without labels. QRS onset is operationally the last 10%-height crossing in the preceding 120 ms. Baseline is the median of the 100 ms preceding onset. T deflection is the largest absolute baseline-relative 0.5–15 Hz deflection 150–450 ms after R, truncated 80 ms before the next stored R to exclude its QRS. The sign comes only from that unit/fold’s calibration-window median. Opposite-sign window medians are unavailable on the log scale. R amplitude is cached as the breathing input and a diagnostic, with no extra standalone R component because no R-amplitude direction was specified.', '',
        'Window features use the median beat amplitude and median rise time. Amplitudes are logged before calibration centering. At least ten accepted beats, 70% accepted beats, 70% time-span coverage and no accepted-beat gap longer than 2.5 s are required independently for each feature. ECG breathing uses linear interpolation of positive R amplitudes to 4 Hz within accepted support, a Hann-windowed linearly detrended spectrum and the largest 0.1–0.5 Hz peak. The detected peak must have at least four cycles in the observed support. Zero padding locates the spectral peak but does not create extra cycles or frequency resolution.', '',
        'Directions are fixed as PPG amplitude down, PPG rise time down, T amplitude down and breathing rate up. A feature is centered on its unit/channel/fold calibration median and divided by the median donor-dataset rest spread. Each dataset spread is the median unit/channel/fold IQR/1.349 with at least four finite held-out rest windows. Donors are exactly the 18 headline datasets, excluding the entire target family with xeval.donor. No target-family fallback is used. The original index uses rest_scale.index with its existing cardiac donor pool.', '',
        'Each panel compares I, signed feature, absolute feature and (sqrt(3) I + signed feature)/2 on the same finite windows. Heart-rate-adjusted scores regress each score on an intercept, calibrated dHR and absolute dHR within the evaluated unit/channel/fold, using both classes without labels in fitting. The resulting AUROC is descriptive adjustment and is not a supervised held-out prediction estimate. Correlations are Pearson correlations of signed scaled departures with dHR, separately in rest and task. Folds are averaged first, then channels within units, units within datasets and datasets equally within construct and site. Dataset tables retain individual channels.', '',
        f'Intervals use {B} persons-resampled bootstrap draws within each dataset family, carrying all sessions/units together, then averaging paired fusion differences over the fixed datasets. Families with several datasets resample their union of people, preserving the paired-person dependence and retaining each dataset’s own denominator. Draws missing every person of a dataset are redrawn. Dataset families are excluded from scale donors. Persons are keyed by corpus to avoid documented opaque-ID collisions. The seven declared CLARE/CL-Drive pairs are merged using SUITE_v18 person groups for resampling and person counts. The intervals do not include uncertainty from estimating donor constants or selecting this extension on the existing benchmark.', '',
        '## Coverage and empirical amplitude check','',
        md_table(pd.DataFrame(extraction)), '',
        'The following coverage counts describe extracted windows before task/rest class matching. Full channel-by-feature availability, donor constants, finite rest counts and error details are in waveform.json and cached tables.', '',
        md_table(pd.DataFrame(availability).groupby(['W','corpus','feature'],as_index=False)[['observed_windows','finite_windows','calibration_windows','rest_windows']].sum()), '',
        'The PPG audit below is computed on W60 physical benchmark windows. Repeated cross-fitting representations are removed for raw variability. Within-unit log IQR and median calibration-centered departure show whether the exported amplitude varies at rest and in tasks. A nonzero within-unit IQR rules out exact constant-amplitude normalization in the retained windows. It cannot distinguish physiology from motion, contact or adaptive gain.', '']
    vv=pd.DataFrame(variability)
    vv=vv[(vv.W==60)&(vv.finite_windows>0)]
    lines += [md_table(vv.drop(columns=['W'])),'','## Dataset-balanced results','',
        'Headline results and additional datasets are kept separate. SWELL compares pressured work against active neutral work, so it is an additional work-condition contrast rather than resting stress detection. CASE has emotion labels and PPG-DaLiA has physical/other labels, so neither contributes to stress/load headline means. CLAS has held-out rest at W30 but none at W60. K-EmoCon has no held-out rest at either length and cannot supply detection AUROCs. Their extraction and calibration coverage are still reported.', '']
    for W in (30,60):
        for scope in ('headline','additional'):
            s=ss[(ss.W==W)&(ss.scope==scope)]
            if s.empty:continue
            cols=['construct','site','feature','datasets','persons','I','signed','absolute','I + feature','delta','lo','hi']
            lines += [f'### W{W} {scope}','',md_table(s[cols]),'']
    lines += ['## Information beyond heart rate','',
        'All residual AUROCs and correlations below use the same unit/channel/fold joint window masks as their raw panels. Residual fits require at least six joint windows. Groups below that count have unavailable residual AUROCs and are omitted from residual means. The displayed dataset counts describe the raw panels. Correlations are averaged within units and equally across datasets. Rest correlations can be absent when fewer than four rest windows pass.', '',
        md_table(ss[['W','scope','construct','site','feature','datasets','corr_rest','corr_task','signed residual','absolute residual','I residual','I + feature residual']]), '',
        '## Individual datasets and sites','']
    for W in (30,60):
        lines += [f'### W{W}','',md_table(dd[dd.W==W][['corpus','construct','site','channel','feature','units','persons','I','signed','absolute','I + feature','delta','lo','hi','signed residual','absolute residual','corr_rest','corr_task']]),'']
    lines += ['## Conclusion','']
    best=ss[(ss.scope=='headline')&(ss.site=='all sites')&(ss.construct=='load')&(ss.feature=='ecg_breathing_rate')].set_index('W')
    a,b=best.loc[30],best.loc[60]
    lines += [f"ECG-derived breathing adds a modest load signal at W30. Its dataset-balanced gain is {a.delta:+.3f} [{a.lo:+.3f}, {a.hi:+.3f}], compared with {b.delta:+.3f} [{b.lo:+.3f}, {b.hi:+.3f}] at W60. No headline construct/site mean reaches +0.03 AUROC. The prescribed signed amplitude and rise-time fusions generally reduce performance, so there is no supported broadly transferable waveform component to add to the toolkit from this experiment.", '',
        "Chest ECG breathing and ADABase finger PPG amplitude are the strongest dataset-specific candidates for an optional extension. The table below identifies every headline dataset gain of at least +0.03. Positive intervals support ADABase breathing at both lengths, CLARE breathing at W30, MAUS breathing at W60 and ADABase finger amplitude at both lengths. WESAD wrist amplitude improves at W60 on only four units, with an interval crossing zero and signed residual AUROC below chance. That result provides little support for a wrist amplitude component.", '',
        "Waveform departures nevertheless contain descriptive information beyond heart rate. Absolute T-amplitude departures yield load residual AUROCs of about 0.65 at both lengths, and absolute PPG amplitude/rise-time departures also retain discrimination on some subsets. Signed ADABase finger amplitude and chest breathing retain residual discrimination in the datasets with positive fusion intervals. These findings motivate independent sensor-specific replication. They do not justify changing the prespecified signs, adopting an untested absolute-amplitude fusion or treating proprietary BVP amplitude as calibrated vasoconstriction."]
    winners=dd[(dd.headline)&(dd.delta>=.03)]
    lines += ['', 'Individual headline datasets with at least +0.03 paired gain:', '',md_table(winners[['W','corpus','site','channel','feature','delta','lo','hi','signed residual','absolute residual']]), '',
        'A raw fusion gain does not alone demonstrate information beyond heart rate. Signed/absolute residual AUROCs and their matched residual index comparisons are supplied above. A residual AUROC above 0.5 is descriptive evidence of discrimination after the stated adjustment, with no residual-specific confidence interval or multiple-comparison claim. Wrist E4 amplitude remains a device-dependent processed-signal marker rather than a verified vasoconstriction measure.', '',
        '## Limitations and reproduction','',
        'MAUS wrist alignment is unverified. VerBIO may borrow calibration across days, and some auxiliary calibration windows fall outside aligned signal support. ADABase has long baseline-to-task delays and order confounds. Simultaneous_CogPhysLoad has fixed task order, exercise carryover and spoken answers during load. DMDT signals may contain unexplained plateaus. A 70% beat gate cannot remove every morphology artifact, and fixed QRS/T windows are approximate delineations. An R-amplitude spectral peak is a breathing proxy and was not validated against an independent respiration channel here. Four-cycle gating reduces W30 breathing coverage, especially for slow breathing. Differences between W30 and W60 also reflect changed masks.', '',
        'The analysis is exploratory on the existing benchmark. Equal weights can hurt strong cardiac baselines or amplify weak donor scales. Sites and devices are confounded with datasets. Person intervals keep datasets fixed and cannot establish transfer to new corpora. Exact donor lists, scales, unit/fold AUROCs, beat QC and exclusions are cached for inspection.', '',
        'Validation used MAUS finger PPG and Simultaneous_CogPhysLoad before full extraction. Beat plots and synthetic checks are in the scratch directory. Validation covered local peak/foot ordering, constant gain and offset invariance, Hampel rejection, masked-gap filtering, a 15 breaths/minute amplitude modulation and the four-cycle gate. Final checks verify benchmark-row identity, family exclusion, score bounds, paired bootstrap means and exact DONE formatting.', '',
        '```bash', 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=runs/tmp python scripts/iter10_waveform.py --validate',
        'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=runs/tmp python scripts/iter10_waveform.py --reuse', '```','',
        f'One process was used. Per-recording beat tables and per-corpus W30/W60 feature tables allow resumption. Cached artifacts and plots are under {OUT}. Extraction exclusions and QC are saved per corpus. This invocation took {elapsed:.1f} seconds. Earlier checkpoint extraction and pilot validation are excluded from this timing.', '', 'DONE']
    report=('\n'.join(lines)+'\n').replace(';', ',')
    assert ';' not in report
    REPORT.write_text(report)


def validate_final():
    """Independent reconstruction of alignment, scaling and one paired AUROC."""
    from sklearn.metrics import roc_auc_score
    X.SCALE_TAG=None
    X.FAMILY_EXCLUDE=True
    M.SCALE_MODE='global'
    M.CENTER_C0=0
    payload=json.loads((REPORT.parent/'waveform.json').read_text())
    checked=0
    for W in (30,60):
        frames={c:pd.read_parquet(OUT/f'{c}_W{W}.parquet') for c in CORPORA}
        for c,d in frames.items():
            raw=X.raw('paper3',W,c,False).reset_index(drop=True)
            pd.testing.assert_frame_equal(d[META],raw[META],check_dtype=False)
            feats=['ppg_log_amplitude','ppg_rise_time','ecg_t_signed','ecg_r_log_amplitude','ecg_breathing_rate']
            repeated=d.groupby(['rec','channel','t0'])[feats].nunique(dropna=False)
            assert (repeated<=1).all().all(),(c,W)
            assert d.ecg_breathing_rate.dropna().between(6,30).all()
            checked+=1
        scales=[r for r in payload['scale_constants'] if r['W']==W]
        spread=pd.read_parquet(OUT/f'donor_spreads_W{W}.parquet')
        for r in scales:
            assert all(X.donor(o,r['corpus']) for o in r['donors'])
            v=spread.loc[[c for c in spread.index if X.donor(c,r['corpus'])],r['feature']].median()
            if r['sigma'] is None:assert not np.isfinite(v)
            else:assert np.isclose(v,r['sigma'])
        # Recompute raw rest spread directly for a clean PPG donor.
        d=frames['MAUS'];d=d[(d.channel=='inf_ppg')&(d.role=='rest')]
        sp=[]
        for _,g in d.groupby(M.KEYS):
            a=g.ppg_log_amplitude.dropna().to_numpy()
            if len(a)>=4:
                sd=(np.quantile(a,.75)-np.quantile(a,.25))/1.349
                if sd>1e-9:sp.append(sd)
        assert np.isclose(np.median(sp),spread.loc['MAUS','ppg_log_amplitude'])
        fold=pd.read_parquet(OUT/f'fold_results_W{W}.parquet')
        aucs=fold[['I','signed','absolute','I + feature','signed residual','absolute residual','I residual','I + feature residual']]
        assert ((aucs>=0)&(aucs<=1)|aucs.isna()).all().all()
        pick=fold[(fold.corpus=='MAUS')&(fold.channel=='inf_ppg')&(fold.feature=='ppg_log_amplitude')].iloc[0]
        d=frames['MAUS'];d=d[(d.unit==pick.unit)&(d.channel==pick.channel)&(d.fold==pick.fold)]
        center=d.loc[d.role=='calib_fit','ppg_log_amplitude'].median()
        sigma=next(r['sigma'] for r in scales if r['corpus']=='MAUS' and r['feature']=='ppg_log_amplitude')
        a=-(d.ppg_log_amplitude.to_numpy()-center)/sigma
        z=X.load_z('paper3',W,'MAUS',False).reset_index(drop=True).loc[d.index]
        ii=RS.index(z,'paper3',W,'MAUS')
        take=(d.role=='rest')|((d.role=='cond')&(d.construct=='load'))
        mask=take.to_numpy()&np.isfinite(a)&np.isfinite(ii)&np.isfinite(z.hrv_hr.to_numpy())
        y=(d.role.to_numpy()[mask]=='cond').astype(int)
        assert np.isclose(roc_auc_score(y,ii[mask]),pick.I)
        fusion=(np.sqrt(3)*ii[mask]+a[mask])/2
        assert np.isclose(roc_auc_score(y,fusion),pick['I + feature'])
        # Construct/site summary and its paired change from cached unit rows.
        units=pd.read_parquet(OUT/f'unit_results_W{W}.parquet')
        for r in payload['summary']:
            if r['W']!=W:continue
            g=units[(units.construct==r['construct'])&(units.feature==r['feature'])&
                (units.headline==(r['scope']=='headline'))]
            if r['site']!='all sites':g=g[g.site==r['site']]
            av=g.groupby(['corpus','unit'])[['I','I + feature']].mean().groupby('corpus').mean()
            delta=(av['I + feature']-av.I).mean()
            assert np.isclose(delta,r['delta'])
            assert r['lo']<=r['hi']
    assert REPORT.read_text().splitlines()[-1]=='DONE'
    assert ';' not in REPORT.read_text()
    assert len(payload['extraction'])==25
    validation=dict(benchmark_tables=checked,row_identity=True,physical_window_repeatability=True,
        family_exclusion=True,donor_scale_reconstruction=True,paired_auroc_reconstruction=True,
        auc_bounds=True,summary_pairing=True,report_last_line='DONE',
        synthetic=json.loads((SCRATCH/'synthetic_validation.json').read_text()))
    save_json(OUT/'validation.json',validation)
    payload['validation']=validation
    save_json(REPORT.parent/'waveform.json',payload)
    print('Final independent validation passed',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--validate',action='store_true')
    ap.add_argument('--reuse',action='store_true')
    ap.add_argument('--evaluate-only',action='store_true')
    ap.add_argument('--corpora',nargs='+')
    a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);SCRATCH.mkdir(exist_ok=True)
    start=time.monotonic()
    warnings.filterwarnings('ignore',message='Mean of empty slice')
    if a.validate:
        synthetic_validation()
        for c in ('MAUS','Simultaneous_CogPhysLoad'):
            extract_corpus(c,a.reuse,True)
        print('VALIDATION EXTRACTION COMPLETE. Inspect scratch plots before full run.',flush=True);return
    corpora=a.corpora or CORPORA
    if not a.evaluate_only:
        for c in corpora:
            if not (OUT/f'{c}_inventory.parquet').exists():inventory_corpus(c)
            extract_corpus(c,a.reuse)
    if a.corpora:return
    summary=[];datasets=[];constants=[];availability=[];variability=[]
    for W in (30,60):
        unit,cc,aa,vv=evaluate(W);ss,dd=summarize(unit)
        summary+=ss;datasets+=dd;constants+=cc;availability+=aa;variability+=vv
    inventories=[pd.read_parquet(OUT/f'{c}_inventory.parquet') for c in CORPORA]
    write_report(summary,datasets,constants,availability,variability,inventories,time.monotonic()-start)
    validate_final()
    print('DONE',flush=True)


if __name__=='__main__':main()
