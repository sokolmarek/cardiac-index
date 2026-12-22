"""Extended index I+ as evaluated in the paper (NumPy and SciPy, no learned coefficients).
Pass the index I and exactly the same calibration and valid intervals.
Each clip is (closing_times_s, RR_seconds, uninterrupted_run_ids).
Use absolute times within each recording. Keep gaps, invalid-beat boundaries
and recording boundaries. The numerical scale differs from the index I.
The package offers the same formula as cardiac_index.extended_index.
"""
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from typing import NamedTuple

class Reference(NamedTuple):
    baseline: np.ndarray
    paths: tuple
    origin: np.ndarray

def _features(clip):
    t,x,s=map(np.asarray,clip)
    if x.ndim!=1 or x.shape!=t.shape or x.shape!=s.shape:
        raise ValueError('Three equal length vectors required')
    if not (np.isfinite(x).all() and (x>0).all() and np.isfinite(t).all() and (np.diff(t)>0).all()):
        raise ValueError('Positive finite RR and increasing time required')
    ok=(s[:-1]==s[1:])&(np.abs(np.diff(t)-x[1:])<.005)
    tri=ok[1:]&ok[:-1]
    y=np.log(x)
    a=np.diff(y)
    vals=[60/x.mean() if len(x) else np.nan,np.nan,np.nan]
    if len(x)>=10 and tri.sum()>=5:
        vals[1]=np.log(.003+np.mean(abs(a[ok])))
        vals[2]=np.mean((a[:-1]*a[1:]<0)[tri])
    paths=np.empty((0,6))
    if len(x)>=6:
        rows=np.lib.stride_tricks.sliding_window_view(y,6)
        paths=rows[np.lib.stride_tricks.sliding_window_view(ok,5).all(axis=1)]
    return np.array(vals),paths

def _views(x):
    def norm(a):return a/(.002+np.mean(abs(a)))
    return norm(x-x.mean(axis=1,keepdims=True)),norm(np.diff(x,axis=1))

def _distance(cur,rest,self_compare=False):
    total=[]
    for a,b in zip(cur,rest):
        d=cdist(a,b,'cityblock')/a.shape[1]
        if self_compare:np.fill_diagonal(d,np.inf)
        total.append(np.log(.05+d.min(axis=1)).mean())
    return np.asarray(total)

def reference(rest_windows,rest_sequences=None):
    """rest_windows: nonempty iterable of calibration clips, one per window.
    rest_sequences: union of calibration intervals, once per recording, each
    a single clip. This avoids repeating beats from overlapping windows.
    For a single calibration window the union may be omitted.
    """
    clips=list(rest_windows)
    if not clips:raise ValueError('Missing reference')
    if rest_sequences is None:
        if len(clips)!=1:raise ValueError('Provide the deduplicated calibration sequences')
        rest_sequences=clips
    a=np.stack([_features(c)[0] for c in clips])
    if not np.isfinite(a).any(axis=0).all():raise ValueError('Insufficient calibration')
    x=np.vstack([_features(c)[1] for c in rest_sequences])
    views=_views(x) if len(x)>=12 else ()
    return Reference(np.nanmedian(a,axis=0),views,_distance(views,views,True))

def score(index,clip,ref,*,corroborate=False):
    """Return (score, motifs_used). Too few paths disables the path terms.
    Set corroborate=True for the exploratory rate correction."""
    values,x=_features(clip)
    h,f,t=values-ref.baseline
    if not np.isfinite([index,h,f,t]).all():return np.nan,False
    enough=bool(ref.paths) and len(x)>=12
    change=_distance(_views(x),ref.paths)-ref.origin if enough else np.zeros(2)
    raw=np.arcsinh(index/np.sqrt(3))+max(0,np.tanh(6*t))+4*change.sum()+np.clip((h-2)/4,0,2)
    activity=max(min(max(h/22,2*f),10*t),min(h/40,2+10*t))
    result=raw-expit(10*(activity-1))*max(0,raw-2)
    if corroborate:result-=np.clip((h-2)/4,0,2)*max(0,-np.tanh(change[1]))
    return result,enough
