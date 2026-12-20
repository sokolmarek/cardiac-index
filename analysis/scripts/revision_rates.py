"""WESAD paired waveform resampling. Run from the analysis root with toolkit installed."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import tier_s
from cardiac_index import detect_beats, Intervals, fit_reference, window_index


def process(g):
    rec = tier_s.read_recording(ROOT/"data/processed/WESAD/signals"/g.rec.iloc[0])
    rows = []
    for ch, kind, rates in [("chest_ecg","ecg",[700,250,125]),("wrist_bvp","ppg",[64,32])]:
        x = rec.arrays[(ch, "seg0")].squeeze()
        invalid = np.flatnonzero(rec.masks[(ch,"seg0")].squeeze())
        assert np.isfinite(x).all()
        scores = {}
        for rate in rates:
            signal = x.copy() if rate==rates[0] else resample_poly(x,rate,rates[0])
            # Keep masked samples out of the analysis and guard the FIR support.
            for i in invalid:
                j = int(round(i*rate/rates[0]))
                signal[max(0,j-12):j+13] = np.nan
            b = detect_beats(signal,rate,kind)
            iv = Intervals.from_beats(b.t,b.run_id,start=b.start,end=b.end)
            try:
                a = g[g.role=="calib_fit"].iloc[0].t0
                scores[rate] = window_index(iv,fit_reference(iv,(a,a+180)),30).set_index("t0").I
            except ValueError as exc:
                if "Rest needs" not in str(exc) and "Rest is too short" not in str(exc):
                    raise
                print(kind,rate,str(exc),flush=True)
                scores[rate] = pd.Series(dtype=float)
        df = pd.DataFrame(scores,index=np.arange(0,len(x)/rates[0]-30+1e-9,15))
        df["y"] = np.nan
        for r in g.itertuples():
            if r.role=="rest" or r.name=="stress":
                df.loc[(df.index>=r.t0)&(df.index+30<=r.t1),"y"] = float(r.name=="stress")
        for rate in rates[1:]:
            a,b = rates[0],rate
            t = df.dropna(subset=["y"])
            z = t.dropna(subset=[a,b])
            row = dict(kind=kind,rate=rate,planned=len(t),native=t[a].count(),reduced=t[b].count(),paired=len(z))
            if len(z)>=3:
                row.update(rho=spearmanr(z[a],z[b]).statistic, mad=(z[a]-z[b]).abs().median())
            if z.y.nunique()==2:
                row.update(auc_native=roc_auc_score(z.y,z[a]),auc_reduced=roc_auc_score(z.y,z[b]))
            rows.append(row)
    return rows


if __name__=="__main__":
    Path("revision").mkdir(exist_ok=True)
    s = pd.read_parquet(Path(sys.argv[1])/"stream_beats/WESAD__spans.parquet")
    groups = [g for _,g in s[(s.fold==0)&(s.channel=="chest_ecg")].groupby("unit")]
    assert len(groups)==15
    with ProcessPoolExecutor(4) as pool:
        out = pd.DataFrame([r for part in pool.map(process,groups) for r in part])
    results = {}
    for rate,g in out.groupby("rate"):
        results[int(rate)] = dict(g[["planned","native","reduced","paired"]].sum().to_dict(),
                                  n_corr=g.rho.count(),n_auc=g.auc_native.count(),
                                  **g[["rho","mad"]].median().to_dict(),
                                  **g[["auc_native","auc_reduced"]].mean().to_dict())
    Path("revision/rates.json").write_text(json.dumps(results,default=float,indent=2,allow_nan=False))
