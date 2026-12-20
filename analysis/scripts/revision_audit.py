"""Audit coverage, StressID and reference composition on paper3 and iter7 tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import paper_numbers as P
import iter7_scoring as B

X, M = P.X, P.M
M.SCALE_MODE = "global"
TAG, RUNS = P.TAG, P.RUNS.parent
EXCLUDE = ["SWELL","HPO-CLD"]
NAMES = ["I"]+P.COMPARATORS


def coverage(W):
    rows = []
    for c in X.CONDS:
        if not X.headline(c):
            continue
        con = X.CONDS[c]["primary"][0]
        sp = pd.read_parquet(RUNS/"stream_beats"/f"{c}__spans.parquet")
        z = X.load_z(TAG,W,c,first_channel=False)
        for ch, group in z.groupby("channel",sort=False):
            d = X.detection(group,con).reset_index(drop=True)
            plan = X.detection(sp[sp.channel==ch],con)
            n = np.maximum(0,1+np.floor((plan.t1-plan.t0-W+1e-9)/(W/2))).astype(int)
            assert len(d)<=n.sum()
            scores = P.scores(d,W)
            good = np.isfinite(np.array([scores[k] for k in NAMES])).all(0)
            a = M.unit_aucs(d,np.where(good,scores["I"],np.nan))
            units = d.groupby(M.KEYS,sort=False).unit.first().reset_index(drop=True)
            count = units.loc[a.dropna().index].nunique()
            rows.append(dict(corpus=c,construct=con,channel=ch,site=group.site.iloc[0],source=group.modality.iloc[0],
                             scheduled=plan[n>0].unit.nunique(), represented=d.unit.nunique(),scored=count,
                             planned=int(n.sum()),passed=len(d),valid=int(good.sum()),
                             planned_task=int(n[plan.y==1].sum()),valid_task=int(good[d.y==1].sum())))
    return rows


def by_fold():
    """Compare calibration halves on sessions with two estimable paired AUROCs."""
    result = []
    for c in X.CONDS:
        if not X.headline(c):
            continue
        con = X.CONDS[c]["primary"][0]
        d = X.detection(X.load_z(TAG,30,c),con).reset_index(drop=True)
        s = P.scores(d,30)
        good = np.isfinite(np.array([s[k] for k in NAMES])).all(0)
        meta = d.groupby(M.KEYS,sort=False).agg(unit=("unit","first"),fold=("fold","first")).reset_index(drop=True)
        for k in ["I","H_HR","H_dep4"]:
            meta[k] = M.unit_aucs(d,np.where(good,s[k],np.nan))
        t = meta.dropna()
        t = t[t.groupby("unit").fold.transform("nunique")==2]
        for fold,g in t.groupby("fold"):
            result.append(dict(corpus=c,construct=con,fold=int(fold),units=len(g),
                               **g[["I","H_HR","H_dep4"]].mean().to_dict()))
    t = pd.DataFrame(result)
    return dict(summary=t.groupby(["construct","fold"]).agg(
        datasets=("corpus","size"),units=("units","sum"),I=("I","mean"),
        H_HR=("H_HR","mean"),H_dep4=("H_dep4","mean")).reset_index().to_dict("records"),datasets=result)


def stressid():
    c,W = "StressID",30
    z = X.load_z(TAG,W,c)
    z["bpm"] = X.raw(TAG,W,c).hrv_hr
    d = X.detection(z,"stress").reset_index(drop=True)
    s = P.scores(d,W)
    # Match the mask of the short-protocol add-back analysis.
    ok = P.joint_mask({k:s[k] for k in ["I"]+P.BOOT_VS})
    for k in ["I","H_HR","C_K","C_D","C_S"]:
        d[k] = s[k]
    d = d[ok].reset_index(drop=True)
    a = {k:M.unit_aucs(d,d[k].to_numpy()).dropna() for k in ["I","H_HR","C_K","C_D","C_S"]}
    u = d.groupby(["unit","y"])[["bpm","I","C_K","C_D","C_S"]].median().unstack().dropna()
    base = z[z.role=="calib_fit"].groupby("unit").bpm.median().reindex(u.index)
    return dict(n=len(u),auc={k:v.mean() for k,v in a.items()},inverted=(a["I"]<0.5).sum(),
                base=base.median(),rest_change=(u.bpm[0]-base).median(),task_change=(u.bpm[1]-base).median(),
                rest=u.xs(0,axis=1,level=1).median().to_dict(),task=u.xs(1,axis=1,level=1).median().to_dict())


def bands(W):
    w = pd.read_parquet(RUNS/"iter7"/f"win_W{W}.parquet")
    ref = pd.read_parquet(RUNS/"iter7"/f"ref_W{W}.parquet")
    cols = ["I","H_HR","H_absHR","H_dep4","S"]
    w = w[w.role=="rest"].dropna(subset=cols).reset_index(drop=True)
    ref = ref.dropna(subset=cols)
    rows = []
    spreads = P.RS.donor_spreads(TAG,W)
    for c,g in w.groupby("corpus"):
        if not X.headline(c):
            continue
        r = ref[ref.target==c].copy()
        t = spreads.loc[[k for k in spreads.index if X.donor(k,c)]]
        for mode in ["original","restricted"]:
            donors = t if mode=="original" else t.drop(index=EXCLUDE,errors="ignore")
            if mode=="restricted":
                r = r[~r.corpus.isin(EXCLUDE)].copy()
            ratio = t.median()/donors.median()
            def rescore(df):
                return df.assign(I=sum(df[k]*ratio[f] for k,f in P.RS.COMPONENTS.items())/np.sqrt(3))
            p = B.pct_scores(rescore(g), "I", rescore(r))
            for which,h in [("adjacent",g[g.name=="calib_other_half"]),("all",g)]:
                if h.empty:
                    continue
                q = p.loc[h.index]
                assert q.notna().all()
                rows.append(dict(mode=mode,construct=X.CONDS[c]["primary"][0],rest=which,corpus=c,
                                 medium=100*(q>=90).groupby(h.participant).mean().mean(),
                                 high=100*(q>=99).groupby(h.participant).mean().mean(),
                                 **{k:donors.median()[f] for k,f in P.RS.COMPONENTS.items()}))
    t = pd.DataFrame(rows)
    return dict(summary=t.groupby(["mode","rest","construct"])[["medium","high"]].mean().reset_index().to_dict("records"),
                datasets=rows)


if __name__=="__main__":
    Path("revision").mkdir(exist_ok=True)
    for key,fn in [("folds",by_fold),("coverage",lambda:coverage(30)),("stressid",stressid),
                   ("bands30",lambda:bands(30)),("bands60",lambda:bands(60))]:
        Path(f"revision/{key}.json").write_text(json.dumps(fn(),indent=2,default=float,allow_nan=False))
        print(key,flush=True)
