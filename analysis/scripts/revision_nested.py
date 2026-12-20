"""Repeat the 66-form screen excluding both outer and inner families from scales.

Run from the analysis root after paper3 creation. One process per W. No raw
participant results are exported. The list freezes the archived screen2 order.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import iter6_eval as E
import iter6_cands as C
import rest_scale as RS

C.register_all()
X, M = E.PN.X, E.M
M.SCALE_MODE = "global"
TAG = E.PN.TAG
CANDIDATES = [
    'I_KSA',
    'S1',
    'Sr2',
    'r2:K+D+S',
    'r2:K+Dh+S',
    'r2:K+Ds+S',
    'r2:K+D+Z',
    'r2:K+D+Q',
    'r2:K+D8+S',
    'r2:P+D+S',
    'r2:N+D+S',
    'w1.5:K+D+S',
    'w2.0:K+D+S',
    'w3.0:K+D+S',
    'stouffer:K+D+L',
    'stouffer:K+D+S',
    'stouffer:K+D+Z',
    'stouffer:K+D+P',
    'stouffer:Dh+K+S',
    'stouffer:K+Ds+S',
    'stouffer:K+D+S+L',
    'stouffer:P+N+D',
    'stouffer:P+N+D+S',
    'stouffer:K+D2+S',
    'stouffer:K+D3+S',
    'stouffer:A+D+S',
    'stouffer:K+D2+L',
    'stouffer:K+D3+L',
    'stouffer:K8+D+S',
    'stouffer:K+D+D2+S',
    'rs|stouffer:K+D+S',
    'rs|stouffer:K+D+L',
    'rs|stouffer:K+Dh+S',
    'rs|stouffer:K+D+Z',
    'rs|stouffer:K+D+S+L',
    'rs|stouffer:K+D8+S',
    'rs|stouffer:K+Ds+S',
    'rs|r2:K+D+S',
    'rs|stouffer:K+D2+S',
    'rs|stouffer:K+D3+S',
    'rs|stouffer:A+D+S',
    'rs|stouffer:K+D2+L',
    'rs|stouffer:K+D3+L',
    'rs|stouffer:K8+D+S',
    'rs|stouffer:K+D+D2+S',
    'f:pp0_ks',
    'f:pp0_ks_signed',
    'f:pp0_z_loc',
    'f:pp0_ks_pos',
    'f:pp0_ks_neg',
    'f:pp0_rq10',
    'f:pp0_rq50',
    'f:pp0_rq90',
    'f:pp8_rlevel',
    'f:rg4_dist',
    'f:rg4_level',
    'f:rg4h_dist',
    'f:rg4h_level',
    'f:rg4s_dist',
    'f:rg8_dist',
    'f:pp8_ks',
    'f:pp0_z_disp',
    'f:rg4_logdet',
    'f:rg2_dist',
    'f:rg3_dist',
    'f:pp0_ad'
]
INDEX = "rs|stouffer:K+D+S"


def auc(d, scores):
    # Vectorised Mann-Whitney statistic with midranks. Drop incomplete folds.
    s = pd.DataFrame(scores)
    valid = np.isfinite(s).all(axis=1)
    d, s = d.loc[valid], s.loc[valid]
    keys = [d[k] for k in M.KEYS]
    ranks = s.groupby(keys).rank()
    n = d.y.groupby(keys).agg(["sum", "count"])
    pos = n["sum"]
    u = ranks.mul(d.y, axis=0).groupby(keys).sum().sub(pos*(pos+1)/2, axis=0)
    a = u.div((pos*(n["count"]-pos)).replace(0, np.nan), axis=0)
    return a.groupby(level="unit").mean().mean()


def donor_median(table, inner, outer):
    """Exclude the evaluation family and, during selection, the outer test family."""
    families = table.index.map(X.family)
    return table.loc[~families.isin({inner, outer})].median()


def run(W):
    a = pd.DataFrame(X.global_scales(TAG, W)).T
    r = RS.donor_spreads(TAG, W)
    datasets = [c for c in X.CONDS if X.headline(c)]
    fam = sorted(set(map(X.family, datasets)))
    rows = []
    for c in datasets:
        con = X.CONDS[c]["primary"][0]
        z = X.load_z(TAG, W, c)
        if z is None:
            continue
        d = X.detection(z, con).reset_index(drop=True)
        if d.y.nunique() != 2:
            continue
        orig = X.scale_const(TAG, W, c)
        raw = {f: d[f].to_numpy(float)*orig[f] for f in M.DIR if f in d and f in orig}
        missing = np.full(len(d), np.nan)
        comp = E.PN.scores(d, W)
        for outer in [None] + [f for f in fam if f != X.family(c)]:
            def scaled(t):
                constants = donor_median(t, X.family(c), outer)
                return {f: x/constants.get(f, np.nan) for f,x in raw.items()}
            cal, rest = scaled(a), scaled(r)
            scores = {n: E.CANDS[n](lambda f: (rest if n.startswith("rs|") else cal).get(f, missing))
                      for n in CANDIDATES}
            # Comparator values only needed for outer evaluation. Their finite
            # mask is invariant to positive rescaling.
            scores.update({n: comp[n] for n in E.COMP})
            scores = {n: v for n,v in scores.items() if np.isfinite(v).any()}
            if INDEX not in scores:
                break
            means = auc(d, scores)
            if np.isfinite(means.get(INDEX, np.nan)):
                assert all(n in means for n in CANDIDATES), (c,W,set(CANDIDATES)-set(means))
                rows.append(dict(corpus=c, outer=outer or "original", family=X.family(c),
                                 construct=con, **means.to_dict()))
        print(W,c,flush=True)
    table = pd.DataFrame(rows)
    test = table[table.outer=="original"].copy()
    for f, g in test.groupby("family"):
        inner = table[table.outer==f]
        assert set(inner.corpus)==set(test[test.family!=f].corpus)
        for label, t in [("archived_method",test[test.family!=f]),("nested",inner)]:
            winner = t.groupby("construct")[CANDIDATES].mean().mean().idxmax()
            test.loc[g.index,label] = g[winner]
            test.loc[g.index,label+"_choice"] = winner
    cols = ["archived_method","nested",INDEX,"H_HR","H_absHR","H_dep2","H_dep4"]
    result = dict(means=test.groupby("construct")[cols].mean().to_dict("index"),
                  datasets=test[["corpus","construct","nested_choice","archived_method_choice"]+cols].to_dict("records"))
    print(result["means"])
    Path(f"revision/nested{W}.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    Path("revision").mkdir(exist_ok=True)
    run(int(sys.argv[1]))
