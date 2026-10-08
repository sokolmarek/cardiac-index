"""Iteration 12B. Prespecified HRVX and torch benchmarks, resumable per fit.

CPU: --stage prepare, hrvx, refresh-thresholds, assemble, verify (project .venv).
GPU: --stage r1, r2 (an environment with torch installed, one stage per command).
After training, run refresh-thresholds before assemble. It learns each paired
I classification threshold from the exact model training windows in the
evaluated family's paper component frame, without retraining any model.
All writes are confined to iter12_nn scratch and reports/benchmark/iter12.
"""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["TMPDIR"] = "runs/tmp"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import copy
import functools
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import iter10_ceiling as C
import paper_numbers as P
import stats_ci as SC
import xeval as X
from iter12_nn_extract import EXT, KEYS, SCRATCH

OUT = P.REPO / "reports/benchmark/iter12"
BASE = C.BASE
M = X.M
WS = [10, 30, 60]


def write_json(path, value):
    C.write_json(path, value)


def prepare():
    for W in WS:
        C.X.raw.cache_clear()
        frames = {c: X.raw(P.TAG, W, c).reset_index(drop=True) for c in X.CONDS if X.headline(c)}
        feats = C.features(frames)
        assert len(feats) == 46
        rows, extraction = [], []
        for c, raw in frames.items():
            e = pd.read_parquet(SCRATCH / f"extract_W{W}_{c}.parquet")
            assert len(e) == len(raw) and not e.duplicated(KEYS).any()
            d = raw.merge(e, on=KEYS, validate="one_to_one")
            assert len(d) == len(raw)
            # Every feature has only that person's calibration median as its center.
            idx = d.set_index(M.KEYS).index
            for cols in [EXT, [f for f in feats if f not in M.DIR]]:
                med = d[d.role == "calib_fit"].groupby(M.KEYS)[cols].median()
                for f in cols:
                    d["personal_"+f] = d[f].to_numpy(float) - med[f].reindex(idx).to_numpy(float)
            z = X.load_z(P.TAG, W, c).reset_index(drop=True)
            score = P.scores(z, W)
            for b in BASE:
                d[b] = np.asarray(score[b], float)
            primary = X.CONDS[c]["primary"][0]
            d = d[(d.role == "rest") | ((d.role == "cond") & (d.construct == primary))].copy()
            d["construct"] = primary
            d["y"] = (d.role == "cond").astype(int)
            rows.append(d)
            extraction.append(dict(corpus=c, windows=len(raw), evaluation_windows=len(d), persons=int(d.participant.nunique())))
        allrows = pd.concat(rows, ignore_index=True)
        assert not allrows.duplicated(KEYS).any()
        allrows.to_parquet(SCRATCH / f"data_W{W}.parquet", index=False)
        write_json(SCRATCH / f"data_W{W}.json", dict(W=W, features=feats, corpora=extraction))
        print(f"prepared W{W}: {len(allrows)} evaluation windows, {len(frames)} datasets", flush=True)


def load(W):
    return pd.read_parquet(SCRATCH / f"data_W{W}.parquet"), json.loads((SCRATCH / f"data_W{W}.json").read_text())["features"]


def weights(d):
    w = np.empty(len(d), float)
    for _, idx in d.groupby(["corpus", "y"], sort=False).indices.items():
        w[idx] = .5 / len(idx)
    assert np.isclose(w.sum(), d.corpus.nunique())
    assert d.groupby("corpus").y.nunique().eq(2).all()
    return w


def capped(d, cap=True):
    if not cap:
        return d.reset_index(drop=True)
    rng = np.random.default_rng(0)
    out = []
    for _, idx in d.groupby(["corpus", "y"], sort=True).indices.items():
        out.extend(idx if len(idx) <= 2000 else rng.choice(idx, 2000, replace=False))
    return d.iloc[np.sort(out)].reset_index(drop=True)


@functools.lru_cache(maxsize=64)
def index_components(W, corpus):
    z = X.load_z(P.TAG, W, corpus).reset_index(drop=True)
    out = z[KEYS].copy()
    for k, v in P.components(z, W).items():
        out[k] = v
    return out


def training_index(d, W, frame):
    pieces = []
    rh = P.RS.rest_const(P.TAG, W, frame)
    for c, dd in d.groupby("corpus", sort=False):
        comp = dd[KEYS].merge(index_components(W, c), on=KEYS, validate="one_to_one")
        rc = P.RS.rest_const(P.TAG, W, c)
        comp["training_I"] = sum(comp[k].to_numpy()*rc[f]/rh[f] for k, f in P.RS.COMPONENTS.items())/np.sqrt(3)
        pieces.append(comp[KEYS+["training_I"]])
    return d[KEYS].merge(pd.concat(pieces), on=KEYS, validate="one_to_one").training_I.to_numpy(float)


def threshold(d, W=None, frame=None):
    score = training_index(d, W, frame) if W is not None else d.I.to_numpy(float)
    m = np.isfinite(score)
    if d.loc[m, "y"].nunique() < 2:
        return 0.
    dd = d.loc[m].reset_index(drop=True)
    # Exactly 12A's pooled training BA objective and evaluated-family index frame.
    fpr, tpr, thresholds = roc_curve(dd.y, score[m], drop_intermediate=False)
    best = int(np.argmax((tpr+1-fpr)/2))
    value = thresholds[best]
    return float(value) if np.isfinite(value) else float(np.nextafter(score[m].max(), np.inf))


def groups(d):
    return d.corpus.map(X.family).astype(str) + "|" + d.participant.astype(str)


def jobs(d, regime):
    if regime == "R1":
        for (con, fam), dt in d.groupby(["construct", d.corpus.map(X.family)], sort=True):
            tr = d[(d.construct == con) & (d.corpus.map(X.family) != fam)]
            assert all(X.donor(c, t) for c in tr.corpus.unique() for t in dt.corpus.unique())
            yield f"{con}_{fam.replace('/', '_')}", tr, dt, dt.corpus.iloc[0]
    elif regime == "R2":
        for c, dd in d.groupby("corpus", sort=True):
            for i, (tr, te) in enumerate(GroupKFold(n_splits=min(5, dd.participant.nunique())).split(dd, dd.y, dd.participant)):
                train, test = dd.iloc[tr], dd.iloc[te]
                assert not set(train.participant) & set(test.participant)
                yield f"{c}_{i}", train, test, c
    elif regime == "R3":
        for con in ("stress", "load"):
            yield f"to_{con}", d[d.construct != con], d[d.construct == con], None


@functools.lru_cache(maxsize=3)
def extra_spreads(W):
    # Exactly 12A: corpus median of unit-fold held-out resting IQR spreads.
    feats = json.loads((SCRATCH/f"data_W{W}.json").read_text())["features"]
    extras = [f for f in feats if f not in M.DIR]
    rows = {}
    for c in X.CONDS:
        raw = X.raw(P.TAG, W, c)
        if raw is None:
            continue
        a = raw.reindex(columns=M.KEYS+["role"]+extras).copy()
        a[extras] = a[extras].replace([np.inf, -np.inf], np.nan)
        med = a[a.role == "calib_fit"].groupby(M.KEYS)[extras].median()
        a[extras] = a[extras].to_numpy()-med.reindex(a.set_index(M.KEYS).index).to_numpy()
        rest = a[a.role == "rest"].groupby(M.KEYS)[extras]
        sp = (rest.quantile(.75)-rest.quantile(.25))/1.349
        sp = sp.where((rest.count() >= P.RS.MIN_REST) & (sp > 1e-9))
        rows[c] = sp.median()
    return pd.DataFrame(rows).T


def personal(d, feats, W, frame):
    # Registered statistics use exactly iteration 10's held-out global frame.
    rows = []
    sp = extra_spreads(W)
    div = sp.loc[[c for c in sp.index if X.donor(c, frame)]].median()
    div = div.where(np.isfinite(div) & (div > 1e-9), 1.)
    for c, dd in d.groupby("corpus", sort=False):
        zz = X.load_z(P.TAG, W, c, frame=frame).reset_index(drop=True)
        zcols = [f for f in feats if f in M.DIR]
        zz = zz.reindex(columns=KEYS + zcols)
        gg = dd.merge(zz, on=KEYS, suffixes=("", "_z"), validate="one_to_one")
        out = gg[KEYS].copy()
        for f in feats:
            out[f] = gg[f+"_z"] if f in M.DIR else gg["personal_"+f]/div[f]
        for f in EXT:
            out[f] = gg["personal_"+f]
        rows.append(out)
    return d[KEYS].merge(pd.concat(rows), on=KEYS, validate="one_to_one")


def split_validation(d, seed):
    lab = groups(d)
    unique = np.array(sorted(lab.unique()))
    assert len(unique) >= 3
    rng = np.random.default_rng(seed)
    # Try fixed random group permutations until every training dataset has both classes.
    for attempt in range(100):
        val = set(rng.permutation(unique)[:max(1, int(np.ceil(.15*len(unique))))])
        isval = lab.isin(val)
        tr, va = d.loc[~isval], d.loc[isval]
        if tr.groupby("corpus").y.nunique().eq(2).all() and va.groupby("corpus").y.nunique().eq(2).all() and va.y.nunique() == 2:
            assert not set(groups(tr)) & set(groups(va))
            return tr, va, attempt
    raise AssertionError("No grouped two-class validation split")


def tabular_arrays(train, val, test, feats, W, frame, hrvx=False):
    cols = EXT if hrvx else feats + EXT
    def values(d):
        if hrvx:
            a = d[["personal_"+f for f in cols]].to_numpy(float)
        else:
            a = personal(d, feats, W, frame)[cols].to_numpy(float)
        a[~np.isfinite(a)] = np.nan
        return a
    a = values(train)
    return a, values(val) if val is not None else None, values(test), cols


def seq_array(d, W, raw=False):
    limit = int(np.ceil(2.5*W))
    x = np.zeros((len(d), 2, limit), np.float32)
    lengths = np.zeros(len(d), np.int64)
    defined = np.ones(len(d), bool)
    for i, r in enumerate(d.itertuples()):
        rr = np.asarray(r.rr, float)
        n = min(len(rr), limit)
        defined[i] = len(rr) >= 4 and (raw or (np.isfinite(r.center) and np.isfinite(r.scale) and r.scale > 0))
        if not defined[i]:
            lengths[i] = 1
            continue
        rr = rr[:n] if raw else (rr[:n]-r.center)/r.scale
        x[i, 0, :n] = rr
        x[i, 1, :n] = np.r_[0, np.diff(rr)]
        lengths[i] = n
    return x, lengths, defined


def torch_classes():
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self, kind, dim):
            super().__init__()
            self.kind = kind
            if kind == "NN1":
                self.mlp = nn.Sequential(nn.Linear(dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(.2),
                    nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))
            elif kind == "NN2":
                self.conv = nn.Sequential(nn.Conv1d(2, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                    nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                    nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
                self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 1))
            else:
                self.gru = nn.GRU(2, 64, batch_first=True, bidirectional=True)
                self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 1))
        def forward(self, x, length=None):
            if self.kind == "NN1":
                return self.mlp(x).squeeze(-1)
            if self.kind == "NN2":
                mask = torch.arange(x.shape[-1], device=x.device)[None, :] < length[:, None]
                z = self.conv(x)
                mean = (z*mask[:, None, :]).sum(-1)/length[:, None]
                mx = z.masked_fill(~mask[:, None, :], -torch.inf).max(-1).values
                return self.head(torch.cat([mean, mx], 1)).squeeze(-1)
            packed = nn.utils.rnn.pack_padded_sequence(x.transpose(1, 2), length.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.gru(packed)
            return self.head(torch.cat([h[0], h[1]], 1)).squeeze(-1)
    return torch, Net


def fit_nn(train0, test, W, feats, frame, kind, raw, cap, seed, device, smoke=False):
    torch, Net = torch_classes()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    start = time.monotonic()
    tr0, va0, split_attempt = split_validation(train0, seed)
    tr, va = capped(tr0, cap), capped(va0, cap)
    if kind != "NN1":
        # Never train on undefined sequences. The test mask retains their NaN scores.
        _, _, ok = seq_array(tr, W, raw)
        tr = tr.loc[ok].reset_index(drop=True)
        _, _, ok = seq_array(va, W, raw)
        va = va.loc[ok].reset_index(drop=True)
    if smoke:
        tr = capped(tr).groupby(["corpus", "y"], group_keys=False).head(32).reset_index(drop=True)
        va = va.groupby(["corpus", "y"], group_keys=False).head(16).reset_index(drop=True)
    if kind == "NN1":
        a, b, c, cols = tabular_arrays(tr, va, test, feats, W, frame)
        preprocess = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler())
        a = preprocess.fit_transform(a).astype(np.float32)
        b, c = preprocess.transform(b).astype(np.float32), preprocess.transform(c).astype(np.float32)
        lens = [None]*3
        ok_test = np.ones(len(test), bool)
    else:
        a, la, _ = seq_array(tr, W, raw)
        b, lb, _ = seq_array(va, W, raw)
        c, lc, ok_test = seq_array(test, W, raw)
        lens = [la, lb, lc]
    xx = [torch.as_tensor(v, device=device) for v in (a, b, c)]
    ll = [torch.as_tensor(v, device=device) if v is not None else None for v in lens]
    yy = [torch.as_tensor(d.y.to_numpy(np.float32), device=device) for d in (tr, va)]
    ww = [torch.as_tensor(weights(d).astype(np.float32), device=device) for d in (tr, va)]
    ww[0] = ww[0] / ww[0].mean()
    net = Net(kind, a.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, stale, best_epoch = np.inf, None, 0, 0
    history = []
    batch = 512
    for epoch in range(1, (2 if smoke else 40)+1):
        net.train()
        order = torch.randperm(len(tr), device=device)
        # Avoid singleton BN minibatches without dropping a training window.
        chunks = list(order.split(batch))
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            final = chunks.pop()
            chunks[-1] = torch.cat([chunks[-1], final])
        for ix in chunks:
            optimizer.zero_grad(set_to_none=True)
            out = net(xx[0][ix], ll[0][ix] if ll[0] is not None else None)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, yy[0][ix], reduction="none")*ww[0][ix]).mean()
            loss.backward()
            optimizer.step()
        net.eval()
        total = 0.0
        with torch.no_grad():
            for ix in torch.arange(len(va), device=device).split(batch):
                out = net(xx[1][ix], ll[1][ix] if ll[1] is not None else None)
                total += float((torch.nn.functional.binary_cross_entropy_with_logits(out, yy[1][ix], reduction="none")*ww[1][ix]).sum())
        value = total / float(ww[1].sum())
        history.append(value)
        if value < best - 1e-8:
            best, stale, best_epoch = value, 0, epoch
            best_state = copy.deepcopy(net.state_dict())
        else:
            stale += 1
        if stale >= 5:
            break
    assert best_state is not None and np.isfinite(history).all()
    net.load_state_dict(best_state)
    net.eval()
    predictions = []
    with torch.no_grad():
        for ix in torch.arange(len(test), device=device).split(batch):
            predictions.append(torch.sigmoid(net(xx[2][ix], ll[2][ix] if ll[2] is not None else None)).cpu().numpy())
    prediction = np.concatenate(predictions).astype(float)
    prediction[~ok_test] = np.nan
    diag = dict(model=kind, seed=seed, training_seconds=time.monotonic()-start, epochs=len(history), best_epoch=best_epoch,
        validation_loss=history, train_windows=len(tr), validation_windows=len(va), available_training_windows=len(train0),
        training_persons=int(groups(tr).nunique()), validation_persons=int(groups(va).nunique()),
        test_windows=len(test), capped=cap, frame="RAW" if raw else "PERSONAL", grouped_split_attempt=split_attempt,
        I_threshold=threshold(tr, W, frame) if frame is not None else None,
        NN1_personal_frame="12A_exact_other_family" if kind == "NN1" else None,
        train_datasets=sorted(tr.corpus.unique()), test_datasets=sorted(test.corpus.unique()),
        training_sizes=tr.groupby(["corpus", "y"]).size().rename("windows").reset_index().to_dict(orient="records"),
        group_overlap=bool(set(groups(tr)) & set(groups(va))), device=device)
    assert not diag["group_overlap"]
    del net, xx, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return prediction, diag


def checkpoint(W, regime, jobid, name):
    return SCRATCH / f"fit_W{W}_{regime}_{jobid}_{name}"


def run_stage(stage, device="cuda", smoke=False):
    if stage == "hrvx":
        schedule = [(W, regime, ["HRVX_LR", "HRVX_RF", "HRVX_HGB"]) for W in (30, 60) for regime in ("R1", "R2")]
    elif stage == "r1":
        schedule = [(W, "R1", ["NN1", "NN2", "NN3"] + (["NN2_RAW", "NN2_NOCAP"] if W == 30 else [])) for W in (30, 60)]
        schedule += [(10, "R1", ["NN1", "NN2"]), (30, "R3", ["NN2"])]
    else:
        schedule = [(W, "R2", ["NN1", "NN2"] + (["NN2_RAW"] if W == 30 else [])) for W in (30, 60)]
    if smoke:
        schedule = [(30, "R1", ["NN1", "NN2", "NN3"])]
    for W, regime, names in schedule:
        d, feats = load(W)
        C.X.raw.cache_clear()
        for jobid, train0, test0, frame in jobs(d, regime):
            train0, test = train0.reset_index(drop=True), test0.reset_index(drop=True)
            assert not set(groups(train0)) & set(groups(test))
            for name in names:
                path = checkpoint(W, regime, jobid, name)
                if path.with_suffix(".parquet").exists() and path.with_suffix(".json").exists() and not smoke:
                    old = json.loads(path.with_suffix(".json").read_text())
                    if name != "NN1" or all(f.get("NN1_personal_frame") == "12A_exact_other_family" for f in old["fits"]):
                        continue
                cap = name != "NN2_NOCAP"
                train = capped(train0, cap)
                th = threshold(train, W, frame) if frame is not None else np.nan
                if name.startswith("HRVX"):
                    start = time.monotonic()
                    a, _, b, _ = tabular_arrays(train, None, test, feats, W, frame, hrvx=True)
                    if name == "HRVX_LR":
                        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                            LogisticRegression(C=1, max_iter=2000))
                        model.fit(a, train.y, logisticregression__sample_weight=weights(train))
                    elif name == "HRVX_RF":
                        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                            RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=0, n_jobs=1))
                        model.fit(a, train.y, randomforestclassifier__sample_weight=weights(train))
                    else:
                        model = HistGradientBoostingClassifier(**C.HGB_PARAMS)
                        model.fit(a, train.y, sample_weight=weights(train))
                    prediction = model.predict_proba(b)[:, 1]
                    diagnostics = [dict(model=name, seed=0, training_seconds=time.monotonic()-start, epochs=None,
                        train_windows=len(train), available_training_windows=len(train0), capped=True,
                        training_sizes=train.groupby(["corpus", "y"]).size().rename("windows").reset_index().to_dict(orient="records"),
                        train_datasets=sorted(train.corpus.unique()), test_datasets=sorted(test.corpus.unique()), group_overlap=False)]
                else:
                    seeds = [0, 1, 2] if regime == "R1" and W in (30, 60) else [0]
                    if smoke:
                        seeds = [0]
                    outputs, diagnostics = [], []
                    for seed in seeds:
                        ps, dg = fit_nn(train0, test, W, feats, frame, name.split("_")[0], name.endswith("RAW"), cap, seed, device, smoke)
                        outputs.append(ps)
                        diagnostics.append(dg)
                        print(f"W{W} {regime} {jobid} {name} seed{seed}: {dg['epochs']} epochs, {dg['training_seconds']:.1f}s", flush=True)
                    prediction = np.mean(outputs, axis=0)
                    th = float(np.mean([f["I_threshold"] for f in diagnostics])) if frame is not None else np.nan
                output = test[KEYS].copy()
                output[name] = prediction
                output["threshold_I_"+name] = th
                if not smoke:
                    output.to_parquet(path.with_suffix(".parquet"), index=False)
                    write_json(path.with_suffix(".json"), dict(W=W, regime=regime, job=jobid, name=name, fits=diagnostics,
                        I_threshold=th, fitting_test_group_overlap=False, test_label_choice=False))
                print(f"finished W{W} {regime} {jobid} {name}", flush=True)
            if smoke:
                return


def model_names(W, regime):
    if regime == "R3":
        return ["NN2"]
    if W == 10:
        return ["NN1", "NN2"]
    names = ["HRVX_LR", "HRVX_RF", "HRVX_HGB", "NN1", "NN2"]
    if W == 30:
        names.append("NN2_RAW")
    if regime == "R1":
        names.append("NN3")
        if W == 30:
            names.append("NN2_NOCAP")
    return names


def refresh_thresholds():
    """Update only auxiliary I thresholds after shared 12A conventions arrive."""
    for W in WS:
        d, _ = load(W)
        regimes = ["R1"] if W == 10 else ["R1", "R2"]+(["R3"] if W == 30 else [])
        for regime in regimes:
            for jobid, outer, test, frame in jobs(d, regime):
                outer = outer.reset_index(drop=True)
                targets = sorted(test.corpus.unique())
                for name in model_names(W, regime):
                    path = checkpoint(W, regime, jobid, name)
                    diag = json.loads(path.with_suffix(".json").read_text())
                    saved = pd.read_parquet(path.with_suffix(".parquet"))
                    seed_thresholds = []
                    for f in diag["fits"]:
                        if name.startswith("NN"):
                            tr, _, _ = split_validation(outer, f["seed"])
                            tr = capped(tr, f["capped"])
                            if name != "NN1":
                                tr = tr.loc[seq_array(tr, W, name.endswith("RAW"))[2]].reset_index(drop=True)
                        else:
                            tr = capped(outer)
                        assert len(tr) == f["train_windows"]
                        thresholds = {c: threshold(tr, W, frame or c) for c in targets}
                        assert np.isfinite(list(thresholds.values())).all()
                        f["I_thresholds"] = thresholds
                        if frame is not None:
                            f["I_threshold"] = thresholds[targets[0]]
                        seed_thresholds.append(thresholds)
                    averaged = {c: float(np.mean([s[c] for s in seed_thresholds])) for c in targets}
                    saved["threshold_I_"+name] = saved.corpus.map(averaged).to_numpy()
                    diag["I_thresholds"] = averaged
                    diag["I_threshold_convention"] = "12A_target_frame_unweighted_training_BA"
                    diag["I_threshold"] = averaged[targets[0]] if frame is not None else None
                    saved.to_parquet(path.with_suffix(".parquet"), index=False)
                    write_json(path.with_suffix(".json"), diag)
        print(f"W{W} auxiliary I thresholds aligned to 12A", flush=True)


def score_table(W, regime):
    d, _ = load(W)
    names = model_names(W, regime)
    out = d[KEYS + ["participant", "construct", "y"] + BASE].copy()
    diagnostics = []
    for name in names:
        pieces = []
        for jobid, _, _, _ in jobs(d, regime):
            path = checkpoint(W, regime, jobid, name)
            pieces.append(pd.read_parquet(path.with_suffix(".parquet")))
            diagnostics.append(json.loads(path.with_suffix(".json").read_text()))
        scores = pd.concat(pieces, ignore_index=True)
        assert len(scores) == len(out) and not scores.duplicated(KEYS).any()
        out = out.merge(scores, on=KEYS, how="left", validate="one_to_one")
    assert not out.duplicated(KEYS).any()
    out.to_parquet(SCRATCH / f"scores_W{W}_{regime}.parquet", index=False)
    return out, diagnostics


def evaluated_tables(W, tables):
    """One W mask shared by all regimes, baselines and all NN/HRVX table models.

    Existing 12A score files are also intersected if available. Separate score
    files retain undefined windows to permit subsequent combined reassembly.
    """
    merged = None
    masks = {}
    for regime, d in tables.items():
        names = model_names(W, regime)
        s = d[KEYS + names].rename(columns={n: regime+"__"+n for n in names})
        merged = s if merged is None else merged.merge(s, on=KEYS, validate="one_to_one")
    ml_files = []
    for regime in ("R1", "R2", "R3"):
        path = SCRATCH.parent / "iter12_ml" / f"scores_W{W}_{regime}.parquet"
        if path.exists():
            ml = pd.read_parquet(path)
            # Numeric score columns only. Metadata and learned thresholds are excluded.
            cols = [c for c in ml if c.startswith(("PERSONAL_", "RAW_")) and not c.endswith("__pred")]
            if cols:
                ml = ml[KEYS+cols].rename(columns={c: "ML_"+regime+"__"+c for c in cols})
                assert not ml.duplicated(KEYS).any()
                merged = merged.merge(ml, on=KEYS, how="left", validate="one_to_one")
                ml_files.append(str(path))
    for regime, d in tables.items():
        joined = d[KEYS+BASE].merge(merged, on=KEYS, validate="one_to_one")
        mask = np.zeros(len(joined), bool)
        for _, idx in joined.groupby("corpus", sort=False).indices.items():
            vals = {n: joined[n].to_numpy(float)[idx] for n in joined if n not in KEYS}
            mask[idx] = P.joint_mask(vals) & np.isfinite(joined.I.to_numpy(float)[idx])
        masks[regime] = mask
    return masks, ml_files


def summarize(d, names, mask):
    perunit, per_dataset, excluded = [], [], []
    for corpus, idx in d.groupby("corpus", sort=True).indices.items():
        dd = d.iloc[idx].reset_index(drop=True)
        mm = mask[idx]
        vals = {n: np.where(mm, dd[n].to_numpy(float), np.nan) for n in BASE+names}
        u = C.unit_scores(dd, vals).assign(corpus=corpus, construct=dd.construct.iloc[0])
        good = u[BASE+names].notna().all(axis=1)
        # A whole-corpus undefined baseline remains undefined, as in iteration 10.
        u = u.loc[good]
        if u.empty:
            excluded.append(dict(corpus=corpus, construct=dd.construct.iloc[0], total_windows=len(dd),
                joint_windows=int(mm.sum()), reason="No complete paired unit AUROC for I, all baselines and all models"))
            continue
        for n, v in vals.items():
            assert np.isclose(u[n].mean(), P.fold_avg_auc(dd, v), equal_nan=True, atol=1e-12)
        perunit.append(u)
        row = dict(corpus=corpus, construct=dd.construct.iloc[0], units=len(u), persons=int(u.participant.nunique()),
                   total_windows=len(dd), joint_windows=int(mm.sum()), joint_rest=int(((dd.y == 0)&mm).sum()),
                   joint_task=int(((dd.y == 1)&mm).sum()), per_unit=u[BASE+names].mean().to_dict(), secondary={})
        for n in BASE+names:
            finite = mm & np.isfinite(dd[n])
            y, score = dd.y.to_numpy()[finite], dd[n].to_numpy(float)[finite]
            sec = dict(pooled_auroc=roc_auc_score(y, score))
            if n in names:
                pred = score >= .5
                sec.update(balanced_accuracy=balanced_accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"))
            elif n == "I":
                sec["thresholded_by_model_training"] = {}
                for model in names:
                    thr = dd["threshold_I_"+model].to_numpy(float)[finite]
                    pred = score >= thr
                    sec["thresholded_by_model_training"][model] = dict(balanced_accuracy=balanced_accuracy_score(y, pred),
                        macro_f1=f1_score(y, pred, average="macro"), threshold_min=float(thr.min()), threshold_max=float(thr.max()))
            row["secondary"][n] = sec
        per_dataset.append(row)
    units = pd.concat(perunit, ignore_index=True)
    means = pd.DataFrame([dict(corpus=r["corpus"], construct=r["construct"], **r["per_unit"]) for r in per_dataset])
    summary = {}
    for con, g in units.groupby("construct", sort=True):
        cm = means[means.construct == con]
        score_names = BASE+names
        point, draws = {}, {}
        for fixed in (True, False):
            label = "persons" if fixed else "families_and_persons"
            point[label], draws[label] = SC.hier_boot(g, score_names, B=2000, seed=0, fixed_corpora=fixed)
            assert np.allclose(point[label], cm[score_names].mean(), atol=1e-12)
        result = dict(datasets=len(cm), families=len({X.family(c) for c in cm.corpus}), units=len(g),
            persons_within_datasets=sum(r["persons"] for r in per_dataset if r["construct"] == con), means=cm[score_names].mean().to_dict(),
            differences={}, secondary={})
        for name in score_names[1:]:
            j = score_names.index(name)
            diff = dict(difference=float(cm[name].mean()-cm.I.mean()), datasets_beating_I=int((cm[name] > cm.I+1e-12).sum()))
            for label, v in draws.items():
                lo, hi = np.quantile(v[:, j]-v[:, 0], [.025, .975])
                diff[label] = dict(lo=float(lo), hi=float(hi))
            ci = diff["families_and_persons"]
            diff["reading"] = "model better" if ci["lo"] > 0 else "I better" if ci["hi"] < 0 else "no clear difference"
            result["differences"][name] = diff
        selected = [r for r in per_dataset if r["construct"] == con]
        for name in names:
            sec = {m: float(np.mean([r["secondary"][name][m] for r in selected])) for m in ("pooled_auroc", "balanced_accuracy", "macro_f1")}
            sec["I_pooled_auroc"] = float(np.mean([r["secondary"]["I"]["pooled_auroc"] for r in selected]))
            for metric in ("balanced_accuracy", "macro_f1"):
                sec["I_"+metric] = float(np.mean([r["secondary"]["I"]["thresholded_by_model_training"][name][metric] for r in selected]))
            result["secondary"][name] = sec
        if "NN2_NOCAP" in names:
            sensitivity = dict(difference=float(cm.NN2_NOCAP.mean()-cm.NN2.mean()),
                datasets_improving=int((cm.NN2_NOCAP > cm.NN2+1e-12).sum()))
            for label, v in draws.items():
                dd = v[:, score_names.index("NN2_NOCAP")]-v[:, score_names.index("NN2")]
                sensitivity[label] = dict(lo=float(np.quantile(dd, .025)), hi=float(np.quantile(dd, .975)))
            result["cap_sensitivity"] = sensitivity
        summary[con] = result
    return dict(summary=summary, per_dataset=per_dataset, excluded_datasets=excluded), units


def assemble():
    results, training, gap, ml_sources = {}, [], {}, {}
    for W in WS:
        regimes = ["R1"] if W == 10 else ["R1", "R2"] + (["R3"] if W == 30 else [])
        tables = {}
        for regime in regimes:
            tables[regime], diag = score_table(W, regime)
            training.extend(diag)
        masks, ml_sources[str(W)] = evaluated_tables(W, tables)
        results[str(W)] = {}
        unit_tables = {}
        for regime, d in tables.items():
            res, u = summarize(d, model_names(W, regime), masks[regime])
            results[str(W)][regime] = res
            unit_tables[regime] = u
            u.to_parquet(SCRATCH / f"units_W{W}_{regime}.parquet", index=False)
            masktable = d[KEYS].copy()
            masktable["joint_mask"] = masks[regime]
            masktable.to_parquet(SCRATCH / f"mask_W{W}_{regime}.parquet", index=False)
        if W != 10:
            common = [n for n in model_names(W, "R2") if n in model_names(W, "R1")]
            joined = unit_tables["R1"].merge(unit_tables["R2"], on=["corpus", "unit", "participant", "channel", "construct"], suffixes=("_R1", "_R2"), validate="one_to_one")
            assert np.allclose(joined.I_R1, joined.I_R2, atol=1e-12)
            gap[str(W)] = {}
            for con, g in joined.groupby("construct"):
                gg = g[["corpus", "unit", "participant", "channel"]].copy()
                for n in ["I"]+common:
                    gg[n] = g[n+"_R2"].to_numpy()-g[n+"_R1"].to_numpy()
                point, draws = SC.hier_boot(gg, ["I"]+common, B=2000, seed=0)
                gap[str(W)][con] = {n: dict(difference=float(point[j]), lo=float(np.quantile(draws[:, j], .025)),
                    hi=float(np.quantile(draws[:, j], .975))) for j, n in enumerate(["I"]+common)}
    extraction = json.loads((SCRATCH / "extraction_validation.json").read_text())
    sources = ["scripts/iter12_nn.py", "scripts/iter12_nn_extract.py", "scripts/iter12_ml.py", "scripts/iter10_ceiling.py", "scripts/xeval.py",
               "scripts/paper_numbers.py", "scripts/stats_ci.py", "scripts/rest_scale.py", "src/cardiac_index/stream.py"]
    provenance = dict(source_sha256={p: hashlib.sha256((P.REPO/p).read_bytes()).hexdigest() for p in sources},
        torch_runtime=json.loads((SCRATCH/"runtime_torch.json").read_text()),
        packages={p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")})
    result = dict(tag=P.TAG, windows=results, transfer_gap=gap, training=training, extraction_validation=extraction,
        combined_ml_sources=ml_sources, provenance=provenance, method=dict(ALL_features=json.loads((SCRATCH/"data_W30.json").read_text())["features"],
        extended_features=EXT, seeds_R1=[0, 1, 2], seeds_other=[0], bootstrap_B=2000, bootstrap_seed=0,
        cap_per_dataset_class=2000, network_batch=512, max_epochs=40, early_stopping_patience=5,
        validation="15% of training family-prefixed participants, ceil, fixed seed. Calibration folds stay together. Preprocessing fit after split.",
        AdamW=dict(lr=.001, weight_decay=.0001), HRVX_LR=dict(C=1, max_iter=2000),
        HRVX_RF=dict(n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=0), HRVX_HGB=C.HGB_PARAMS,
        mask="One joint mask per W across all requested regimes and models, plus available 12A score files. P.joint_mask followed by explicit finite I, then complete paired unit AUROCs required, as in 12A.",
        threshold="Exactly 12A: I in evaluated-family component frame, unweighted pooled training balanced accuracy, first maximizer. Exact paired-model optimization windows. NN seed thresholds averaged. Models use probability >=0.5. Seed scores averaged before metrics.",
        frequency="LS fixed 0.001 Hz grid with exact band edges. Integral 0.0033–0.40 Hz normalized to RR sample variance in ms². LF .04–.15, HF .15–.40. No frequency features at 10 s.",
        HR="Mean HR = 60000 / mean RR in ms, as stored. SD/min/max from instantaneous 60000/RR. pNN fractions use valid adjacent differences within stretches.",
        nonlinear="Sample entropy distinct template pairs with m2 and m3 sharing start positions, Chebyshev radius 0.2 sample SD, undefined if no matches. DFA scales 4–16, boxes from both ends, linear detrend, min16 beats.",
        sequence="Valid intervals in chronological order, first ceil(2.5W) retained if longer. Personal center/SD from beat table calibration. First difference starts with zero. Differences after filtering may span rejected intervals. Masked pooling and packed GRU. CNN batch normalization includes padded positions.",
        frames="HRVX calibration-median departures. NN1 ALL exactly 12A: X.load_z in target-family frame, unregistered features calibration-centered and divided by the median of other-family dataset median unit-fold resting IQR/1.349 spreads. Then optimization-only median imputation with fitted missingness flags and standard scaling.",
        weights="Dataset total mass 1, class masses .5 each. Weighted BCE batch contributions normalized to training mean weight 1. Validation loss uses dataset/class masses. HRVX uses unrenormalized iteration10 sample weights.",
        sensitivity="NN2_NOCAP R1 W30 uses three seeds and no cap, including validation. Same prescribed architecture and grouped split."))
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"nn.json", result)
    report(result)
    verify()


def fmt(x):
    return f"{x:.4f}"


def report(result):
    lines = ["# Iteration 12B: neural networks and extended classical HRV", ""]
    rows = []
    for W, regimes in result["windows"].items():
        for regime, rr in regimes.items():
            for con, s in rr["summary"].items():
                for n, auc in s["means"].items():
                    if n == "I":
                        diff, ci, person_ci, wins, reading = "0", "—", "—", "—", "reference"
                    else:
                        r = s["differences"][n]
                        c = r["families_and_persons"]
                        diff, ci, wins, reading = fmt(r["difference"]), f"[{fmt(c['lo'])}, {fmt(c['hi'])}]", r["datasets_beating_I"], r["reading"]
                        p = r["persons"]
                        person_ci = f"[{fmt(p['lo'])}, {fmt(p['hi'])}]"
                    rows.append([W, regime, con, s["datasets"], s["families"], s["units"], n, fmt(auc), diff, ci, person_ci, wins, reading])
    lines += [C.table(["W s", "Regime", "Construct", "Datasets", "Families", "Units", "Score", "AUROC", "Model − I", "Family/person 95% CI", "Person 95% CI", "Dataset wins", "Reading"], rows), ""]
    rows = []
    for W, regimes in result["windows"].items():
        for regime, rr in regimes.items():
            for con, s in rr["summary"].items():
                for n, sec in s["secondary"].items():
                    rows.append([W, regime, con, n] + [fmt(sec[k]) for k in ("pooled_auroc", "I_pooled_auroc", "balanced_accuracy", "I_balanced_accuracy", "macro_f1", "I_macro_f1")])
    lines += ["## Secondary dataset-mean metrics", "", C.table(["W s", "Regime", "Construct", "Model", "Pooled AUC", "I pooled AUC", "BA", "I BA", "Macro F1", "I macro F1"], rows), ""]
    rows = []
    for W, constructs in result["transfer_gap"].items():
        for con, names in constructs.items():
            for name, g in names.items():
                rows.append([W, con, name, fmt(g["difference"]), f"[{fmt(g['lo'])}, {fmt(g['hi'])}]"])
    lines += ["## Transfer gap on identical windows", "", C.table(["W s", "Construct", "Model", "R2 − R1", "Family/person 95% CI"], rows), ""]
    rows = []
    for W in WS:
        validations = [r for r in result["extraction_validation"] if r["W"] == W]
        for metric in ("RMSSD", "SDNN", "mean_HR", "n_beats"):
            v = [r["metrics"][metric] for r in validations]
            rows.append([W, metric, sum(r["windows"] for r in validations), sum(r["paired"] for r in v),
                f"{max(r['median_absolute_difference'] for r in v):.3g}", fmt(min(r["share_within_one_percent"] for r in v)),
                f"{max(r['max_absolute_difference'] for r in v):.3g}", all(r["missingness_agrees"] for r in v)])
    lines += ["## Extraction checks against stored data", "", C.table(["W s", "Metric", "Windows", "Finite pairs", "Largest dataset median abs error", "Lowest share within 1%", "Max abs error", "Missingness agrees"], rows), ""]
    flat = [dict(W=t["W"], regime=t["regime"], name=t["name"], **f) for t in result["training"] for f in t["fits"]]
    rows = []
    for (W, regime, name), g in pd.DataFrame(flat).groupby(["W", "regime", "name"], sort=True):
        ep = g.epochs.dropna()
        rows.append([W, regime, name, len(g), f"{g.training_seconds.median():.2f}", f"{g.training_seconds.sum():.1f}",
            f"{ep.min():.0f}/{ep.median():.0f}/{ep.max():.0f}" if len(ep) else "—",
            f"{g.train_windows.min():.0f}–{g.train_windows.max():.0f}"])
    lines += ["## Training costs", "", C.table(["W s", "Regime", "Model", "Fits", "Median fit s", "Total fit s", "Epochs min/median/max", "Train windows min–max"], rows), "",
        "The JSON records time and epochs for every individual fit, all training sizes, both bootstrap intervals and per-dataset metrics. Fit time includes preprocessing, optimization, validation and inference. The parquet scores retain the eight window keys and all predictions.", ""]
    rows = []
    for W, regimes in result["windows"].items():
        for regime, rr in regimes.items():
            for r in rr["per_dataset"]:
                rows.append([W, regime, r["corpus"], r["construct"], r["persons"], r["units"], r["total_windows"], r["joint_windows"], r["joint_rest"], r["joint_task"], fmt(r["per_unit"]["I"])] )
    lines += ["## Dataset coverage", "", C.table(["W s", "Regime", "Dataset", "Construct", "Persons", "Units", "Windows", "Joint", "Rest", "Task", "I AUROC"], rows), ""]
    exclusions = [[W, regime, r["corpus"], r["total_windows"], r["joint_windows"], r["reason"]]
        for W, regimes in result["windows"].items() for regime, rr in regimes.items() for r in rr["excluded_datasets"]]
    if exclusions:
        lines += [C.table(["W s", "Regime", "Excluded dataset", "Windows", "Joint", "Reason"], exclusions), ""]
    lines += ["## Reading", ""]
    for W in (30, 60):
        for con in ("stress", "load"):
            s = result["windows"][str(W)]["R1"]["summary"][con]
            names = model_names(W, "R1")
            readings = {label: [n for n in names if s["differences"][n]["reading"] == label] for label in ("model better", "I better", "no clear difference")}
            sentence = f"At {W} s, transfer {con} AUROC for I is {fmt(s['means']['I'])}."
            if readings["model better"]:
                sentence += " The family-resampled interval favors " + ", ".join(readings["model better"]) + "."
            if readings["I better"]:
                sentence += " It favors I over " + ", ".join(readings["I better"]) + "."
            if readings["no clear difference"]:
                sentence += " There is no clear difference for " + ", ".join(readings["no clear difference"]) + "."
            lines += [sentence, ""]
    s = result["windows"]["30"]["R1"]["summary"]
    for con, r in s.items():
        cap = r["cap_sensitivity"]
        ci = cap["families_and_persons"]
        lines += [f"The uncapped NN2 sensitivity at 30 s gives {con} AUROC {fmt(r['means']['NN2_NOCAP'])}, compared with {fmt(r['means']['NN2'])} with the cap. Uncapped minus capped is {fmt(cap['difference'])}, with family/person 95% interval [{fmt(ci['lo'])}, {fmt(ci['hi'])}].", ""]
    for con in ("stress", "load"):
        within = result["windows"]["30"]["R2"]["summary"][con]
        g30, g60 = result["transfer_gap"]["30"][con]["NN2"], result["transfer_gap"]["60"][con]["NN2"]
        lines += [f"Within-dataset {con} at 30 s gives NN1 AUROC {fmt(within['means']['NN1'])}, NN2 {fmt(within['means']['NN2'])} and I {fmt(within['means']['I'])}. The NN2 R2 minus R1 gap is {fmt(g30['difference'])} at 30 s and {fmt(g60['difference'])} at 60 s.", ""]
    short = result["windows"]["10"]["R1"]["summary"]["stress"]
    lines += [f"At 10 s, transfer stress AUROC is {fmt(short['means']['I'])} for I, {fmt(short['means']['NN1'])} for NN1 and {fmt(short['means']['NN2'])} for NN2. The reading rule gives NN1 {short['differences']['NN1']['reading']} and NN2 {short['differences']['NN2']['reading']}.", ""]
    for con, across in result["windows"]["30"]["R3"]["summary"].items():
        lines += [f"Across constructs at 30 s, {con} NN2 AUROC is {fmt(across['means']['NN2'])} against I {fmt(across['means']['I'])}. The reading is {across['differences']['NN2']['reading']}.", ""]
    lines += ["## Fixed methods and documented choices", "",
        "R1 holds out the complete dataset family and trains on the same primary construct. R2 uses participant GroupKFold with up to five folds within each dataset. R3 trains on the opposite construct. Both calibration folds and all sessions of a participant stay together. Three fixed seeds are averaged for R1 at 30 and 60 s. Other settings use seed zero. Early stopping uses 15% of training persons, rounded up. Imputation and the final fitted scaler see only optimization persons. The optimizer runs at most 40 epochs with patience five.", "",
        "HRVX uses the 21 prespecified extended HRV features as departures from unit-fold calibration medians. Its LR, RF and HGB recipes match the 12A brief. NN1 uses the 46 stored ALL statistics plus HRVX. Registered ALL statistics use X.load_z in the held-out family frame. Other ALL statistics use calibration-median departures divided by the median other-family dataset spread, using the dataset median of unit-fold resting IQR/1.349 spreads exactly as 12A. Median imputation, fitted missingness indicators and standard scaling are learned only from optimization windows. NN2 uses the specified three convolutions and masked mean/max pooling. NN3 uses a one-layer bidirectional GRU with packed sequences. AdamW uses learning rate 0.001, weight decay 0.0001 and batch 512.", "",
        "Training datasets each have mass one, split equally between rest and task. The cap is 2,000 windows per dataset and class with seed zero. Optimization and validation subsets are capped separately after splitting persons. Weighted binary cross-entropy uses training weights normalized to mean one. Validation loss uses dataset/class weights. NN2_NOCAP removes both caps. The I threshold uses the evaluated family's component frame and the first maximizer of unweighted pooled training balanced accuracy exactly as 12A, on the exact optimization windows of its paired model. Thresholds are averaged across neural seeds. Models use probability 0.5. Predictions are averaged across seeds before thresholding.", "",
        "Beat selection calls RecStream.sel for the stored t0 and W. Valid-stretch IDs supply run IDs as in iter6_windows. Sequences keep valid intervals in order. The first difference starts at zero and can bridge an excluded interval after filtering. The first ceil(2.5W) intervals are retained if a sequence exceeds its padded length. Calibration center and SD come from the saved beat table. CNN normalization includes padded positions. Pooling excludes padding. RAW uses RR seconds and its first difference.", "",
        "Mean HR is 60000 divided by mean RR in milliseconds, matching the stored convention. HR SD and extrema use instantaneous HR. RMSSD and pNN use adjacent intervals in valid stretches. SDNN uses sample SD. SD1 and SD2 match stored formulas. Sample entropy uses m=2, radius 0.2 sample SD and distinct template pairs with matched start positions. Zero match counts are undefined. DFA uses scales 4 through 16, linear detrending and boxes from both ends with at least 16 intervals.", "",
        "Lomb–Scargle uses a fixed 0.001 Hz grid with exact band edges. The 0.0033–0.40 Hz integral is normalized to sample RR variance in ms². LF is 0.04–0.15 Hz and HF is 0.15–0.40 Hz. Normalized units divide by LF plus HF. Frequency features are undefined at 10 s. Thirty-second windows contain little information about the low end of LF. These features are fixed short-window comparisons rather than reliable long-record spectral estimates.", "",
        "Primary AUROC averages calibration folds within units, then units within datasets, then datasets equally. All reported comparisons at a window length use one joint window mask across regimes and models. Available 12A score files also enter that mask. A model wins only when the family/person bootstrap interval of model minus I lies above zero. The opposite interval favors I. Intervals crossing zero mean no clear difference. Both bootstrap variants use stats_ci.hier_boot with 2,000 replicates and seed zero. Secondary pooled metrics average equally across datasets. The transfer gap uses identical windows and units.", ""]
    found = sorted({p for paths in result["combined_ml_sources"].values() for p in paths})
    lines += [(f"The common masks include {len(found)} available 12A score files." if found else "No 12A score files were present at assembly. The saved scores support a later combined intersection without retraining."), "",
        "Extraction, keyed joins, score ranges, fit coverage, grouped split isolation, fold-average reproduction, report tables and transfer equality were checked against the saved data. No evaluated labels enter fitting, preprocessing, early stopping or model choice. Participant and unit identifiers are confined to scratch score artifacts and are omitted from this report and the aggregate JSON.", "", "DONE"]
    (OUT/"NN.md").write_text("\n".join(lines)+"\n")


def verify():
    result = json.loads((OUT/"nn.json").read_text())
    report_text = (OUT/"NN.md").read_text()
    assert report_text.rstrip().splitlines()[-1] == "DONE"
    assert ";" not in report_text
    primary = report_text.split("## Secondary")[0]
    report_rows = [line.split("|")[1:-1] for line in primary.splitlines() if line.startswith("| ")][2:]
    observed = {tuple(v.strip() for v in row[:3]+[row[6]]): [v.strip() for v in row] for row in report_rows}
    assert len(observed) == len(report_rows)
    secondary_text = report_text.split("## Secondary dataset-mean metrics")[1].split("## Transfer gap")[0]
    secondary_rows = [[v.strip() for v in line.split("|")[1:-1]] for line in secondary_text.splitlines() if line.startswith("| ")][2:]
    secondary_observed = {tuple(row[:4]): row for row in secondary_rows}
    gap_text = report_text.split("## Transfer gap on identical windows")[1].split("## Extraction checks")[0]
    gap_rows = [[v.strip() for v in line.split("|")[1:-1]] for line in gap_text.splitlines() if line.startswith("| ")][2:]
    gap_observed = {tuple(row[:3]): row for row in gap_rows}
    for W, regimes in result["windows"].items():
        tables = {r: pd.read_parquet(SCRATCH/f"scores_W{W}_{r}.parquet") for r in regimes}
        masks, _ = evaluated_tables(int(W), tables)
        for regime, d in tables.items():
            names = model_names(int(W), regime)
            assert not d.duplicated(KEYS).any()
            for n in names:
                s = d[n].dropna()
                assert len(s) > 0 and s.between(0, 1).all()
            stored_mask = pd.read_parquet(SCRATCH/f"mask_W{W}_{regime}.parquet")
            assert np.array_equal(masks[regime], stored_mask.joint_mask)
            for row in regimes[regime]["per_dataset"]:
                idx = np.flatnonzero(d.corpus.to_numpy() == row["corpus"])
                dd = d.iloc[idx].reset_index(drop=True)
                mask = masks[regime][idx]
                assert mask.sum() == row["joint_windows"]
                for name in BASE+names:
                    auc = P.fold_avg_auc(dd, np.where(mask, dd[name], np.nan))
                    assert np.isclose(auc, row["per_unit"][name], atol=1e-12)
                    y, score = dd.y.to_numpy()[mask], dd[name].to_numpy(float)[mask]
                    sec = row["secondary"][name]
                    assert np.isclose(roc_auc_score(y, score), sec["pooled_auroc"], atol=1e-12)
                    if name in names:
                        assert np.isclose(balanced_accuracy_score(y, score >= .5), sec["balanced_accuracy"], atol=1e-12)
                        assert np.isclose(f1_score(y, score >= .5, average="macro"), sec["macro_f1"], atol=1e-12)
                    elif name == "I":
                        for paired in names:
                            pred = score >= dd["threshold_I_"+paired].to_numpy(float)[mask]
                            v = sec["thresholded_by_model_training"][paired]
                            assert np.isclose(balanced_accuracy_score(y, pred), v["balanced_accuracy"], atol=1e-12)
                            assert np.isclose(f1_score(y, pred, average="macro"), v["macro_f1"], atol=1e-12)
            for con, s in regimes[regime]["summary"].items():
                rr = [r for r in regimes[regime]["per_dataset"] if r["construct"] == con]
                for n, avg in s["means"].items():
                    assert np.isclose(avg, np.mean([r["per_unit"][n] for r in rr]), atol=1e-12)
                    row = observed[(W, regime, con, n)]
                    assert row[3:8] == [str(s["datasets"]), str(s["families"]), str(s["units"]), n, fmt(avg)]
                    if n != "I":
                        diff = s["differences"][n]
                        ci, pci = diff["families_and_persons"], diff["persons"]
                        assert row[8:] == [fmt(diff["difference"]), f"[{fmt(ci['lo'])}, {fmt(ci['hi'])}]",
                            f"[{fmt(pci['lo'])}, {fmt(pci['hi'])}]", str(diff["datasets_beating_I"]), diff["reading"]]
                for name, sec in s["secondary"].items():
                    for metric in ("pooled_auroc", "balanced_accuracy", "macro_f1"):
                        assert np.isclose(sec[metric], np.mean([r["secondary"][name][metric] for r in rr]), atol=1e-12)
                    values = [fmt(sec[k]) for k in ("pooled_auroc", "I_pooled_auroc", "balanced_accuracy", "I_balanced_accuracy", "macro_f1", "I_macro_f1")]
                    assert secondary_observed[(W, regime, con, name)][4:] == values
        if "R2" in regimes:
            u1 = pd.read_parquet(SCRATCH/f"units_W{W}_R1.parquet")
            u2 = pd.read_parquet(SCRATCH/f"units_W{W}_R2.parquet")
            paired = u1.merge(u2, on=["corpus", "unit", "participant", "channel", "construct"], suffixes=("_R1", "_R2"), validate="one_to_one")
            for con, saved in result["transfer_gap"][W].items():
                g = paired[paired.construct == con]
                for name, v in saved.items():
                    difference = (g[name+"_R2"]-g[name+"_R1"]).groupby(g.corpus).mean().mean()
                    assert np.isclose(difference, v["difference"], atol=1e-12)
                    assert gap_observed[(W, con, name)][3:] == [fmt(v["difference"]), f"[{fmt(v['lo'])}, {fmt(v['hi'])}]"]
    for t in result["training"]:
        assert not t["fitting_test_group_overlap"] and not t["test_label_choice"]
        for f in t["fits"]:
            assert not f["group_overlap"]
            assert f["training_seconds"] > 0
            if t["regime"] == "R1":
                assert all(X.donor(c, held) for c in f["train_datasets"] for held in f["test_datasets"])
            if f["epochs"] is not None:
                assert 1 <= f["best_epoch"] <= f["epochs"] <= 40
            if f["capped"]:
                assert max(v["windows"] for v in f["training_sizes"]) <= 2000
            if t["name"] == "NN1":
                assert f["NN1_personal_frame"] == "12A_exact_other_family"
        assert t["I_threshold_convention"] == "12A_target_frame_unweighted_training_BA"
    # No identifier fields in aggregate output or report. Short IDs can coincide
    # with ordinary numbers, so only check long strings by substring.
    data, _ = load(30)
    for col in ("unit", "participant"):
        assert all(str(v) not in report_text for v in data[col].unique() if len(str(v)) >= 8)
    assert '"participant":' not in (OUT/"nn.json").read_text()
    assert '"unit":' not in (OUT/"nn.json").read_text()
    print("Verified all saved scores, per-dataset and headline AUROCs, masks, fit diagnostics and report completion.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prepare", "hrvx", "r1", "r2", "refresh-thresholds", "assemble", "verify", "smoke"])
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if args.stage == "prepare":
        prepare()
    elif args.stage == "assemble":
        assemble()
    elif args.stage == "verify":
        verify()
    elif args.stage == "refresh-thresholds":
        refresh_thresholds()
    else:
        if args.stage != "hrvx" and args.device == "cuda":
            import torch
            assert torch.cuda.is_available(), "GPU stage must run outside sandbox"
            print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}", flush=True)
            write_json(SCRATCH/"runtime_torch.json", dict(torch=torch.__version__, cuda=torch.version.cuda,
                GPU=torch.cuda.get_device_name(0), packages={p: importlib.metadata.version(p) for p in
                ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")}))
        run_stage(args.stage, args.device, args.stage == "smoke")


if __name__ == "__main__":
    main()
