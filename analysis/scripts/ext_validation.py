"""External evaluation of the index I and the extended index I+ (called J in this code). See external/README.md.

Stages (outputs under runs/external):
    development   I+, its terms and the comparators on the development datasets, for ext_report.py and ext_posthoc.py
    selftest      rebuild windows of three development datasets through this adapter and compare with the benchmark
    beats         detect beats with the detector of the paper (MIST from cached ECG arrays, Autonomic Aging from Tier S)
    windows       fit the resting reference, build windows, score I, I+ and every comparator
Nothing is fitted to external data. The scaling constants come from the development datasets (tag paper3).

    python scripts/ext_validation.py development|selftest
    python scripts/ext_validation.py beats|windows MIST|AutonomicAging
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import paper_numbers as P  # noqa: E402
import iter6_windows as W6  # noqa: E402
import iter18_prototype as J  # noqa: E402
from src.cardiac_index import beats as BT, benchmark as B, intervals as IV, stream as S  # noqa: E402

X, M, RS = P.X, P.M, P.RS
ROOT = Path(os.environ.get("EXT_ROOT", "runs/external"))
BRIDGE = bool(os.environ.get("EXT_BRIDGE"))     # post hoc sensitivity: bridge invalid samples (all gaps <= 0.25 s)
MIST = Path("data/external/MIST")                # <session>_<segment>.npz and .json, see external/README.md
AGING = Path("data/processed/AutonomicAging/signals")
WORKERS = int(os.environ.get("WORKERS", 4))
CALIB_S = 180.0
SEGMENTS = {"EO": ("calib", "rest", 0.0), "AC1": ("cond", None, 1.0), "AC2": ("cond", None, 2.0),
            "AC3": ("cond", None, 3.0), "AC4": ("cond", None, 4.0), "SC": ("cond", "recovery", np.nan)}
SESSION = {"control": "load", "stress": "stress"}
WINDOWS = {"MIST": (10, 15, 30, 60, 90, 120), "AutonomicAging": (30, 60)}
NAMES = ["I"] + P.COMPARATORS
KEEP = ["corpus", "participant", "unit", "channel", "fold", "n_folds", "calib_s_used", "rec", "t0", "role", "construct",
        "level", "name", "coverage", "art_frac", "n_beats"]
TERMS = ["dh", "df", "drho", "dpattern"]


def frozen_mode():
    M.SCALE_MODE, M.CENTER_C0, X.SCALE_TAG, X.FAMILY_EXCLUDE = "global", 0.0, None, True


# ------------------------------------------------------------------------------------------------ beats

def _mist_beats(job):
    cond, seg, pid = job
    dst = ROOT / "beats/MIST" / f"{pid}_{cond}_{seg}.parquet"
    if dst.exists():
        return None
    with np.load(MIST / f"{cond}_{seg}.npz") as z:
        x = z[pid].astype(float)
    t = np.arange(len(x)) / 1000.0
    # invalid samples (acquisition sentinel in the release) split the signal, as masked samples do in the benchmark
    if BRIDGE:
        t, x = t[np.isfinite(x)], x[np.isfinite(x)]
    ts, rid, runs = [], [], BT._runs(t, np.isfinite(x), 1000.0)
    for k, (a, b) in enumerate(runs):
        bt, _ = BT.detect_run(x[a:b], t[a:b], 1000.0, "ecg")
        ts.append(bt)
        rid.append(np.full(len(bt), k, np.int32))
    d = pd.DataFrame({"t": np.concatenate(ts) if ts else np.empty(0),
                      "run_id": np.concatenate(rid) if rid else np.empty(0, np.int32)})
    d.to_parquet(dst, index=False)
    return dict(pid=pid, cond=cond, seg=seg, dur=len(x) / 1000.0, beats=len(d), runs=len(runs),
                missing=int(np.isnan(x).sum()))


def _aging_beats(rel):
    from src.data import tier_s
    pid = rel.split("/")[0]
    dst = ROOT / "beats/AutonomicAging" / f"{pid}.parquet"
    side = dst.with_suffix(".json")
    if side.exists():
        return json.loads(side.read_text())
    rec = tier_s.read_recording(AGING / rel)
    ch = [r.channel_id for r in rec.channels if "ecg" in r.channel_id.lower()][0]     # first listed ECG channel
    b = BT.extract(rec, ch, "ecg")
    pd.DataFrame({"t": b.t, "run_id": b.run_id}).to_parquet(dst, index=False)
    lab = pd.read_parquet(AGING / rel / "labels.parquet")          # 25 people have no released age, one no sex or BMI
    lab = lab.set_index("item").value if "item" in lab else pd.Series(dtype=float)
    row = dict(pid=pid, channel=ch, dur=float(max((r[1] for r in b.runs), default=0.0)), beats=len(b.t), runs=len(b.runs),
                age_group=float(lab.get("Age_group", np.nan)), sex=float(lab.get("Sex", np.nan)),
                bmi=float(lab.get("BMI", np.nan)))
    side.write_text(json.dumps(row))
    return row


def beats(which):
    (ROOT / "beats" / which).mkdir(parents=True, exist_ok=True)
    if which == "MIST":
        jobs = [(c, s, p) for c in SESSION for s in SEGMENTS
                for p in json.loads((MIST / f"{c}_{s}.json").read_text())["participants"]]
        fn = _mist_beats
    else:
        jobs = ["/".join(p.parent.relative_to(AGING).parts) for p in sorted(AGING.glob("*/*/*/recording.json"))]
        fn = _aging_beats
    t0 = time.time()
    with mp.Pool(WORKERS) as pool:
        rows = [r for r in pool.imap_unordered(fn, jobs, chunksize=4) if r]
    f = ROOT / f"{which}_beats.csv"
    if rows:
        d = pd.DataFrame(rows)
        if f.exists():
            d = pd.concat([pd.read_csv(f, dtype={"pid": str}), d], ignore_index=True)
            d = d.drop_duplicates([c for c in ("pid", "cond", "seg") if c in d], keep="last")
        d.to_csv(f, index=False)
    print(which, "beat files", len(jobs), "new", len(rows), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ windows and scores

def _clip(block, t0, W):
    """Valid intervals that open at or after t0 and close before t0 + W, as in the benchmark replay of J."""
    t, x, s = block
    lo, hi = np.searchsorted(t, [t0, t0 + W])
    while lo < hi and t[lo] - x[lo] < t0 - 1e-8:
        lo += 1
    return t[lo:hi], x[lo:hi], s[lo:hi]


def add_j(d: pd.DataFrame, blocks: dict, W: int) -> np.ndarray:
    """J per window of one (unit, channel, fold) frame d that already carries I. blocks: rec -> (t, rr, seg) valid only."""
    out = np.full(len(d), np.nan)
    cal = d[d.role == "calib_fit"]
    if cal.empty:
        return out
    seqs = []
    for rec, g in cal.groupby("rec"):
        t, x, s = blocks[rec]
        m = np.zeros(len(t), bool)
        for a in g.t0:
            m |= (t - x >= a - 1e-8) & (t >= a) & (t < a + W)
        seqs.append((t[m], x[m], s[m]))
    try:
        ref = J.reference([_clip(blocks[r.rec], r.t0, W) for r in cal.itertuples()], seqs)
    except ValueError:
        return out
    for i, r in enumerate(d.itertuples()):
        if r.role != "calib_fit" and np.isfinite(r.I):
            out[i] = J.score(r.I, _clip(blocks[r.rec], r.t0, W), ref)[0]
    return out


def score_raw(raw: pd.DataFrame, W: int, corpus: str, const: pd.Series) -> pd.DataFrame:
    """Manuscript scores for raw window features of one corpus, using development constants only."""
    M.FIXED_SCALE = const
    z = M.standardise(raw, scale_mode="fixed").reset_index(drop=True)
    v = P.scores(z, W)
    out = raw[KEEP].reset_index(drop=True).copy()
    for k in NAMES + ["C_K", "C_D", "C_S"]:
        out[k] = v[k]
    return out


def terms(d: pd.DataFrame, blocks: dict, W: int) -> np.ndarray:
    """The four changes that enter I+, per window of one (unit, channel, fold) frame, as add_j sees them."""
    out = np.full((len(d), 4), np.nan)
    cal = d[d.role == "calib_fit"]
    if cal.empty:
        return out
    seqs = []
    for rec, g in cal.groupby("rec"):
        t, x, s = blocks[rec]
        m = np.zeros(len(t), bool)
        for a in g.t0:
            m |= (t - x >= a - 1e-8) & (t >= a) & (t < a + W)
        seqs.append((t[m], x[m], s[m]))
    try:
        ref = J.reference([_clip(blocks[r.rec], r.t0, W) for r in cal.itertuples()], seqs)
    except ValueError:
        return out
    for i, r in enumerate(d.itertuples()):
        if r.role == "calib_fit" or r.rec not in blocks:
            continue
        v, x = J._features(_clip(blocks[r.rec], r.t0, W))
        ok = bool(ref.paths) and len(x) >= 12
        out[i] = [*(v - ref.baseline), (J._distance(J._views(x), ref.paths) - ref.origin).sum() if ok else 0.0]
    return out


def _unit_windows(job):
    """One calibration unit: stream, windows of every length and the valid interval blocks per fold."""
    warnings.simplefilter("ignore")
    corpus, ident, ivs, spans, Ws, single = job
    B.load_intervals = lambda c, rel, ch: ivs.get(rel)
    chans = [{"ch": "ecg", "modality": "ecg", "site": "chest"}]
    rows, blocks = {W: [] for W in Ws}, {}
    for b, sp in S.unit_streams(corpus, spans, spans[spans.role == "calib"], chans, CALIB_S, single_fold=single):
        meta = {k: b[k].iloc[0] for k in ("channel", "modality", "site", "fold", "n_folds", "calib_s_used")}
        v = b[b.valid]
        blocks[int(meta["fold"])] = {r: g.sort_values("t")[["t", "rr", "seg"]].to_numpy(float).T
                                     for r, g in v.groupby("rec")}
        b = b.assign(run=b.seg)
        for W in Ws:
            rows[W] += [r | ident | meta for r in W6.window_rows(b, sp, W)]
    return ident["unit"], rows, blocks


def _attach_j(job):
    d, blocks, W = job
    return add_j(d, blocks, W)


def schedule(spans: pd.DataFrame, n_folds: int, Ws) -> dict:
    """Scheduled evaluation windows before the coverage rule (withheld rest is counted by the caller per fold)."""
    out = {}
    for W in Ws:
        out[W] = {n: int(max(0, np.floor((r.t1 - r.t0 - W) / (W / 2) + 1e-9) + 1)) for n, r in
                  zip(spans.name, spans.itertuples()) if r.role == "cond"}
    return out


def jobs_mist():
    info = pd.read_csv(ROOT / "MIST_beats.csv", dtype={"pid": str})
    out = []
    for (pid, cond), g in info.groupby(["pid", "cond"]):
        ivs, sp = {}, []
        for r in g.itertuples():
            b = pd.read_parquet(ROOT / "beats/MIST" / f"{pid}_{cond}_{r.seg}.parquet")
            rec = f"{cond}_{r.seg}"
            ivs[rec] = IV.from_beats(b.t.to_numpy(), b.run_id.to_numpy())
            role, con, lev = SEGMENTS[r.seg]
            sp.append((role, con or SESSION[cond], lev, r.seg, rec, 0.0, r.dur))
        sp = pd.DataFrame(sp, columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
        ident = dict(corpus="MIST", participant=pid, unit=f"{pid}/{cond}", calib_borrowed=False)
        out.append(("MIST", ident, ivs, sp, WINDOWS["MIST"], False))
    return out


def jobs_aging():
    info = pd.read_csv(ROOT / "AutonomicAging_beats.csv", dtype={"pid": str})
    out = []
    for r in info.itertuples():
        b = pd.read_parquet(ROOT / "beats/AutonomicAging" / f"{r.pid}.parquet")
        ivs = {"rest": IV.from_beats(b.t.to_numpy(), b.run_id.to_numpy())}
        sp = pd.DataFrame([("calib", "rest", 0.0, "calib", "rest", 0.0, CALIB_S),
                           ("rest", "rest", 0.0, "later_rest", "rest", CALIB_S, r.dur)],
                          columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
        ident = dict(corpus="AutonomicAging", participant=r.pid, unit=r.pid, calib_borrowed=False)
        out.append(("AutonomicAging", ident, ivs, sp, WINDOWS["AutonomicAging"], True))
    return out


def windows(which):
    frozen_mode()
    t0 = time.time()
    jobs = jobs_mist() if which == "MIST" else jobs_aging()
    Ws = WINDOWS[which]
    with mp.Pool(WORKERS) as pool:
        const = dict(zip(Ws, pool.map(_const, [(W, which) for W in Ws])))
        print("constants", f"{time.time() - t0:.0f}s", flush=True)
        res = pool.map(_unit_windows, jobs, chunksize=2)
        print("windows", f"{time.time() - t0:.0f}s", flush=True)
        blocks = {u: b for u, _, b in res}
        for W in Ws:
            rows = [r for _, rr, _ in res for r in rr[W]]
            raw = pd.DataFrame(rows)
            raw["level"] = pd.to_numeric(raw.level, errors="coerce")
            X._GLOBAL.clear(), RS._CACHE.clear()
            RS.rest_const = lambda tag, w, c, _r=const[W][1]: _r       # development constants computed above
            X.scale_const = lambda tag, w, c, _a=const[W][0]: _a
            s = score_raw(raw, W, which, const[W][0])
            parts = [g.index.to_numpy() for _, g in s.groupby(["unit", "fold"], sort=False)]
            js = pool.map(_attach_j, [(s.loc[i], blocks[s.unit[i[0]]][int(s.fold[i[0]])], W) for i in parts], chunksize=4)
            s["J"] = np.nan
            for i, v in zip(parts, js):
                s.loc[i, "J"] = v
            s.to_parquet(ROOT / f"{which}_W{W}.parquet", index=False)
            print(which, W, len(s), f"{time.time() - t0:.0f}s", flush=True)


def _const(a):
    W, corpus = a
    frozen_mode()
    return X.scale_const(P.CONST_TAG, W, corpus), RS.rest_const(P.CONST_TAG, W, corpus)


# ------------------------------------------------------------------------------------------------ development datasets

def _development(a):
    """Benchmark windows of one development dataset with I+ and its terms, on the common windows of all comparators."""
    warnings.simplefilter("ignore")
    c, W = a
    frozen_mode()
    z = X.load_z(P.TAG, W, c)
    if z is None:
        return None
    z = z.reset_index(drop=True)
    v = P.scores(z, W)
    d = z[KEEP].copy()
    for n in NAMES:
        d[n] = np.asarray(v[n], float)
    d["use"] = P.joint_mask({n: v[n] for n in NAMES}) & np.isfinite(d.I) & (d.role != "calib_fit")
    d["J"], d[TERMS] = np.nan, np.nan
    b = pd.read_parquet(P.RUNS.parent / "stream_beats" / f"{c}.parquet", columns=M.KEYS + ["rec", "valid", "rr", "t", "seg"])
    b = b[b.valid & b.channel.isin(d.channel.unique())]
    blocks = {k: {r: h.sort_values("t")[["t", "rr", "seg"]].to_numpy(float).T for r, h in g.groupby("rec")}
              for k, g in b.groupby(M.KEYS, sort=False)}
    for k, g in d.groupby(M.KEYS, sort=False):
        q = g[(g.role == "calib_fit") | g.use]
        if g.use.any():
            d.loc[q.index, "J"] = add_j(q, blocks[k], W)
            d.loc[q.index, TERMS] = terms(q, blocks[k], W)
    return d[d.use].drop(columns="use")


def development():
    ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [(c, W) for c in X.CONDS if X.headline(c) for W in (30, 60)]
    with mp.Pool(WORKERS) as pool:
        res = dict(zip(jobs, pool.map(_development, jobs, chunksize=1)))
    for W in (30, 60):
        d = pd.concat([r for (_, w), r in res.items() if w == W and r is not None], ignore_index=True)
        d.to_parquet(ROOT / f"development_W{W}.parquet", index=False)
        print("development", W, len(d), "datasets", d.corpus.nunique(), "without I+", int(d.J.isna().sum()), flush=True)


# ------------------------------------------------------------------------------------------------ self-test

def _selftest(a):
    """Rebuild windows and scores from the beat streams and compare I, dHR, the norm and I+ with the benchmark."""
    c, W = a
    frozen_mode()
    bt = pd.read_parquet(P.RUNS.parent / "stream_beats" / f"{c}.parquet")
    sp = pd.read_parquet(P.RUNS.parent / "stream_beats" / f"{c}__spans.parquet")
    ch = bt.channel.iloc[0]
    bt, sp = bt[bt.channel == ch].assign(run=lambda d: d.seg), sp[sp.channel == ch]
    units = list(dict.fromkeys(bt.unit))[:6]
    rows, blocks = [], {}
    for k, b in bt[bt.unit.isin(units)].groupby(["unit", "fold"], sort=False):
        q = sp[(sp.unit == k[0]) & (sp.fold == k[1])]
        rows += [r | {i: b[i].iloc[0] for i in W6.IDENT} for r in W6.window_rows(b, q, W)]
        blocks[k] = {r: g.sort_values("t")[["t", "rr", "seg"]].to_numpy(float).T for r, g in b[b.valid].groupby("rec")}
    raw = pd.DataFrame(rows)
    raw["level"] = pd.to_numeric(raw.level, errors="coerce")
    s = score_raw(raw, W, c, X.scale_const(P.CONST_TAG, W, c))
    s["J"] = np.nan
    for k, g in s.groupby(["unit", "fold"], sort=False):
        s.loc[g.index, "J"] = add_j(g, blocks[k], W)
    key = ["unit", "fold", "rec", "t0", "role", "name"]
    z = X.load_z(P.TAG, W, c).reset_index(drop=True)
    v = P.scores(z, W)
    ref = z[key].assign(**{n: v[n] for n in ("I", "H_HR", "H_dep4")})
    m = s.merge(ref, on=key, suffixes=("", "_ref"))
    q = pd.read_parquet(ROOT / f"development_W{W}.parquet")
    q = q[q.corpus == c].rename(columns={"J": "J_ref"})
    j = s.merge(q[["unit", "fold", "rec", "t0", "role", "name", "J_ref"]], on=key)
    err = {n: float(np.nanmax(np.abs(m[n] - m[n + "_ref"]))) for n in ("I", "H_HR", "H_dep4")}
    return dict(corpus=c, W=W, rows=len(s), matched=len(m), j_rows=len(j), J_err=float(np.nanmax(np.abs(j.J - j.J_ref))),
                j_nan=int(j.J.isna().sum()), **err)


def selftest():
    with mp.Pool(6) as pool:
        r = pd.DataFrame(pool.map(_selftest, [(c, W) for c in ("WESAD", "MAUS", "DMDT_EXP3") for W in (30, 60)]))
    print(r.to_string())
    r.to_csv(ROOT / "selftest.csv", index=False)
    assert (r.matched == r.rows).all() and r[["I", "H_HR", "H_dep4", "J_err"]].max().max() < 1e-8
    print("SELFTEST PASSED")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("development", "selftest"):
        {"development": development, "selftest": selftest}[cmd]()
    else:
        {"beats": beats, "windows": windows}[cmd](sys.argv[2])
