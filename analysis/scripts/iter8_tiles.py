"""Iteration 8: chronic load in the wild - TILES-2018 hospital workers (10 weeks of work shifts, chest-garment ECG as
15-s snippets every 5 min; daily stress / anxiety / affect surveys; perceived stress, energy-fatigue, emotional
well-being and work engagement before and after the 10 weeks).

Scoring (training-free, label-free): one calibration unit per person; the reference model is fitted on still snippets
(no steps, low activity intensity) spread over the person's first three shifts (~3 min of beats, the benchmark's
calibration length); every snippet of every later shift is scored against it with the same 10-s window statistics
as the lab benchmark, standardised with the lab's global spread constants and scaled by the lab's rest-calibrated
constants (median over all lab corpora): I = (K~ + D~ + S~)/sqrt(3); ΔHR against the calibration snippets. Only still
windows are kept (no steps within +-30 s, activity intensity below the person's median), so walking does not drive
the index.

Analyses (reports/benchmark/iter8/tiles.json):
1. Day level, within person: shift mean of I and ΔHR vs the stress, anxiety and negative-affect ratings given during
   the shift or up to 4 h after it (Spearman over the person's shifts, averaged over persons).
2. Ten weeks, between persons: the person's mean I over shifts after the first week (departure from their own early
   norm) and its slope over the weeks vs the post - pre change in perceived stress (PSS), energy-fatigue and
   emotional well-being (RAND-36) and work engagement (UWES), and vs the mean daily stress rating.

    TMPDIR=runs/tmp python scripts/iter8_tiles.py [--stage score|index|analyse]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.cardiac_index import benchmark as BM, stream as ST  # noqa: E402

CORPUS = "TILES-2018"
STORE = REPO / "data/processed" / CORPUS / "signals"
BEATS = REPO / "data/derived/beats_tiles_v1"
SURV = Path.home() / "Datasets/NEW/TILES-2018/data/surveys/scored"
RUN8 = Path("runs/iter8/tiles")
OUT8 = REPO / "reports/benchmark/iter8"
CH = [{"ch": "om_ecg", "modality": "ecg", "site": "chest"}]
W = 10
CALIB_S = 180.0


def load_1hz(rec_dir: Path, ch: str) -> tuple[np.ndarray, np.ndarray]:
    ts, vs = [], []
    for f in sorted(rec_dir.glob(f"{ch}.r*.t.npy")):
        ts.append(np.load(f))
        vs.append(np.load(str(f).replace(".t.npy", ".npy")).astype(float))
    if not ts:
        return np.empty(0), np.empty(0)
    t, v = np.concatenate(ts), np.concatenate(vs)
    o = np.argsort(t)
    return t[o], v[o]


def rec_info(rel: str) -> dict | None:
    d = STORE / rel
    runs = BEATS / CORPUS / rel / "om_ecg.runs.parquet"
    if not runs.exists():
        return None
    ch = pd.read_parquet(d / "channels.parquet")
    if "channel_id" not in ch:
        return None
    e = ch[ch.channel_id == "om_ecg"]
    if e.empty:
        return None
    abs0 = float((e.t0_device_clock_s - e.t0_recording_clock_s).median())      # unix time of recording clock 0
    rj = json.loads((d / "recording.json").read_text())
    uuid = next((Path(f["path"]).name.split(".")[0] for f in rj.get("raw_files", []) if "omsignal/ecg/" in f["path"]),
                None)
    r = pd.read_parquet(runs)
    ts, steps = load_1hz(d, "om_steps")
    ti, inten = load_1hz(d, "om_intensity")
    return {"rel": rel, "abs0": abs0, "uuid": uuid, "runs": r, "steps": (ts, steps), "inten": (ti, inten)}


def motion(info: dict, t0: np.ndarray, t1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steps within [t0 - 30, t1 + 30] and mean activity intensity within [t0, t1]."""
    ts, st = info["steps"]
    ti, it = info["inten"]
    cs = np.r_[0, np.cumsum(np.nan_to_num(st))]
    a, b = np.searchsorted(ts, t0 - 30), np.searchsorted(ts, t1 + 30)
    steps = cs[b] - cs[a] if len(ts) else np.full(len(t0), np.nan)
    ci = np.r_[0, np.cumsum(np.nan_to_num(it))]
    a, b = np.searchsorted(ti, t0), np.searchsorted(ti, t1)
    n = b - a
    inten = np.where(n > 0, (ci[b] - ci[a]) / np.maximum(n, 1), np.nan) if len(ti) else np.full(len(t0), np.nan)
    return steps, inten


def score_person(pdir: str) -> pd.DataFrame | None:
    warnings.simplefilter("ignore")
    BM.BEATS = BEATS
    rels = [str(p.relative_to(STORE)) for p in sorted((STORE / pdir).glob("*/*")) if p.is_dir()]
    infos = [i for i in (rec_info(r) for r in rels) if i is not None and len(i["runs"]) >= 10]
    if len(infos) < 4:
        return None
    infos.sort(key=lambda i: i["abs0"])
    # calibration: still snippets spread over the first three shifts
    cand = []
    for i in infos[:3]:
        r = i["runs"]
        st, it = motion(i, r.t0.to_numpy(), r.t1.to_numpy())
        cand.append(pd.DataFrame({"rec": i["rel"], "t0": r.t0, "t1": r.t1, "steps": st, "inten": it}))
    cand = pd.concat(cand, ignore_index=True)
    lim = np.nanmedian(cand.inten)
    still = cand[(cand.steps == 0) & (cand.inten <= lim)]
    if len(still) < 12:
        return None
    need = int(np.ceil(CALIB_S / max(float((still.t1 - still.t0).median()), 1.0))) + 2
    pick = still.iloc[np.unique(np.linspace(0, len(still) - 1, min(need, len(still))).round().astype(int))]
    calib = pick[["rec", "t0", "t1"]].reset_index(drop=True)
    calib_keys = set(zip(calib.rec, calib.t0.round(3)))
    # spans: every snippet of every shift (calibration snippets are left out of the scored spans)
    sp = []
    for k, i in enumerate(infos):
        for r in i["runs"].itertuples():
            if (i["rel"], round(r.t0, 3)) in calib_keys:
                continue
            sp.append(("cond", "work", k, f"shift{k:03d}", i["rel"], r.t0, r.t1))
    sp = pd.DataFrame(sp, columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
    rows = []
    for beats, spans in ST.unit_streams(CORPUS, sp, calib, CH, CALIB_S, single_fold=True):
        meta = {k: beats[k].iloc[0] for k in ("channel", "modality", "site", "fold", "n_folds", "calib_s_used")}
        rows += [r | meta for r in ST.window_rows(beats, spans, W)]
    if not rows:
        return None
    df = pd.DataFrame(rows).assign(corpus=CORPUS, participant=pdir, unit=pdir)
    # window motion and absolute time
    parts = []
    by = {i["rel"]: i for i in infos}
    for rec, g in df.groupby("rec"):
        i = by[rec]
        st, it = motion(i, g.t0.to_numpy(), g.t0.to_numpy() + W)
        parts.append(g.assign(steps=st, inten=it, t_abs=i["abs0"] + g.t0.to_numpy(), uuid=i["uuid"],
                              shift_abs0=i["abs0"]))
    return pd.concat(parts, ignore_index=True)


def stage_score(workers: int):
    RUN8.mkdir(parents=True, exist_ok=True)
    people = sorted(p.name for p in STORE.iterdir() if p.is_dir())
    out = []
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(score_person, people, chunksize=1)):
            if r is not None:
                out.append(r)
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(people)} persons, {sum(len(o) for o in out)} windows", flush=True)
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(RUN8 / f"raw_W{W}.parquet", index=False)
    print(f"scored: {df.participant.nunique()} persons, {len(df)} windows", flush=True)


def stage_index():
    import xeval as X
    import rest_scale as RS
    from src.cardiac_index import metrics as M
    df = pd.read_parquet(RUN8 / f"raw_W{W}.parquet")
    tag = "paper3"
    X.M.SCALE_MODE = "global"
    M.FIXED_SCALE = pd.concat(list(X.global_scales(tag, W).values()), axis=1).median(axis=1)
    z = M.standardise(df, scale_mode="fixed")
    comp = {"K": "pp0_ks", "D": "rg4_dist", "S": "pp0_ks_signed"}
    rc = RS.rest_components(z, tag, W, CORPUS, comp)
    out = df[["participant", "uuid", "rec", "t0", "t_abs", "shift_abs0", "name", "level", "steps", "inten", "n_beats",
              "art_frac", "hrv_hr", "hrv_rmssd"]].copy()
    for k in comp:
        out[k] = rc[k].to_numpy(float)
    out["I"] = (out.K + out.D + out.S) / np.sqrt(3)
    out.to_parquet(RUN8 / f"win_W{W}.parquet", index=False)
    print(out[["K", "D", "S", "I"]].describe().round(2).to_string())


def surveys() -> tuple[pd.DataFrame, pd.DataFrame]:
    ema = None
    for f, cols in (("stressd", ["stressd"]), ("anxiety", ["anxiety"]), ("pand", ["pand_PosAffect", "pand_NegAffect"])):
        d = pd.read_csv(SURV / "EMAs" / f"{f}.csv.gz")
        d = d[d.Finished == 1][["participant_id", "completed_ts"] + cols]
        ema = d if ema is None else ema.merge(d, on=["participant_id", "completed_ts"], how="outer")
    ema["t_abs"] = pd.to_datetime(ema.completed_ts, utc=True).astype("int64") / 1e9
    pre = pd.read_csv(SURV / "baseline" / "part_two-rand_swls_pss_mpfi_waaq_uwes_pcq_chss.csv.gz")
    post = pd.read_csv(SURV / "post-study" / "rand_swls_pss_waaq_mpfi_uwes_pcq_chss.csv.gz")
    # rand_EmotionalWellbeing duplicates rand_EnergyFatigue in the released scored files (identical in 99-100% of rows,
    # both surveys); the separate rand_Energy and rand_Fatigue columns are used instead
    keep = ["pss", "rand_Energy", "rand_Fatigue", "swls"] + \
        [c for c in pre.columns if c.startswith(("uwes", "chss"))]
    keep = [c for c in keep if c in pre.columns and c in post.columns and not c.endswith("_ts")]
    for d in (pre, post):
        d[keep] = d[keep].apply(pd.to_numeric, errors="coerce")
    tr = pre[["participant_id"] + keep].merge(post[["participant_id"] + keep], on="participant_id",
                                              suffixes=("_pre", "_post"))
    for c in keep:
        tr[f"d_{c}"] = tr[f"{c}_post"] - tr[f"{c}_pre"]
    return ema, tr


def boot_mean(v, B=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    dr = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return f"{v.mean():+.3f} [{np.quantile(dr, .025):+.3f}, {np.quantile(dr, .975):+.3f}] (n={len(v)})"


def spear_boot(x, y, B=2000, seed=0):
    from scipy.stats import spearmanr
    d = pd.concat([pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))], axis=1).dropna().to_numpy()
    if len(d) < 10:
        return "n<10"
    rho = spearmanr(d[:, 0], d[:, 1]).statistic
    rng = np.random.default_rng(seed)
    dr = [spearmanr(*d[rng.integers(0, len(d), len(d))].T).statistic for _ in range(B)]
    return f"{rho:+.3f} [{np.nanquantile(dr, .025):+.3f}, {np.nanquantile(dr, .975):+.3f}] (n={len(d)})"


def stage_analyse():
    from scipy.stats import spearmanr
    w = pd.read_parquet(RUN8 / f"win_W{W}.parquet")
    # still windows only
    lim = w.groupby("participant").inten.transform("median")
    w = w[(w.steps == 0) & (w.inten <= lim) & (w.art_frac <= 0.1)]
    # ΔHR reference: median HR of the still windows of the first three shifts (the pool the index reference came from)
    cal_hr = w[w["level"] <= 2].groupby("participant").hrv_hr.median()
    w = w.assign(dHR=w.hrv_hr - w.participant.map(cal_hr))
    SC = ["I", "K", "D", "S", "dHR"]
    sh = w.groupby(["participant", "uuid", "level"]).agg(t_start=("t_abs", "min"), t_end=("t_abs", "max"),
                                                         n=("I", "size"), **{s: (s, "mean") for s in SC}).reset_index()
    sh = sh[sh.n >= 8]
    ema, tr = surveys()
    res = {"persons": int(sh.participant.nunique()), "shifts": int(len(sh)), "windows": int(len(w))}
    print(f"still windows {len(w)}; shifts with >= 8 still windows: {len(sh)}; persons {sh.participant.nunique()}")
    # 1. day level: ratings during the shift or up to 4 h after its last snippet
    rows = []
    for u, g in sh.groupby("uuid"):
        e = ema[ema.participant_id == u]
        for r in g.itertuples():
            m = e[(e.t_abs >= r.t_start) & (e.t_abs <= r.t_end + 4 * 3600)]
            if len(m):
                rows.append({"participant": r.participant, "level": r.level, **{s: getattr(r, s) for s in SC},
                             **m[["stressd", "anxiety", "pand_NegAffect", "pand_PosAffect"]].mean().to_dict()})
    day = pd.DataFrame(rows)
    res["day_level"] = {}
    print(f"\n== 1. day level: {len(day)} shifts with a rating, {day.participant.nunique()} persons")
    for y in ["stressd", "anxiety", "pand_NegAffect", "pand_PosAffect"]:
        for s in SC:
            r = []
            for _, g in day.groupby("participant"):
                g = g[[s, y]].dropna()
                if len(g) >= 5 and g[y].nunique() > 1:
                    r.append(spearmanr(g[s], g[y]).statistic)
            res["day_level"][f"{s}~{y}"] = boot_mean(r)
            print(f"   {s:4s} ~ {y:15s} within-person rho {res['day_level'][f'{s}~{y}']}")
    # 2. ten weeks: level after week 1 (vs own early norm) and slope per week, between persons
    first = sh.groupby("participant").t_start.transform("min")
    sh["week"] = (sh.t_start - first) / (7 * 86400)
    late = sh[sh.week >= 1]
    per = late.groupby(["participant", "uuid"])[SC].mean()
    for s in SC:
        per[f"slope_{s}"] = sh.groupby(["participant", "uuid"]).apply(
            lambda g: np.polyfit(g.week, g[s], 1)[0] if len(g) >= 6 and g.week.nunique() > 3 else np.nan)
    per = per.reset_index()
    mean_stress = ema.groupby("participant_id")[["stressd", "anxiety", "pand_NegAffect"]].mean()
    per = per.merge(mean_stress, left_on="uuid", right_index=True, how="left").merge(
        tr, left_on="uuid", right_on="participant_id", how="left")
    res["ten_weeks"] = {}
    print(f"\n== 2. ten weeks, between persons ({len(per)} persons): Spearman")
    outs = ["stressd", "anxiety", "pand_NegAffect"] + [c for c in per.columns if c.startswith("d_")]
    for s in ["I", "D", "S", "dHR", "slope_I", "slope_dHR"]:
        for y in outs:
            res["ten_weeks"][f"{s}~{y}"] = spear_boot(per[s], per[y])
            print(f"   {s:9s} ~ {y:28s} {res['ten_weeks'][f'{s}~{y}']}")
    OUT8.mkdir(parents=True, exist_ok=True)
    (OUT8 / "tiles.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["score", "index", "analyse"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if "score" in a.stage:
        stage_score(a.workers)
    if "index" in a.stage:
        stage_index()
    if "analyse" in a.stage:
        stage_analyse()


if __name__ == "__main__":
    main()
