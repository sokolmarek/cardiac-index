"""Window-level scoring of the cardiac index and HRV comparators over the benchmark corpora.

For every calibration unit (session or participant) and beat channel:
1. spans from `configs/benchmark/conditions.yaml` (calib / rest / labelled conditions);
2. two-fold cross-fitting on the calibration baseline: fold f calibrates on the first `calib_s` seconds of
   half f and treats the other half as resting negatives, so no evaluated window was ever used to calibrate;
3. every window (length W, step W/2) of every span is scored with the fold's calibration.

Output: one row per (unit, channel, fold, window) with raw features; standardisation, fusion and metrics
happen downstream (`metrics.py`) so they can be iterated without re-scoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import hrv_baselines, intervals as I, pointprocess as PP, riemann as R

REPO = Path(__file__).resolve().parents[2]
STORE = REPO / "data/processed"
BEATS = REPO / "data/derived/beats_v2"
MERGE_GAP_S = 5.0
MIN_COVERAGE = 0.7


def load_conditions() -> dict:
    return yaml.safe_load((REPO / "configs/benchmark/conditions.yaml").read_text())


def _match(rule: dict, ev) -> bool:
    if not re.fullmatch(rule.get("re", ".*"), str(ev.label_a)):
        return False
    if "ct" in rule and not re.fullmatch(rule["ct"], str(ev.challenge_type)):
        return False
    if "phase" in rule and not re.fullmatch(rule["phase"], str(ev.phase_b)):
        return False
    return True


def spans_for_recording(events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ev = events[events.kind == "protocol_element"].sort_values("onset_s").reset_index(drop=True)
    if ev.empty:
        return pd.DataFrame()
    nxt = ev.onset_s.shift(-1)
    off = ev.offset_s.where(ev.offset_s.notna() & (ev.offset_s > ev.onset_s), nxt)
    ev = ev.assign(offset_s=off).dropna(subset=["offset_s"])
    rows = []
    order_counter: dict[str, int] = {}
    calib_seen = False
    for e in ev.itertuples():
        role = None
        c = cfg["calib"]
        if _match(c, e) and not (c.get("first_only") and calib_seen):
            role, construct, level, name = "calib", "rest", 0, str(e.label_a)
            calib_seen = True
        if role is None:
            for r in cfg.get("rest", []):
                if _match(r, e):
                    role, construct, level, name = "rest", "rest", 0, str(e.label_a)
                    break
        if role is None:
            for r in cfg.get("conds", []):
                if _match(r, e):
                    role, construct, name = "cond", r["construct"], str(e.label_a)
                    lv = r.get("level")
                    if isinstance(lv, dict) and "from_label" in lv:
                        m = re.search(lv["from_label"], name)
                        level = int(m.group(1)) if m else None
                    elif isinstance(lv, dict) and lv.get("from_order"):
                        order_counter[r["re"]] = order_counter.get(r["re"], 0) + 1
                        level = order_counter[r["re"]]
                    else:
                        level = lv
                    break
        if role is None:
            continue
        rows.append({"t0": float(e.onset_s), "t1": float(e.offset_s), "role": role, "construct": construct,
                     "level": level, "name": name})
    sp = pd.DataFrame(rows)
    if sp.empty:
        return sp
    # merge contiguous spans of the same condition (CLAS item-level events)
    sp = sp.sort_values("t0").reset_index(drop=True)
    merged = [sp.iloc[0].to_dict()]
    for r in sp.iloc[1:].to_dict("records"):
        m = merged[-1]
        same = (r["role"], r["construct"], r["level"]) == (m["role"], m["construct"], m["level"]) and \
            (r["name"] == m["name"] or r["role"] == "cond" and r["level"] is None or r["role"] == "calib")
        if same and r["t0"] - m["t1"] <= MERGE_GAP_S:
            m["t1"] = max(m["t1"], r["t1"])
        else:
            merged.append(r)
    return pd.DataFrame(merged)


@dataclass
class Calibration:
    center: float
    scale: float
    pp: dict            # p -> IGModel
    pref: dict          # m -> SPD reference


def _sub(iv: I.Intervals, t0: float, t1: float) -> I.Intervals:
    return I.window(iv, t0, t1)


def _concat(ivs: list[I.Intervals]) -> I.Intervals:
    ivs = [v for v in ivs if len(v.rr)]
    if not ivs:
        return I.Intervals(np.empty(0), np.empty(0), np.empty(0, bool), np.empty(0, int))
    # distinct run ids per piece so no interval history bridges two pieces
    runs, off = [], 0
    for v in ivs:
        runs.append(v.run - v.run.min() + off if len(v.run) else v.run)
        off = (runs[-1].max() + 1) if len(v.run) else off
    return I.Intervals(np.concatenate([v.t for v in ivs]), np.concatenate([v.rr for v in ivs]),
                       np.concatenate([v.valid for v in ivs]), np.concatenate(runs))


def calibrate(pieces: list[I.Intervals], W: float, ps=(0, 8), ms=(4, 8)) -> Calibration | None:
    iv = _concat(pieces)
    rr = iv.rr[iv.valid]
    if len(rr) < 40:
        return None
    center, scale = float(np.mean(rr)), float(np.std(rr))
    pp = {p: PP.fit(iv, p) for p in ps}
    pref = {}
    for m in ms:
        Ps = []
        for v in pieces:
            if not len(v.t):
                continue
            a, b = v.t[0] - v.rr[0], v.t[-1]
            for s in np.arange(a, max(a, b - W) + 1e-9, W / 4):
                P = R.spd(R.embed(_sub(v, s, s + W), m, center, scale))
                if P is not None:
                    Ps.append(P)
        pref[m] = R.karcher_mean(Ps) if len(Ps) >= 2 else None
    return Calibration(center, scale, pp, pref)


def features(cal: Calibration, w: I.Intervals, W: float) -> dict | None:
    cov = float(np.sum(w.rr[w.valid])) / W if len(w.rr) else 0.0
    if cov < MIN_COVERAGE:
        return None
    n_all = len(w.rr)
    out = {"coverage": cov, "art_frac": float(1 - np.mean(w.valid)) if n_all else np.nan}
    for p, model in cal.pp.items():
        if model is None:
            continue
        u, nll, sid = PP.rescale(model, w, with_seg=True)
        out |= {f"pp{p}_{k}": v for k, v in PP.misfit(u, nll).items()}
        out |= {f"pp{p}_{k}": v for k, v in PP.residual_geometry(u, sid).items()}
    for m, Pref in cal.pref.items():
        if Pref is None:
            continue
        P = R.spd(R.embed(w, m, cal.center, cal.scale))
        if P is not None:
            out |= {f"rg{m}_{k}": v for k, v in R.compare(Pref, P).items()}
    out |= {f"hrv_{k}": v for k, v in hrv_baselines.hrv(w).items()}
    return out


def load_intervals(corpus: str, rel: str, ch: str) -> I.Intervals | None:
    f = BEATS / corpus / rel / f"{ch}.parquet"
    if not f.exists():
        return None
    b = pd.read_parquet(f)
    return I.from_beats(b.t.to_numpy(), b.run_id.to_numpy())


def load_acc(corpus: str, rel: str, chs: list[str]):
    """(t, dynamic magnitude) of a device accelerometer: |a| minus its 2-s running median (gravity/posture removed)."""
    from src.data import tier_s, tier_s_access as A
    try:
        rec = tier_s.read_recording(STORE / corpus / "signals" / rel)
    except Exception:
        return None
    have = {r.channel_id for r in rec.channels}
    if not all(c in have for c in chs):
        return None
    comps, t = [], None
    for c in chs:
        seg = [r for r in rec.channels if r.channel_id == c]
        try:
            sl = A.slice_channel(rec, c, min(r.t0_recording_clock_s for r in seg), max(r.t1_recording_clock_s for r in seg) + 1)
        except Exception:
            return None
        v = np.asarray(sl.values, float)
        v = np.where((sl.mask == 0) if sl.mask.ndim == v.ndim else (sl.mask == 0)[:, None], v, np.nan)
        comps.append(v if v.ndim == 2 else v[:, None])
        if t is None:
            t = sl.t
        elif len(sl.t) != len(t):
            return None
    X = np.concatenate(comps, axis=1)
    mag = np.sqrt(np.nansum(X ** 2, axis=1)) if X.shape[1] > 1 else np.abs(X[:, 0])
    dt = np.diff(t)
    dt = dt[dt > 0]
    fs = 1.0 / np.median(dt) if len(dt) else 1.0
    from scipy.ndimage import median_filter
    k = max(3, int(2 * fs) | 1)
    dyn = mag - median_filter(np.nan_to_num(mag, nan=np.nanmedian(mag)), size=k, mode="nearest")
    return t, np.abs(dyn)


def load_eda(corpus: str, rel: str, ch: str | None):
    """Optional EDA complement: (t, x at 4 Hz, derivative threshold). Polarity follows the documented units
    (conductance kept, resistance flipped); only for raw channels of unknown units is it inferred label-free
    (conductance responses rise fast and decay slowly, so the 1-s derivative of conductance is positively skewed;
    a negatively skewed channel is flipped). The inference is unreliable on 4-Hz wrist EDA, hence units first."""
    if not ch:
        return None
    from scipy import stats as sst
    from src.data import tier_s, tier_s_access as A
    try:
        rec = tier_s.read_recording(STORE / corpus / "signals" / rel)
        seg = [r for r in rec.channels if r.channel_id == ch and r.channel_state == "present"]
        if not seg:
            return None
        sl = A.slice_channel(rec, ch, min(r.t0_recording_clock_s for r in seg),
                             max(r.t1_recording_clock_s for r in seg) + 1, states=("present",))
    except Exception:
        return None
    x = np.asarray(sl.values, float)
    x = x[:, 0] if x.ndim > 1 else x
    t = np.asarray(sl.t, float)
    x = np.where(sl.mask.reshape(len(x), -1)[:, 0] == 0, x, np.nan)
    if len(t) < 100:
        return None
    # 4-Hz block means
    edges = np.arange(t[0], t[-1] + 0.25, 0.25)
    idx = np.searchsorted(edges, t, side="right") - 1
    ok = np.isfinite(x)
    sums = np.bincount(idx[ok], weights=x[ok], minlength=len(edges))
    cnt = np.bincount(idx[ok], minlength=len(edges))
    with np.errstate(invalid="ignore", divide="ignore"):
        xs = sums / cnt
    ts = edges + 0.125
    d = np.diff(pd.Series(xs).interpolate(limit=8).rolling(4, center=True, min_periods=2).mean().to_numpy()) * 4.0
    dd = d[np.isfinite(d)]
    if len(dd) < 100 or np.nanstd(dd) == 0:
        return None
    units = str(seg[0].units)
    if "Ω" in units or "ohm" in units.lower() or "resistance" in units.lower():
        flip = True                                  # documented resistance
    elif units.replace("u", "µ").startswith("µS") or units.startswith("S"):
        flip = False                                 # documented conductance
    else:
        flip = sst.skew(dd) < 0                      # raw / unknown units: infer (label-free)
    if flip:
        xs, d = -xs, -d
        dd = -dd
    thr = np.median(dd) + 4 * 1.4826 * np.median(np.abs(dd - np.median(dd)))
    return ts, xs, np.r_[d, np.nan], thr


def _eda_window(eda, t0, t1):
    if eda is None:
        return np.nan, np.nan
    t, x, d, thr = eda
    i0, i1 = np.searchsorted(t, t0), np.searchsorted(t, t1)
    if i1 - i0 < 0.7 * (t1 - t0) * 4 or not np.isfinite(x[i0:i1]).any():
        return np.nan, np.nan
    above = np.nan_to_num(d[i0:i1]) > thr
    onsets = int(np.sum(above[1:] & ~above[:-1]))
    return float(np.nanmedian(x[i0:i1])), onsets * 60.0 / (t1 - t0)


def _acc_window(acc, t0, t1):
    if acc is None:
        return np.nan
    t, d = acc
    i0, i1 = np.searchsorted(t, t0), np.searchsorted(t, t1)
    return float(np.nanmean(d[i0:i1])) if i1 - i0 > 10 else np.nan


def _unit_spans(corpus: str, recs: list[str], cfg: dict) -> pd.DataFrame:
    spans = []
    for rel in recs:
        ev = pd.read_parquet(STORE / corpus / "signals" / rel / "events.parquet")
        sp = spans_for_recording(ev, cfg)
        if len(sp):
            spans.append(sp.assign(rec=rel, session=rel.split("/")[1]))
    return pd.concat(spans, ignore_index=True) if spans else pd.DataFrame()


def score_participant(corpus: str, recs: list[str], chans: list[dict], cfg: dict, W: float,
                      calib_s: float, eda_ch: str | None = None) -> list[dict]:
    """All recordings of one participant. Calibration unit = session (cfg unit: session; a session without a
    baseline borrows the participant's first baseline when cfg fallback: participant) or participant."""
    sp = _unit_spans(corpus, recs, cfg)
    if sp.empty or not (sp.role == "calib").any():
        return []
    if cfg.get("unit") == "session":
        groups = {s: g for s, g in sp.groupby("session")}
        first_calib = sp[sp.role == "calib"].sort_values(["session", "rec", "t0"])
        first_session = first_calib.session.iloc[0]
        units = []
        for s, g in groups.items():
            if (g.role == "calib").any():
                units.append((s, g, g[g.role == "calib"]))
            elif cfg.get("fallback") == "participant":
                units.append((s, g, sp[(sp.session == first_session) & (sp.role == "calib")]))
    else:
        units = [("all", sp, sp[sp.role == "calib"])]
    rows = []
    for uname, g, calib in units:
        for r in score_unit(corpus, g, calib.sort_values(["rec", "t0"]), chans, W, calib_s, eda_ch):
            rows.append(r | {"unit_session": uname, "calib_borrowed": bool(not (g.role == "calib").any())})
    return rows


def score_unit(corpus: str, sp: pd.DataFrame, calib: pd.DataFrame, chans: list[dict], W: float,
               calib_s: float, eda_ch: str | None = None) -> list[dict]:
    rows = []
    recs_needed = set(sp.rec) | set(calib.rec)
    edas = {rel: load_eda(corpus, rel, eda_ch) for rel in recs_needed} if eda_ch else {}
    for c in chans:
        ivs = {rel: load_intervals(corpus, rel, c["ch"]) for rel in recs_needed}
        accs = {rel: load_acc(corpus, rel, c["acc"]) for rel in sp.rec.unique()} if c.get("acc") else {}
        pieces = [(r.rec, r.t0, r.t1) for r in calib.itertuples()]
        total = sum(t1 - t0 for _, t0, t1 in pieces)
        if total >= 2 * W + 30:     # two-fold cross-fitting on the baseline halves (each half >= W + 15 s)
            halves = _split(pieces, total / 2)
            folds = [(_take(halves[0], calib_s), halves[1]), (_take(halves[1], calib_s), halves[0])]
        else:                        # short baseline: calibrate on all of it; negatives only from rest spans
            folds = [(_take(pieces, calib_s), [])]
        for fold, (fit_part, other) in enumerate(folds):
            ivp = [_sub(ivs[rec], t0, t1) for rec, t0, t1 in fit_part if ivs.get(rec) is not None]
            cal = calibrate(ivp, W)
            if cal is None:
                continue
            fit_dur = sum(t1 - t0 for _, t0, t1 in fit_part)
            eval_spans = [("rest", "rest", 0, "calib_other_half", rec, t0, t1) for rec, t0, t1 in other]
            eval_spans += [("calib_fit", "rest", 0, "calib_fit", rec, t0, t1) for rec, t0, t1 in fit_part]
            eval_spans += [(r.role, r.construct, r.level, r.name, r.rec, r.t0, r.t1)
                           for r in sp[sp.role != "calib"].itertuples()]
            for role, construct, level, name, rec, t0, t1 in eval_spans:
                iv = ivs.get(rec)
                if iv is None:
                    continue
                step = W / 4 if role == "calib_fit" else W / 2
                for s in np.arange(t0, t1 - W + 1e-9, step):
                    f = features(cal, _sub(iv, s, s + W), W)
                    if f is None:
                        continue
                    scl, scr = _eda_window(edas.get(rec), s, s + W)
                    rows.append({"channel": c["ch"], "modality": c["modality"], "site": c["site"], "fold": fold,
                                 "n_folds": len(folds), "calib_s_used": fit_dur, "rec": rec, "t0": s, "role": role,
                                 "construct": construct, "level": level, "name": name,
                                 "acc_dyn": _acc_window(accs.get(rec), s, s + W), "eda_level": scl, "eda_scr": scr} | f)
    return rows


def _split(pieces, half):
    a, b, acc = [], [], 0.0
    for rec, t0, t1 in pieces:
        d = t1 - t0
        if acc + d <= half:
            a.append((rec, t0, t1))
        elif acc >= half:
            b.append((rec, t0, t1))
        else:
            cut = t0 + (half - acc)
            a.append((rec, t0, cut))
            b.append((rec, cut, t1))
        acc += d
    return a, b


def _take(pieces, limit):
    out, acc = [], 0.0
    for rec, t0, t1 in pieces:
        if acc >= limit:
            break
        t1 = min(t1, t0 + (limit - acc))
        out.append((rec, t0, t1))
        acc += t1 - t0
    return out
