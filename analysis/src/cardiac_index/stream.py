"""Beat-level streams: the index computed once per beat, windows of any length as cheap aggregations.

Stage 1 (`unit_streams`): for every calibration unit, channel and cross-fitting fold, the fold's point-process
models are fitted on its calibration part, and EVERY beat of the unit's recordings gets its time-rescaled
residual (u, per-beat surprise) from its own causal history. The fold structure is fixed independently of the
window length (two folds when the baseline is >= FOLD_MIN_S, else one), so every window length sees the same
negatives. Output: a beat table plus the span table the windows are drawn from.

Stage 2 (`window_rows`): for a window length W the same statistics as `benchmark.features` are aggregated over
the beats that close inside the window; delay vectors and model histories may reach back before the window
start (causal, as a real-time monitor would). Minimum counts are lowered so that short windows (5-15 s) are
defined; the calibration standardisation downstream absorbs the small-sample bias of every statistic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import benchmark as B, hrv_baselines, intervals as I, pointprocess as PP, riemann as R

FOLD_MIN_S = 150.0           # the W = 60 s rule of the window benchmark (2 W + 30), now fixed for all W
PS = (0, 8)
MS = (4, 8)


def _seg_ids(iv: I.Intervals) -> np.ndarray:
    seg = np.full(len(iv.rr), -1, int)
    for k, s in enumerate(I.valid_segments(iv)):
        seg[s] = k
    return seg


def _rescale_all(model: PP.IGModel, iv: I.Intervals, seg: np.ndarray):
    """u and nll per interval (NaN when the interval lacks p valid predecessors in its stretch)."""
    u = np.full(len(iv.rr), np.nan)
    nll = np.full(len(iv.rr), np.nan)
    if model is None:
        return u, nll
    uu, ll = PP.rescale(model, iv)
    idx = [s[model.p:] for s in I.valid_segments(iv) if len(s) > model.p]
    if idx:
        idx = np.concatenate(idx)
        u[idx], nll[idx] = uu, ll
    return u, nll


def unit_streams(corpus: str, sp: pd.DataFrame, calib: pd.DataFrame, chans: list[dict], calib_s: float,
                 single_fold: bool = False, prior: dict | None = None, n0: float = 200.0):
    """Yields (beats, spans) DataFrames per channel and fold of one calibration unit."""
    recs = sorted(set(sp.rec) | set(calib.rec))
    for c in chans:
        ivs = {rel: B.load_intervals(corpus, rel, c["ch"]) for rel in recs}
        pieces = [(r.rec, r.t0, r.t1) for r in calib.itertuples()]
        total = sum(t1 - t0 for _, t0, t1 in pieces)
        if total >= FOLD_MIN_S and not single_fold:
            halves = B._split(pieces, total / 2)
            folds = [(B._take(halves[0], calib_s), halves[1]), (B._take(halves[1], calib_s), halves[0])]
        else:
            folds = [(B._take(pieces, calib_s), [])]
        for fold, (fit_part, other) in enumerate(folds):
            ivp = [B._sub(ivs[rec], t0, t1) for rec, t0, t1 in fit_part if ivs.get(rec) is not None]
            iv_fit = B._concat(ivp)
            rr = iv_fit.rr[iv_fit.valid]
            if len(rr) < (10 if prior else 40):
                continue
            center, scale = float(np.mean(rr)), float(np.std(rr))
            if prior:
                w = len(rr) / (len(rr) + n0)
                scale = center * float(np.exp(w * np.log(max(scale, 1e-6) / center) + (1 - w) * prior["lsd"]))
                models = {p: fit_with_prior(iv_fit, p, prior, n0) for p in PS}
            else:
                models = {p: PP.fit(iv_fit, p) for p in PS}
            beats = []
            for rel in recs:
                iv = ivs.get(rel)
                if iv is None or not len(iv.rr):
                    continue
                seg = _seg_ids(iv)
                row = {"rec": rel, "t": iv.t, "rr": iv.rr, "valid": iv.valid, "run": iv.run, "seg": seg}
                for p in PS:
                    row[f"u{p}"], row[f"nll{p}"] = _rescale_all(models[p], iv, seg)
                beats.append(pd.DataFrame(row))
            if not beats:
                continue
            fit_dur = sum(t1 - t0 for _, t0, t1 in fit_part)
            spans = [("rest", "rest", 0, "calib_other_half", rec, t0, t1) for rec, t0, t1 in other]
            spans += [("calib_fit", "rest", 0, "calib_fit", rec, t0, t1) for rec, t0, t1 in fit_part]
            spans += [(r.role, r.construct, r.level, r.name, r.rec, r.t0, r.t1) for r in sp[sp.role != "calib"].itertuples()]
            spans = pd.DataFrame(spans, columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
            meta = {"channel": c["ch"], "modality": c["modality"], "site": c["site"], "fold": fold,
                    "n_folds": len(folds), "calib_s_used": fit_dur, "center": center, "scale": scale}
            yield pd.concat(beats, ignore_index=True).assign(**meta), spans.assign(**meta)


# ---------------------------------------------------------------- stage 2: windows of any length

def _vectors(v: np.ndarray, seg: np.ndarray, m: int) -> np.ndarray:
    """Row i = (v[i-m+1] .. v[i]) when all belong to one valid stretch and are finite, else NaN."""
    n = len(v)
    out = np.full((n, m), np.nan)
    if n < m:
        return out
    W = np.lib.stride_tricks.sliding_window_view(v, m)
    S = np.lib.stride_tricks.sliding_window_view(seg, m)
    ok = (S == S[:, :1]).all(1) & (S[:, 0] >= 0) & np.isfinite(W).all(1)
    out[m - 1:][ok] = W[ok]
    return out


def _spd(X: np.ndarray, min_rows: int) -> np.ndarray | None:
    X = X[np.isfinite(X).all(1)]
    n, m = X.shape
    if n < min_rows:
        return None
    shrink = min(1.0, max(0.1, m / max(n, 1)))        # stronger shrinkage for few vectors
    mu = X.mean(0)
    C = np.cov(X, rowvar=False, bias=False) if n > 1 else np.zeros((m, m))
    C = np.atleast_2d(C)
    tr = np.trace(C) / m if np.trace(C) > 0 else 1.0
    C = (1 - shrink) * C + shrink * np.eye(m) * tr + 1e-10 * np.eye(m)
    P = np.empty((m + 1, m + 1))
    P[:m, :m] = C + np.outer(mu, mu)
    P[:m, m] = P[m, :m] = mu
    P[m, m] = 1.0
    return P


def _misfit(u: np.ndarray, min_n: int) -> dict:
    n = len(u)
    if n < min_n:
        return {}
    us = np.sort(u)
    d_plus = float(np.max(np.arange(1, n + 1) / n - us))
    d_minus = float(np.max(us - np.arange(0, n) / n))
    z = ndtri(u)
    i = np.arange(1, n + 1)
    return {"ks": np.sqrt(n) * max(d_plus, d_minus), "ks_signed": np.sqrt(n) * (d_plus - d_minus),
            "ad": float(-n - np.mean((2 * i - 1) * (np.log(us) + np.log1p(-us[::-1])))),
            "z_loc": -np.sqrt(n) * float(np.mean(z)),
            "z_disp": -np.sqrt(n / 2.0) * float(np.log(np.var(z) + 1e-3)) if n > 2 else np.nan}


def _resid_geom(Z: np.ndarray, min_rows: int) -> dict:
    P = _spd(np.clip(Z, -3, 3), min_rows)
    if P is None:
        return {}
    m = P.shape[0] - 1
    lw = np.log(np.maximum(np.linalg.eigvalsh(P), 1e-15))
    n = int(np.isfinite(Z).all(1).sum())
    return {"rdist": float(np.sqrt(np.sum(lw ** 2))), "rlogdet": float(np.sum(lw)),
            "rlevel": float(-np.sqrt(n) * np.mean(P[:m, m]))}


def _ordinal(rr: np.ndarray, seg: np.ndarray, valid: np.ndarray, order: int = 3) -> np.ndarray:
    """Ordinal pattern id (0..order!-1) of the `order` intervals ending at each beat (-1 if undefined)."""
    x = np.where(valid, rr, np.nan)
    V = _vectors(x, seg, order)
    ok = np.isfinite(V).all(1)
    out = np.full(len(rr), -1)
    if ok.any():
        ranks = np.argsort(np.argsort(V[ok] + 1e-9 * np.arange(order), axis=1), axis=1)
        out[ok] = (ranks * (order ** np.arange(order))).sum(1)
    return out


OP_CODES = sorted({int(sum(r * 3 ** i for i, r in enumerate(p)))
                   for p in __import__("itertools").permutations(range(3))})


def _op_stat(ids: np.ndarray, ref: np.ndarray | None) -> float:
    """G-statistic 2 n KL(window || reference) of ordinal-pattern frequencies (chi-square null)."""
    ids = ids[ids >= 0]
    if ref is None or len(ids) < 4:
        return np.nan
    cnt = np.bincount(ids, minlength=len(ref)).astype(float)
    p = cnt / cnt.sum()
    nz = p > 0
    return float(2 * cnt.sum() * np.sum(p[nz] * np.log(p[nz] / ref[nz])))


def _vstart(start: np.ndarray, m: int) -> np.ndarray:
    """Opening time of the earliest interval of the m-interval delay vector that closes at each beat (NaN if none)."""
    out = np.full(len(start), np.nan)
    if len(start) >= m:
        out[m - 1:] = start[:len(start) - m + 1]
    return out


class RecStream:
    """Per-recording arrays of one (unit, channel, fold) beat table, with precomputed delay vectors."""

    def __init__(self, b: pd.DataFrame, center: float, scale: float):
        b = b.sort_values("t")
        self.t = b.t.to_numpy()
        self.rr = b.rr.to_numpy()
        self.valid = b.valid.to_numpy(bool)
        self.run = b.run.to_numpy()
        seg = b.seg.to_numpy()
        self.start = self.t - self.rr
        self.u = {p: b[f"u{p}"].to_numpy() for p in PS}
        x = np.where(self.valid, (self.rr - center) / scale, np.nan)
        self.X = {m: _vectors(x, seg, m) for m in MS}
        z8 = ndtri(np.clip(self.u[8], 1e-9, 1 - 1e-9))
        self.Z8 = _vectors(z8, seg, 4)
        self.op = _ordinal(self.rr, seg, self.valid)

    def sel(self, t0, t1):
        a, b = np.searchsorted(self.t, [t0, t1])
        s = slice(a, b)
        keep = self.start[s] >= t0
        return np.arange(a, b)[keep]

    def vec(self, m: int, idx: np.ndarray, floor: float | None = None) -> np.ndarray:
        """Delay vectors of dimension m closing at the beats idx. With `floor` (the start of a calibration piece), only
        vectors whose intervals all opened at or after it, so that no interval from outside the piece enters the
        person's reference or calibration windows; evaluation windows (floor None) keep the causal reach-back."""
        if floor is None:
            return self.X[m][idx]
        if not hasattr(self, "_vs"):
            self._vs = {}
        if m not in self._vs:
            self._vs[m] = _vstart(self.start, m)
        return self.X[m][idx[self._vs[m][idx] >= floor - 1e-9]]


def _window_feats(rs: RecStream, idx: np.ndarray, W: float, refs: dict, min_n: int,
                  floor: float | None = None) -> dict | None:
    """refs: m -> SPD reference; "op" -> ordinal-pattern reference frequencies; "pot4" -> trimmed reference.
    floor: start of the calibration piece for calibration windows (see RecStream.vec), None for evaluation windows."""
    v = rs.valid[idx]
    cov = float(np.sum(rs.rr[idx][v])) / W if len(idx) else 0.0
    if cov < B.MIN_COVERAGE:
        return None
    out = {"coverage": cov, "art_frac": float(1 - np.mean(v)), "n_beats": int(v.sum())}
    for p in PS:
        u = rs.u[p][idx]
        u = np.clip(u[np.isfinite(u)], 1e-9, 1 - 1e-9)
        out |= {f"pp{p}_{k}": x for k, x in _misfit(u, min_n).items()}
    out |= {f"pp8_{k}": x for k, x in _resid_geom(rs.Z8[idx], min_n).items()}
    for m in MS:
        if refs.get(m) is None:
            continue
        P = _spd(rs.vec(m, idx, floor), min_n)
        if P is not None:
            out |= {f"rg{m}_{k}": x for k, x in R.compare(refs[m], P).items()}
            if m == 4 and refs.get("pot4") is not None:
                out["rgp4_dist"] = R.compare(refs["pot4"], P)["dist"]
    out["op3_g"] = _op_stat(rs.op[idx], refs.get("op"))
    ivw = I.Intervals(rs.t[idx], rs.rr[idx], rs.valid[idx], rs.run[idx])
    out |= {f"hrv_{k}": x for k, x in hrv_short(ivw).items()}
    return out


def hrv_short(iv: I.Intervals) -> dict:
    """hrv_baselines.hrv with minimum counts lowered for short windows (identical formulas)."""
    rr = iv.rr[iv.valid] * 1000.0
    segs = [s for s in I.valid_segments(iv) if len(s) >= 2]
    diffs = np.concatenate([np.diff(iv.rr[s] * 1000.0) for s in segs]) if segs else np.empty(0)
    if len(rr) >= 8 and len(diffs) >= 5:
        return hrv_baselines.hrv(iv)
    out = {k: np.nan for k in ("hr", "hr_med", "rmssd", "sdnn", "sd1", "sd2", "sd1_sd2", "baevsky")}
    if len(rr) >= 2:
        out |= {"hr": 60000.0 / float(np.mean(rr)), "hr_med": 60000.0 / float(np.median(rr))}
    if len(diffs) >= 2 and len(rr) >= 3:
        rmssd = float(np.sqrt(np.mean(diffs ** 2)))
        sdnn = float(np.std(rr, ddof=1))
        sd1 = rmssd / np.sqrt(2)
        sd2 = float(np.sqrt(max(2 * sdnn ** 2 - sd1 ** 2, 1e-6)))
        out |= {"rmssd": rmssd, "sdnn": sdnn, "sd1": sd1, "sd2": sd2, "sd1_sd2": sd1 / sd2}
    return out


def window_rows(beats: pd.DataFrame, spans: pd.DataFrame, W: float, step_frac: float = 0.5,
                min_n: int | None = None, prior: dict | None = None, n0w: float = 8.0) -> list[dict]:
    """Windows of length W over the spans of one (unit, channel, fold)."""
    min_n = min_n or (4 if W < 20 else 8)
    center, scale = float(beats.center.iloc[0]), float(beats.scale.iloc[0])
    rss = {rec: RecStream(g, center, scale) for rec, g in beats.groupby("rec")}
    # per-W references: Karcher mean of calibration-window embeddings (step W/4)
    refs = {}
    cal = spans[spans.role == "calib_fit"]
    for m in MS:
        Ps = []
        for r in cal.itertuples():
            rs = rss.get(r.rec)
            if rs is None:
                continue
            for s in np.arange(r.t0, r.t1 - W + 1e-9, W / 4):
                P = _spd(rs.vec(m, rs.sel(s, s + W), r.t0), min_n)
                if P is not None:
                    Ps.append(P)
        refs[m] = R.karcher_mean(Ps) if len(Ps) >= 2 else None
        if m == 4 and prior is not None and prior.get(f"P{int(W)}") is not None:
            Pp = prior[f"P{int(W)}"]
            refs[m] = Pp if refs[m] is None else geodesic(Pp, refs[m], len(Ps) / (len(Ps) + n0w))
        if m == 4 and len(Ps) >= 5:
            # Riemannian potato: drop calibration windows > 2.5 robust SD from the mean, recompute (twice)
            ref = refs[m]
            for _ in range(2):
                d = np.array([R.compare(ref, P)["dist"] for P in Ps])
                med, mad = np.median(d), 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9
                keep = [P for P, di in zip(Ps, d) if (di - med) / mad <= 2.5]
                ref = R.karcher_mean(keep) if len(keep) >= 3 else ref
            refs["pot4"] = ref
    ops = np.concatenate([rss[r.rec].op[rss[r.rec].sel(r.t0, r.t1)] for r in cal.itertuples() if r.rec in rss]
                         or [np.empty(0, int)])
    ops = ops[ops >= 0]
    if len(ops) >= 30:
        prior = np.zeros(27)
        prior[OP_CODES] = 0.5                           # pseudo-counts on the 6 possible order-3 patterns only
        refs["op"] = (np.bincount(ops, minlength=27) + prior) / (len(ops) + prior.sum())
    rows = []
    for r in spans.itertuples():
        rs = rss.get(r.rec)
        if rs is None:
            continue
        step = W / 4 if r.role == "calib_fit" else W * step_frac
        floor = r.t0 if r.role == "calib_fit" else None
        for s in np.arange(r.t0, r.t1 - W + 1e-9, step):
            f = _window_feats(rs, rs.sel(s, s + W), W, refs, min_n, floor)
            if f is None:
                continue
            rows.append({"rec": r.rec, "t0": s, "role": r.role, "construct": r.construct, "level": r.level,
                         "name": r.name} | f)
    return rows


# ---------------------------------------------------------------- baseline-free calibration variants

def _subtract(spans: pd.DataFrame, rec: str, a: float, b: float) -> pd.DataFrame:
    """Remove [a, b) of recording `rec` from every span (spans may split in two)."""
    out = []
    for r in spans.to_dict("records"):
        if r["rec"] != rec or r["t1"] <= a or r["t0"] >= b:
            out.append(r)
            continue
        if r["t0"] < a:
            out.append(r | {"t1": a})
        if r["t1"] > b:
            out.append(r | {"t0": b})
    return pd.DataFrame(out, columns=spans.columns)


def _restlike_distance(iv: I.Intervals, sel: np.ndarray, Pc: np.ndarray) -> float:
    """AIRM distance between the self-standardised 4-dim delay-vector correlation structure of a stretch and the
    population resting structure (covariance block of the population reference, rescaled to unit diagonal)."""
    r = iv.rr[sel]
    v = iv.valid[sel]
    if v.sum() < 60:
        return np.inf
    x = np.where(v, (r - np.mean(r[v])) / (np.std(r[v]) + 1e-9), np.nan)
    X = _vectors(x, _seg_ids(I.Intervals(iv.t[sel], r, v, iv.run[sel])), 4)
    X = X[np.isfinite(X).all(1)]
    if len(X) < 30:
        return np.inf
    C = np.corrcoef(X, rowvar=False) + 1e-3 * np.eye(4)
    return R.compare(Pc, C)["dist"]


def auto_segment(ivs: dict, mode: str, length: float = 180.0, seed: int = 0, prior: dict | None = None):
    """Label-free reference segment (rec, t0, t1):
    calmest: the `length`-s stretch with the longest median valid interval (slowest heart) in the unit's data;
    first:   the first `length` s with >= 70 % valid coverage of the first recording;
    random:  a random `length`-s stretch with >= 70 % coverage."""
    cands = []
    for rec, iv in sorted(ivs.items()):
        if iv is None or len(iv.rr) < 50:
            continue
        t = iv.t
        for s in np.arange(t[0], t[-1] - length, 15.0):
            sel = (t >= s) & (t < s + length) & iv.valid
            cov = iv.rr[sel].sum() / length
            if cov >= 0.7:
                r = iv.rr[sel]
                d = np.diff(iv.rr[(t >= s) & (t < s + length)])
                rl = np.nan
                if mode.startswith("restlike") and prior is not None:
                    rl = _restlike_distance(iv, (t >= s) & (t < s + length), prior["Pc"])
                cands.append((rec, float(s), float(s + length), float(np.median(r)),
                              float(np.sqrt(np.median(d ** 2))) if len(d) > 5 else 0.0, rl))
    if not cands:
        return None
    if mode == "calmest":
        return max(cands, key=lambda c: c[3])[:3]
    if mode == "restlike":         # most population-typical resting dynamics
        return min(cands, key=lambda c: c[5])[:3]
    if mode == "restlike_calm":    # rank sum: rest-like dynamics and slow heart
        a = np.array([-c[5] for c in cands])
        b = np.array([c[3] for c in cands])
        return cands[int(np.argmax(a.argsort().argsort() + b.argsort().argsort()))][:3]
    if mode == "calm2":           # slow AND variable: rank sum of median interval and median successive difference
        a = np.array([c[3] for c in cands])
        b = np.array([c[4] for c in cands])
        score = a.argsort().argsort() + b.argsort().argsort()
        return cands[int(np.argmax(score))][:3]
    if mode == "first":
        return cands[0][:3]
    rng = np.random.default_rng(seed)
    return cands[int(rng.integers(len(cands)))][:3]


def unit_streams_auto(corpus: str, sp: pd.DataFrame, chans: list[dict], mode: str, seed: int = 0,
                      prior: dict | None = None):
    """As unit_streams, but the calibration segment is chosen label-free (`auto_segment`) instead of the protocol
    baseline; one fold; the protocol baseline becomes ordinary rest negatives; everything overlapping the chosen
    segment is excluded from evaluation."""
    recs = sorted(set(sp.rec))
    for c in chans:
        ivs = {rel: B.load_intervals(corpus, rel, c["ch"]) for rel in recs}
        seg_ = auto_segment(ivs, mode, seed=seed, prior=prior)
        if seg_ is None:
            continue
        rec0, a, b = seg_
        iv_fit = B._sub(ivs[rec0], a, b)
        rr = iv_fit.rr[iv_fit.valid]
        if len(rr) < 40:
            continue
        center, scale = float(np.mean(rr)), float(np.std(rr))
        models = {p: PP.fit(iv_fit, p) for p in PS}
        beats = []
        for rel in recs:
            iv = ivs.get(rel)
            if iv is None or not len(iv.rr):
                continue
            seg = _seg_ids(iv)
            row = {"rec": rel, "t": iv.t, "rr": iv.rr, "valid": iv.valid, "run": iv.run, "seg": seg}
            for p in PS:
                row[f"u{p}"], row[f"nll{p}"] = _rescale_all(models[p], iv, seg)
            beats.append(pd.DataFrame(row))
        if not beats:
            continue
        ev = sp.assign(role=sp.role.replace({"calib": "rest"}))
        ev = pd.DataFrame([(r.role, r.construct, r.level, r.name, r.rec, r.t0, r.t1) for r in ev.itertuples()],
                          columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
        ev = _subtract(ev, rec0, a, b)
        spans = pd.concat([pd.DataFrame([("calib_fit", "rest", 0, f"auto_{mode}", rec0, a, b)], columns=ev.columns),
                           ev], ignore_index=True)
        meta = {"channel": c["ch"], "modality": c["modality"], "site": c["site"], "fold": 0, "n_folds": 1,
                "calib_s_used": b - a, "center": center, "scale": scale}
        yield pd.concat(beats, ignore_index=True).assign(**meta), spans.assign(**meta)


# ---------------------------------------------------------------- population priors (short baselines)

def combine_prior(priors: dict, exclude: str, Ws=(30, 60), donor=None) -> dict:
    """Population prior from scripts/build_priors.py output without the evaluated dataset. `donor(other, corpus)`
    decides which datasets may contribute (pass xeval.donor to leave out the evaluated dataset's whole family);
    without it only the dataset itself is left out."""
    keep = [v for c, v in priors.items() if (donor(c, exclude) if donor is not None else c != exclude)]
    pr = {"phi": np.median(np.concatenate([v["phi"] for v in keep]), axis=0)}
    for k in ("lcv0", "lcv8", "lsd"):
        pr[k] = float(np.median(np.concatenate([v[k] for v in keep])))
    for W in Ws:
        Ps = [P for v in keep for P in v[f"P{W}"]]
        rng = np.random.default_rng(0)
        if len(Ps) > 300:                                   # Karcher mean of a random subset (speed)
            Ps = [Ps[i] for i in rng.choice(len(Ps), 300, replace=False)]
        pr[f"P{W}"] = R.karcher_mean(Ps)
    P = pr[f"P{Ws[-1]}"]
    m = P.shape[0] - 1
    C = P[:m, :m] - np.outer(P[:m, m], P[:m, m])
    d = np.sqrt(np.diag(C))
    pr["Pc"] = C / np.outer(d, d) + 1e-3 * np.eye(m)
    return pr


def fit_with_prior(iv: I.Intervals, p: int, prior: dict, n0: float = 200.0) -> PP.IGModel | None:
    """MAP-style IG model: history coefficients ridge-shrunk toward the population (relative form), dispersion
    log-linearly shrunk toward the population with weight n / (n + n0)."""
    rr = iv.rr[iv.valid]
    if len(rr) < 5:
        return None
    m = float(np.mean(rr))
    X, y = PP._design(iv, p)
    n = len(y)
    if p == 0:
        if n >= 5:
            lam_hat = 1.0 / np.mean((y - m) ** 2 / (m ** 2 * y))
            lcv = float(np.log(m / lam_hat))
            w = n / (n + n0)
            lcv = w * lcv + (1 - w) * prior["lcv0"]
        else:
            lcv = prior["lcv0"]
        return PP.IGModel(np.array([m]), float(m / np.exp(lcv)), 0, n)
    phi0 = prior["phi"][:p]
    if n >= 3:
        Xc = X[:, 1:] - m
        kappa = n0 * max(float(np.var(rr)), 1e-6)
        phi = np.linalg.solve(Xc.T @ Xc + kappa * np.eye(p), Xc.T @ (y - m) + kappa * phi0)
    else:
        phi = phi0
    theta = np.r_[m * (1 - phi.sum()), phi]
    if n >= 5:
        mu = np.clip(X @ theta, 0.05, None)
        lam_hat = 1.0 / np.mean((y - mu) ** 2 / (mu ** 2 * y))
        w = n / (n + n0)
        lcv = w * float(np.log(m / lam_hat)) + (1 - w) * prior["lcv8"]
    else:
        lcv = prior["lcv8"]
    return PP.IGModel(theta, float(m / np.exp(lcv)), p, n)


def geodesic(A: np.ndarray, B_: np.ndarray, t: float) -> np.ndarray:
    """Point at fraction t from A to B on the affine-invariant geodesic."""
    Ah, Aih = R.sqrtm(A), R.sqrtm_inv(A)
    M = Aih @ B_ @ Aih
    w, V = np.linalg.eigh((M + M.T) / 2)
    return Ah @ ((V * np.maximum(w, 1e-15) ** t) @ V.T) @ Ah
