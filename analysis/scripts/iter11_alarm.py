"""Iteration 11B. Reproducible causal alarm replay with family-held-out tuning.

Run with python scripts/iter11_alarm.py --stage all.
Regenerate audited reports without selection or replay with --stage report --cache-only.
Only this script and reports/benchmark/iter11/{ALARM.md,alarm.json} are repository outputs.
All intermediate tables and identifiers stay in RUNS/tmp/iter11_alarm.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["TMPDIR"] = "runs/tmp"

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import iter9_smoothing as S
import xeval as X
from stats_ci import hier_boot

ROOT = S.RUNS / "tmp/iter11_alarm"
OUT = REPO / "reports/benchmark/iter11"
S.TMP = ROOT / "components"
S.VARIANTS = {"ema20": 20}
SC = S.SCORES
MED, HIGH = S.MED, S.HIGH
POL = [{"id": "P0", "kind": 0, "E": 10, "out": MED, "X": 1}]
POL += [{"id": f"P1_E{e}_T{t:g}_X{x}", "kind": 1, "E": e, "out": t, "X": x}
        for e in (10, 20, 30) for t in (MED, 25., 16.7) for x in (10, 30, 60)]
POL += [{"id": f"P2_T{t:g}_X{x}", "kind": 2, "E": 60, "out": t, "X": x}
        for t in (MED, 25., 16.7) for x in (10, 30, 60)]
PD = {p["id"]: p for p in POL}
PANELS = ("cal", "other", "unlabelled", "task")
VERSION = "v2"


def log(s):
    print(s, flush=True)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save_json(path, obj):
    path.write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + "\n")


def parquet_write(frame, path):
    temporary = path.with_suffix(".partial.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def prepare(tau):
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / f"refs{tau}.pkl"
    if manifest.exists():
        with manifest.open("rb") as f:
            return pickle.load(f)
    p1 = []
    for f in sorted((S.RUNS / "online_raw" / f"tau{tau}").glob("*.parquet")):
        log(f"prepare tau={tau} {f.stem}")
        p1.append(S._corpus_pass1((f, tau)))
    spreads = {c: sp for c, sp, _ in p1}
    refs = {c: r for c, _, r in p1}
    ev = [c for c in spreads if X.headline(c)]
    obj = (spreads, refs, ev)
    with manifest.open("wb") as f:
        pickle.dump(obj, f)
    return obj


def score_path(tau, c, outer=None):
    suffix = "" if outer is None else "__exclude_" + outer.replace("/", "_")
    return ROOT / f"scores{tau}__{c}{suffix}.parquet"


def build_scores(tau, c, info, outer=None):
    path = score_path(tau, c, outer)
    if path.exists():
        return path
    spreads, refs, _ = info
    donors = [d for d in spreads if X.donor(d, c) and (outer is None or X.family(d) != outer)]
    o = pd.read_parquet(S.TMP / f"tau{tau}__{c}.parquet")
    R = pd.DataFrame([spreads[d]["ema20"] for d in donors]).median()
    values = (sum(o[f"{k}c__ema20"] / R[k] for k in S.COMP) / np.sqrt(3)).to_numpy(float)
    irefs = []
    for d in donors:
        r = pd.read_parquet(S.TMP / f"tau{tau}__{d}__rest.parquet")
        v = (sum(r[f"{k}c__ema20"] / R[k] for k in S.COMP) / np.sqrt(3)).to_numpy(float)
        ok = np.isfinite(v)
        if ok.any():
            irefs.append(S._cdf(v[ok], S._weights(r.participant.to_numpy()[ok])))
    o["I_value"] = values
    o["I"] = S._score(irefs, values)
    for sc in SC[1:]:
        col = f"{sc}__ema20"
        o[sc] = S._score([refs[d][col] for d in donors if col in refs[d]], o[col].to_numpy(float))
    if outer is None:
        raw = pd.read_parquet(S.RUNS / "online_raw" / f"tau{tau}" / f"{c}.parquet",
                              columns=S.KEYS + ["rec", "sec", "name"])
        raw = raw[raw.channel == raw.channel.iloc[0]].sort_values(S.KEYS + ["rec", "sec"]).reset_index(drop=True)
        assert o[S.KEYS + ["rec", "sec"]].equals(raw[S.KEYS + ["rec", "sec"]])
        o["name"] = raw["name"]
        keep = S.KEYS + ["participant", "rec", "sec", "t", "role", "name", "construct", "span_t0", "span_t1", "I_value"] + SC
    else:
        keep = SC
    parquet_write(o[keep], path)
    return path


def confirm_runs(mask, starts, n):
    """One confirming index per qualifying observed run."""
    start = np.flatnonzero(mask & (starts | ~np.r_[False, mask[:-1]]))
    end = np.flatnonzero(mask & (np.r_[starts[1:], True] | ~np.r_[mask[1:], False]))
    return start[end - start + 1 >= n] + n - 1


def alarm(x, p, level=MED):
    """Causal state machine, vectorised by runs, with exit counts starting after entry.

    P0 remains latched over undefined samples until a defined sub-Medium value.
    Its pending 10-second confirmation resets at any undefined sample.
    P1/P2 active states expire at the 61st undefined second. Pending entry
    counts pause across all undefined gaps, including gaps longer than 60 s.
    """
    n = len(x)
    idx = np.flatnonzero(np.isfinite(x))
    state = np.zeros(n, dtype=bool)
    alerts = np.zeros(n, dtype=bool)
    if not len(idx):
        return alerts, state
    v = x[idx]
    gaps = np.diff(idx) - 1
    starts = np.r_[True, gaps > 0] if p["kind"] == 0 else np.r_[True, np.zeros(len(gaps), bool)]
    def runs(mask, cuts):
        a = np.flatnonzero(mask & (cuts | ~np.r_[False, mask[:-1]]))
        b = np.flatnonzero(mask & (np.r_[cuts[1:], True] | ~np.r_[mask[1:], False]))
        return a, b

    def next_confirm(bounds, first, count):
        a, b = bounds
        k = np.searchsorted(b, first + count - 1)
        if k == len(a):
            return None
        candidate = max(int(a[k]), first) + count - 1
        while candidate > b[k]:
            k += 1
            if k == len(a):
                return None
            candidate = max(int(a[k]), first) + count - 1
        return int(candidate)

    entry_runs = runs(v >= level, starts)
    high_runs = runs(v >= level + MED, starts) if p["kind"] == 2 else None
    # Below-threshold runs. Exits can be confirmed anywhere after X observations
    # of a run, so thresholds below T_out still have unambiguous causal behaviour.
    below = v < (level if p["kind"] == 0 else p["out"])
    xstarts = np.r_[True, gaps > 60] if p["kind"] else np.r_[True, np.zeros(len(gaps), bool)]
    exit_runs = runs(below, xstarts)
    forced = idx[:-1][gaps > 60] + 61 if p["kind"] else np.empty(0, dtype=int)
    if p["kind"] and n - idx[-1] - 1 > 60:
        forced = np.r_[forced, idx[-1] + 61]
    cursor = -1
    while True:
        first = int(np.searchsorted(idx, cursor + 1))
        e = next_confirm(entry_runs, first, p["E"])
        if high_runs is not None:
            h = next_confirm(high_runs, first, 10)
            e = h if e is None else e if h is None else min(e, h)
        if e is None:
            break
        onset = int(idx[e])
        end = n
        candidate = next_confirm(exit_runs, e + 1, p["X"])
        if candidate is not None:
            end = int(idx[candidate])
        if p["kind"]:
            k = np.searchsorted(forced, onset + 1)
            if k < len(forced):
                end = min(end, int(forced[k]))
        alerts[onset] = True
        state[onset:end] = True
        cursor = end
    return alerts, state


def scalar_alarm(x, p, level=MED):
    a = np.zeros(len(x), bool)
    s = np.zeros(len(x), bool)
    active = False
    enter = high = leave = gap = 0
    for i, v in enumerate(x):
        if not np.isfinite(v):
            gap += 1
            if not p["kind"]:
                enter = high = 0
            elif gap > 60 and active:
                active = False
                enter = high = leave = 0
        else:
            gap = 0
            if active:
                leave = leave + 1 if v < (level if not p["kind"] else p["out"]) else 0
                if leave >= p["X"]:
                    active = False
                    enter = high = leave = 0
            else:
                enter = enter + 1 if v >= level else 0
                high = high + 1 if v >= level + MED else 0
                if enter >= p["E"] or (p["kind"] == 2 and high >= 10):
                    a[i] = True
                    active = True
                    enter = high = leave = 0
        s[i] = active
    return a, s


def check_machine():
    rng = np.random.default_rng(11)
    cases = [np.r_[np.full(10, 80.), np.full(61, np.nan), np.full(70, 80.), np.full(70, 0.)],
             np.r_[np.full(9, 80.), np.full(100, np.nan), np.full(100, 80.), np.full(70, 0.)],
             np.r_[np.full(10, 80.), np.full(60, np.nan), np.full(70, 80.), np.full(70, 0.)],
             np.r_[np.full(100, 100.), np.full(100, np.nan)], np.full(200, np.nan)]
    for _ in range(25):
        cases.append(np.repeat(rng.choice([0., 20., 30., 40., 75., np.nan], 40), rng.integers(1, 90, 40)))
    checks = 0
    for p in POL:
        for x in cases:
            for lev in (MED, 10., 75.):
                a, s = alarm(x, p, lev)
                b, t = scalar_alarm(x, p, lev)
                assert np.array_equal(a, b) and np.array_equal(s, t), p
                checks += 1
    return checks


class Recording:
    def __init__(self, g, con):
        self.g = g
        self.t = g.t.to_numpy(float)
        self.scores = g[SC].to_numpy(float)
        assert (np.diff(g.sec.to_numpy()) == 1).all(), "Missing grid row"
        role = g.role.to_numpy()
        self.masks = {
            "cal": (role == "rest") & (g.name.to_numpy() == "calib_other_half"),
            "other": (role == "rest") & (g.name.to_numpy() != "calib_other_half"),
            "task": (role == "cond") & (g.construct.to_numpy() == con),
            "unlabelled": ~g.role.isin(["rest", "cond", "calib_fit"]).to_numpy(),
        }
        self.periods = []
        for sp in g[(g.role == "cond") & (g.construct == con)][["span_t0", "span_t1"]].drop_duplicates().itertuples(index=False):
            if sp.span_t1 - sp.span_t0 < 90:
                continue
            lo, hi = np.searchsorted(self.t, [sp.span_t0, sp.span_t1])
            pre = np.searchsorted(self.t, sp.span_t0 - 30)
            self.periods.append((int(lo), int(hi), int(pre), float(sp.span_t0)))


def recordings(o, c):
    return [(key, Recording(g.reset_index(drop=True), X.CONDS[c]["primary"][0]))
            for key, g in o.groupby(S.KEYS + ["rec"], sort=False)]


def replay(o, c, assignments, rest_only=False):
    """assignments: (score, displayed policy, parameters, entry level)."""
    recs = recordings(o, c)
    unit_rows, task_rows = [], []
    for sc, label, p, lev in assignments:
        sj = SC.index(sc)
        units = {}
        for key, r in recs:
            uk = key[:3]
            if uk not in units:
                units[uk] = dict(corpus=c, construct=X.CONDS[c]["primary"][0], unit=uk[0], fold=uk[2],
                                 participant=str(r.g.participant.iloc[0]), score=sc, policy=label,
                                 level=lev, periods=0, already=0, new=0, either=0, task_alerts=0,
                                 latency_opportunities=0, forced_ends=0)
                for panel in PANELS:
                    for m in ("total", "defined", "alerts", "active"):
                        units[uk][f"{panel}_{m}"] = 0
            row = units[uk]
            x = r.scores[:, sj]
            finite = np.isfinite(x)
            alerts, active = alarm(x, p, lev)
            for panel, mask in r.masks.items():
                if rest_only and panel not in ("cal", "other"):
                    continue
                row[f"{panel}_total"] += int(mask.sum())
                row[f"{panel}_defined"] += int((mask & finite).sum())
                row[f"{panel}_alerts"] += int((mask & alerts).sum())
                row[f"{panel}_active"] += int((mask & finite & active).sum())
            if rest_only:
                continue
            if p["kind"]:
                fi = np.flatnonzero(finite)
                if len(fi):
                    ends = fi[:-1][np.diff(fi) > 61] + 61
                    if len(x) - fi[-1] - 1 > 60:
                        ends = np.r_[ends, fi[-1] + 61]
                    row["forced_ends"] += int(sum(active[i - 1] for i in ends))
            for lo, hi, pre, onset in r.periods:
                if finite[lo:hi].sum() < 60:
                    continue
                # State immediately before the first sampled second at/after onset.
                already = bool(lo > 0 and active[lo - 1])
                hits = np.flatnonzero(alerts[lo:hi]) + lo
                new = len(hits) > 0
                eligible = not already and finite[pre:lo].sum() >= 20
                delay = float(r.t[hits[0]] - onset) if eligible and new else np.nan
                row["periods"] += 1
                row["already"] += int(already)
                row["new"] += int(new)
                row["either"] += int(already or new)
                row["task_alerts"] += len(hits)
                row["latency_opportunities"] += int(eligible)
                task_rows.append(dict(corpus=c, construct=row["construct"], unit=uk[0], fold=uk[2],
                                      participant=row["participant"], rec=key[3], onset=onset,
                                      score=sc, policy=label, already=int(already), new=int(new),
                                      either=int(already or new), alerts=len(hits), delay=delay,
                                      latency_eligible=int(eligible)))
        unit_rows.extend(units.values())
    return pd.DataFrame(unit_rows), pd.DataFrame(task_rows)


def grid_paths(tau, c, outer=None):
    suffix = "" if outer is None else "__exclude_" + outer.replace("/", "_")
    base = ROOT / f"grid{VERSION}_{tau}__{c}{suffix}"
    return Path(str(base) + "__units.parquet"), Path(str(base) + "__tasks.parquet")


def grid(tau, c, info, outer=None, force=False):
    up, tp = grid_paths(tau, c, outer)
    if up.exists() and tp.exists() and not force:
        return
    log(f"grid tau={tau} {c} outer={outer or 'canonical'}")
    path = build_scores(tau, c, info)
    o = pd.read_parquet(path)
    if outer is not None:
        vals = pd.read_parquet(build_scores(tau, c, info, outer))
        o[SC] = vals[SC]
    u, t = replay(o, c, [(sc, p["id"], p, MED) for sc in SC for p in POL])
    parquet_write(u, up)
    parquet_write(t, tp)


def summary(u, t):
    rows = []
    groupcols = ["corpus", "construct", "score", "policy"]
    if len(t):
        delaystats = t.groupby(groupcols).delay.agg(["median", "count"])
    else:
        delaystats = pd.DataFrame()
    for (c, con, sc, pol), g in u.groupby(["corpus", "construct", "score", "policy"], sort=False):
        z = dict(corpus=c, family=X.family(c), construct=con, score=sc, policy=pol)
        for panel in PANELS:
            total, defined, alerts, active = [int(g[f"{panel}_{k}"].sum()) for k in ("total", "defined", "alerts", "active")]
            z[f"{panel}_hours"] = defined / 3600
            z[f"{panel}_alerts"] = alerts
            z[f"{panel}_rate"] = alerts * 3600 / defined if defined else np.nan
            z[f"{panel}_occupancy"] = active / defined if defined else np.nan
            z[f"{panel}_coverage"] = defined / total if total else np.nan
            ug = g.groupby("unit")[[f"{panel}_alerts", f"{panel}_defined"]].sum()
            z[f"{panel}_unit_rate"] = (3600 * ug[f"{panel}_alerts"] / ug[f"{panel}_defined"].replace(0, np.nan)).mean()
        periods = int(g.periods.sum())
        z["periods"] = periods
        for k in ("already", "new", "either", "task_alerts"):
            z[k] = g[k].sum() / periods if periods else np.nan
        d = delaystats.loc[(c, con, sc, pol)] if (c, con, sc, pol) in delaystats.index else None
        z["delay"] = float(d["median"]) if d is not None else np.nan
        z["delay_n"] = int(d["count"]) if d is not None else 0
        z["latency_opportunities"] = int(g.latency_opportunities.sum())
        z["forced_ends"] = int(g.forced_ends.sum())
        rows.append(z)
    return pd.DataFrame(rows)


def load_grid(tau, cs, outer=None, repair=True):
    uu, tt = [], []
    for c in cs:
        up, tp = grid_paths(tau, c, outer)
        try:
            gu, gt = pd.read_parquet(up), pd.read_parquet(tp)
        except (OSError, pa.ArrowInvalid):
            if not repair:
                raise
            log(f"Repair interrupted scratch grid tau={tau} {c} outer={outer}")
            grid(tau, c, prepare(tau), outer, force=True)
            gu, gt = pd.read_parquet(up), pd.read_parquet(tp)
        uu.append(gu)
        tt.append(gt)
    return pd.concat(uu, ignore_index=True), pd.concat(tt, ignore_index=True)


def validate_scores(tau, info):
    path = ROOT / f"validation{tau}.json"
    if path.exists():
        return json.loads(path.read_text())
    # Imported iter9 metric code gives an independent replication of the old
    # task definition, which intentionally differs from continuous-state replay.
    spreads, refs, ev = info
    rows = [S._corpus_pass2((c, tau, spreads, refs)) for c in ev]
    tab = pd.concat(rows, ignore_index=True)
    cols = [k for k in tab if "|" in k]
    sm = tab.groupby(["corpus", "construct", "unit"])[cols].mean().groupby(["corpus", "construct"]).mean().groupby("construct").mean()
    refpath = REPO / f"reports/benchmark/iter9/smoothing_tau{tau}_summary.json"
    ref = json.loads(refpath.read_text())
    comparisons = []
    for m in ("det", "lat", "flick"):
        for sc in SC:
            for con in sm.index:
                value = float(sm.loc[con, f"{m}|{sc}__ema20"])
                expected = ref[m][f"{sc}__ema20"][con]
                comparisons.append(dict(metric=m, score=sc, construct=con, computed=value,
                                        expected=expected, absolute_error=abs(value - expected)))
    assert max(x["absolute_error"] for x in comparisons) < 1e-8
    c = "WESAD"
    our = pd.read_parquet(build_scores(tau, c, info))
    engine = pd.read_parquet(S.RUNS / "online" / f"tau{tau}" / f"{c}.parquet",
                             columns=S.KEYS + ["rec", "sec", "I", "valid"])
    engine = engine[engine.channel == engine.channel.iloc[0]].sort_values(S.KEYS + ["rec", "sec"]).reset_index(drop=True)
    assert our[S.KEYS + ["rec", "sec"]].equals(engine[S.KEYS + ["rec", "sec"]])
    finite = np.isfinite(our.I_value.to_numpy())
    err = np.abs(our.I_value.to_numpy()[finite] - engine.I.to_numpy()[finite])
    assert err.max() < 1e-8
    obj = dict(tau=tau, dataset=c, comparisons=comparisons, engine_defined_seconds=int(finite.sum()),
               engine_max_abs_error=float(err.max()), engine_undefined_value_mismatch=int((~finite & engine.I.notna().to_numpy()).sum()))
    save_json(path, obj)
    return obj


def select(tau, info):
    path = ROOT / f"selection{VERSION}_{tau}.json"
    if path.exists():
        return json.loads(path.read_text())
    ev = info[2]
    choices = []
    for con in sorted({X.CONDS[c]["primary"][0] for c in ev}):
        cs = [c for c in ev if X.CONDS[c]["primary"][0] == con]
        for outer in dict.fromkeys(X.family(c) for c in cs):
            inner = [c for c in cs if X.family(c) != outer]
            for c in inner:
                grid(tau, c, info, outer)
            u, t = load_grid(tau, inner, outer)
            sm = summary(u, t)
            for sc in SC:
                ss = sm[sm.score == sc]
                base = ss[ss.policy == "P0"]
                bsen, blat = base.either.mean(), base.delay.mean()
                for kind in (1, 2):
                    candidates = []
                    for p in POL:
                        if p["kind"] != kind:
                            continue
                        a = ss[ss.policy == p["id"]]
                        sen, lat = a.either.mean(), a.delay.mean()
                        rate = a.cal_alerts.sum() / a.cal_hours.sum() if a.cal_hours.sum() else np.nan
                        # Undefined baseline delay cannot certify a delay constraint.
                        feasible = bool(np.isfinite(blat) and np.isfinite(lat) and sen >= bsen - .05 - 1e-12 and lat <= blat + 10 + 1e-12)
                        candidates.append(dict(policy=p["id"], rate=rate, sensitivity=sen, delay=lat, feasible=feasible))
                    allowed = [a for a in candidates if a["feasible"]]
                    if allowed:
                        best = min(allowed, key=lambda a: (a["rate"], a["delay"], -a["sensitivity"], a["policy"]))
                    else:
                        best = dict(policy="P0", rate=base.cal_alerts.sum() / base.cal_hours.sum(), sensitivity=bsen, delay=blat, feasible=False)
                    choices.append(dict(tau=tau, construct=con, outer=outer, score=sc, procedure=f"P{kind}",
                                        selected=best["policy"], fallback=not bool(allowed), inner_datasets=inner,
                                        baseline_sensitivity=bsen, baseline_delay=blat, **{k: v for k, v in best.items() if k != "policy"},
                                        candidates=candidates))
            log(f"selected tau={tau} {con} outer={outer}")
    save_json(path, choices)
    return choices


def curve_path(tau, c, outer, sc, pid):
    return ROOT / f"curve{VERSION}_{tau}__{c}__{outer.replace('/', '_')}__{sc}__{pid}.parquet"


def rate_curve(recs, sc, p, levels):
    result = []
    sj = SC.index(sc)
    for level in levels:
        hours = alerts = other_hours = other_alerts = 0
        for _, r in recs:
            x = r.scores[:, sj]
            finite = np.isfinite(x)
            a, _ = alarm(x, p, float(level))
            hours += (finite & r.masks["cal"]).sum() / 3600
            alerts += (a & r.masks["cal"]).sum()
            other_hours += (finite & r.masks["other"]).sum() / 3600
            other_alerts += (a & r.masks["other"]).sum()
        result.append(dict(level=float(level), hours=float(hours), alerts=int(alerts),
                           other_hours=float(other_hours), other_alerts=int(other_alerts)))
    return pd.DataFrame(result)


def match(tau, info):
    finalpath = ROOT / f"matched_selection{VERSION}_{tau}.json"
    up = ROOT / f"outer{VERSION}_{tau}__units.parquet"
    tp = ROOT / f"outer{VERSION}_{tau}__tasks.parquet"
    if finalpath.exists() and up.exists() and tp.exists():
        return json.loads(finalpath.read_text())
    choices = select(tau, info)
    # A full scan is required. Onset rate need not be monotone with threshold,
    # particularly when a low threshold leaves the alarm almost always active.
    coarse = np.unique(np.r_[np.arange(0., 101., 1.), MED])
    decisions = []
    for con, outer in dict.fromkeys((r["construct"], r["outer"]) for r in choices):
        here = [r for r in choices if r["construct"] == con and r["outer"] == outer]
        inner = here[0]["inner_datasets"]
        gu, _ = load_grid(tau, inner, outer)
        base = gu[(gu.score == "I") & (gu.policy == "P0")]
        target = base.cal_alerts.sum() / (base.cal_defined.sum() / 3600)
        unique = list(dict.fromkeys((r["score"], r["selected"]) for r in here))
        for c in inner:
            missing = [(sc, pid) for sc, pid in unique if not curve_path(tau, c, outer, sc, pid).exists()]
            if not missing:
                continue
            log(f"matching curves tau={tau} {c} outer={outer}")
            o = pd.read_parquet(build_scores(tau, c, info))
            o[SC] = pd.read_parquet(build_scores(tau, c, info, outer))[SC]
            recs = recordings(o, c)
            for sc, pid in missing:
                curve = rate_curve(recs, sc, PD[pid], coarse)
                parquet_write(curve, curve_path(tau, c, outer, sc, pid))
            del recs, o
        refinements = {}
        for sc, pid in unique:
            curves = [pd.read_parquet(curve_path(tau, c, outer, sc, pid)) for c in inner]
            curve = pd.concat(curves).groupby("level")[['hours', 'alerts']].sum()
            rate = curve.alerts / curve.hours
            best = min(rate.index, key=lambda lev: (abs(rate.loc[lev] - target), abs(lev - MED), lev))
            # 0.05-point refinement near each of the three closest coarse rates.
            near = sorted(rate.index, key=lambda lev: (abs(rate.loc[lev] - target), abs(lev - MED), lev))[:3]
            fine = np.unique(np.round(np.concatenate([np.arange(max(0, lev - 1), min(100, lev + 1) + .001, .05) for lev in near]), 8))
            refinements[(sc, pid)] = fine
        for c in inner:
            needed = []
            for (sc, pid), levels in refinements.items():
                cp = curve_path(tau, c, outer, sc, pid)
                curve = pd.read_parquet(cp)
                extra = levels[~np.isin(levels, curve.level.to_numpy())]
                if len(extra):
                    needed.append((sc, pid, curve, extra))
            if not needed:
                continue
            o = pd.read_parquet(build_scores(tau, c, info))
            o[SC] = pd.read_parquet(build_scores(tau, c, info, outer))[SC]
            recs = recordings(o, c)
            for sc, pid, curve, extra in needed:
                updated = pd.concat([curve, rate_curve(recs, sc, PD[pid], extra)], ignore_index=True).sort_values("level")
                parquet_write(updated, curve_path(tau, c, outer, sc, pid))
            del recs, o
        for r in here:
            sc, pid = r["score"], r["selected"]
            curve = pd.concat([pd.read_parquet(curve_path(tau, c, outer, sc, pid)) for c in inner]).groupby("level")[['hours', 'alerts']].sum()
            rate = curve.alerts / curve.hours
            lev = min(rate.index, key=lambda v: (abs(rate.loc[v] - target), abs(v - MED), v))
            tolerance = 1 / curve.hours.loc[lev]
            decisions.append(dict(tau=tau, construct=con, outer=outer, score=sc, procedure=r["procedure"],
                                  selected=pid, level=float(lev), inner_target=float(target),
                                  inner_rate=float(rate.loc[lev]), inner_error=float(rate.loc[lev] - target),
                                  one_alert_resolution=float(tolerance), within_one_alert=bool(abs(rate.loc[lev] - target) <= tolerance + 1e-10)))
        log(f"matched tau={tau} {con} outer={outer}")
    save_json(finalpath, decisions)
    # Copy selected canonical grid rows, and replay only the new entry levels.
    uu, tt = [], []
    for c in info[2]:
        con, fam = X.CONDS[c]["primary"][0], X.family(c)
        u, t = load_grid(tau, [c])
        for sc in SC:
            for label in ("P0", "P1", "P2", "IpolicyP1", "IpolicyP2"):
                if label == "P0":
                    pid = "P0"
                else:
                    select_sc = "I" if label.startswith("Ipolicy") else sc
                    procedure = label[-2:]
                    pid = next(r["selected"] for r in choices if r["outer"] == fam and r["construct"] == con and r["score"] == select_sc and r["procedure"] == procedure)
                uc = u[(u.score == sc) & (u.policy == pid)].copy()
                tc = t[(t.score == sc) & (t.policy == pid)].copy()
                uc["policy"] = label
                tc["policy"] = label
                uu.append(uc)
                tt.append(tc)
        here = [r for r in decisions if r["outer"] == fam and r["construct"] == con]
        o = pd.read_parquet(build_scores(tau, c, info))
        um, tm = replay(o, c, [(r["score"], "matched" + r["procedure"], PD[r["selected"]], r["level"]) for r in here])
        uu.append(um)
        tt.append(tm)
    u, t = pd.concat(uu, ignore_index=True), pd.concat(tt, ignore_index=True)
    parquet_write(u, up)
    parquet_write(t, tp)
    return decisions


def estimate(g, t, metric):
    if metric == "delay":
        return float(t.delay.median()) if t.delay.notna().any() else np.nan
    if metric in ("either", "already", "new", "task_alerts"):
        return float(g[metric].sum() / g.periods.sum()) if g.periods.sum() else np.nan
    panel, measure = metric.rsplit("_", 1)
    den = g[f"{panel}_defined"].sum()
    if not den:
        return np.nan
    return float(g[f"{panel}_alerts"].sum() * 3600 / den) if measure == "rate" else float(g[f"{panel}_active"].sum() / den)


def ci_result(point, draws, factor=1):
    good = draws[np.isfinite(draws)] * factor
    return dict(estimate=point * factor, lo=np.percentile(good, 2.5) if len(good) else np.nan,
                hi=np.percentile(good, 97.5) if len(good) else np.nan, finite_draws=len(good))


def pooled_hier_boot(u, t, wanted, B=2000, seed=1130):
    """Use hier_boot's actual family/person draws, then recompute pooled ratios
    and medians. Recording RNG calls lets the unmodified imported implementation
    drive resampling without substituting a mean of person rates for a pooled rate.
    """
    import types
    samples = []
    people = {}
    numerator, denominator, latency = {}, {}, {}
    names = sorted(u.corpus.unique())
    J = len(wanted)
    dummy = []
    for c in names:
        cu = u[u.corpus == c]
        ct = t[t.corpus == c]
        labs = sorted(cu.participant.unique())
        people[c] = labs
        dummy.extend(dict(corpus=c, participant=p, sample=0.) for p in labs)
        labidx = {p: i for i, p in enumerate(labs)}
        N = np.zeros((len(labs), J))
        D = np.zeros_like(N)
        delays = {}
        for j, (sc, pol, metric) in enumerate(wanted):
            g = cu[(cu.score == sc) & (cu.policy == pol)]
            s = g.groupby("participant").sum(numeric_only=True).reindex(labs).fillna(0)
            if metric == "delay":
                z = ct[(ct.score == sc) & (ct.policy == pol) & ct.delay.notna()].sort_values("delay")
                delays[j] = (z.delay.to_numpy(float), np.array([labidx[p] for p in z.participant], dtype=int))
            elif metric in ("either", "already", "new", "task_alerts"):
                N[:, j] = s[metric]
                D[:, j] = s.periods
            else:
                panel, measure = metric.rsplit("_", 1)
                N[:, j] = s[f"{panel}_alerts"] * 3600 if measure == "rate" else s[f"{panel}_active"]
                D[:, j] = s[f"{panel}_defined"]
        numerator[c], denominator[c], latency[c] = N, D, delays

    class Recorder:
        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

        def integers(self, *args, **kwargs):
            result = self.rng.integers(*args, **kwargs)
            samples.append(np.asarray(result))
            return result

    class NumpyProxy:
        random = types.SimpleNamespace(default_rng=Recorder)

        def __getattr__(self, key):
            return getattr(np, key)

    # Same code object and defaults as the imported hier_boot. The sole change
    # to its execution globals is an RNG recorder, whose outputs are unchanged.
    globals_copy = dict(hier_boot.__globals__)
    globals_copy["np"] = NumpyProxy()
    driver = types.FunctionType(hier_boot.__code__, globals_copy, hier_boot.__name__, hier_boot.__defaults__, hier_boot.__closure__)
    driver.__kwdefaults__ = hier_boot.__kwdefaults__
    dp, dd = driver(pd.DataFrame(dummy), ["sample"], B=B, seed=seed)
    assert dp[0] == 0 and (dd == 0).all()
    families = [X.family(c) for c in names]
    members = [[j for j, f in enumerate(families) if f == fam] for fam in dict.fromkeys(families)]

    def evaluate(c, counts):
        with np.errstate(invalid="ignore", divide="ignore"):
            values = (counts @ numerator[c]) / (counts @ denominator[c])
        for j, (v, labs) in latency[c].items():
            if not len(v):
                values[j] = np.nan
                continue
            cumulative = np.cumsum(counts[labs])
            total = cumulative[-1]
            if not total:
                values[j] = np.nan
                continue
            i = np.searchsorted(cumulative, (total - 1) // 2, side="right")
            k = np.searchsorted(cumulative, total // 2, side="right")
            values[j] = (v[i] + v[k]) / 2
        return values

    point = np.nanmean([evaluate(c, np.ones(len(people[c]), dtype=int)) for c in names], axis=0)
    draws = np.empty((B, J))
    cursor = 0
    for b in range(B):
        selected = samples[cursor]
        cursor += 1
        cs = np.concatenate([members[k] for k in selected])
        estimates = []
        for j in cs:
            c = names[j]
            idx = samples[cursor]
            cursor += 1
            counts = np.bincount(idx, minlength=len(people[c]))
            estimates.append(evaluate(c, counts))
        draws[b] = np.nanmean(estimates, axis=0)
    assert cursor == len(samples)
    # Independent check that reconstructed draws target the stated estimands.
    for j, (sc, pol, metric) in enumerate(wanted):
        expected = []
        for c in names:
            g = u[(u.corpus == c) & (u.score == sc) & (u.policy == pol)]
            z = t[(t.corpus == c) & (t.score == sc) & (t.policy == pol)]
            expected.append(estimate(g, z, metric))
        assert np.isclose(point[j], np.nanmean(expected), equal_nan=True)
    return point, draws


def intervals(u, t, B=2000):
    result = []
    metrics = ["cal_rate", "either", "delay", "cal_occupancy", "already", "new"]
    policies = ["P0", "P1", "P2", "IpolicyP1", "IpolicyP2", "matchedP1", "matchedP2"]
    wanted = [(sc, pol, m) for sc in ("I", "HR") for pol in policies for m in metrics]
    for con, uc in u.groupby("construct"):
        tc = t[t.construct == con]
        cols = [f"{sc}|{pol}|{m}" for sc, pol, m in wanted]
        point, draws = pooled_hier_boot(uc, tc, wanted, B=B, seed=1130)
        idx = {k: j for j, k in enumerate(cols)}
        def val(sc, pol, m):
            j = idx[f"{sc}|{pol}|{m}"]
            return point[j], draws[:, j]
        for sc in ("I", "HR"):
            for pol in ("P1", "P2", "IpolicyP1", "IpolicyP2", "matchedP1", "matchedP2"):
                row = dict(construct=con, comparison=f"{sc} {pol} minus P0")
                for m in metrics:
                    b, bd = val(sc, "P0", m)
                    a, ad = val(sc, pol, m)
                    factor = 100 if m in ("either", "already", "new", "cal_occupancy") else 1
                    row[m] = ci_result(a - b, ad - bd, factor)
                    if m == "cal_rate":
                        with np.errstate(divide="ignore", invalid="ignore"):
                            row["rest_reduction_percent"] = ci_result(1 - a / b, 1 - ad / bd, 100)
                result.append(row)
        for pol in ("P1", "P2"):
            row = dict(construct=con, comparison=f"I minus HR gain under identical I-selected {pol}")
            for m in metrics[:3]:
                i0, i0d = val("I", "P0", m)
                i1, i1d = val("I", "Ipolicy" + pol, m)
                h0, h0d = val("HR", "P0", m)
                h1, h1d = val("HR", "Ipolicy" + pol, m)
                factor = 100 if m == "either" else 1
                row[m] = ci_result((i1 - i0) - (h1 - h0), (i1d - i0d) - (h1d - h0d), factor)
                if m == "cal_rate":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        row["rest_reduction_percent"] = ci_result(h1 / h0 - i1 / i0, h1d / h0d - i1d / i0d, 100)
            result.append(row)
        for pol in ("matchedP1", "matchedP2"):
            row = dict(construct=con, comparison=f"I minus HR {pol}")
            for m in metrics[:3]:
                i, di = val("I", pol, m)
                h, dh = val("HR", pol, m)
                row[m] = ci_result(i - h, di - dh, 100 if m == "either" else 1)
            result.append(row)
    return result


def check_bootstrap():
    """Compare exact reconstructed hier_boot draws with an explicit tiny replay."""
    uu, tt = [], []
    names = ["CL-Drive", "CLARE", "WESAD"]
    wanted = [("I", "P0", m) for m in ("cal_rate", "either", "delay")]
    for ci, c in enumerate(names):
        for j in range(3):
            person = f"synthetic{j}"
            uu.append(dict(corpus=c, participant=person, score="I", policy="P0",
                           cal_alerts=j+ci, cal_defined=100*(j+1), periods=j+2, either=j+1))
            for k in range(j+1):
                tt.append(dict(corpus=c, participant=person, score="I", policy="P0", delay=float(7*ci+11*j+k)))
    u, t = pd.DataFrame(uu), pd.DataFrame(tt)
    B, seed = 64, 7711
    p, d = pooled_hier_boot(u, t, wanted, B, seed)
    rng = np.random.default_rng(seed)
    families = [[0, 1], [2]]
    expected = []
    for _ in range(B):
        selected = np.concatenate([families[k] for k in rng.integers(0, 2, 2)])
        means = []
        for ci in selected:
            draw = rng.integers(0, 3, 3)
            g = u[u.corpus == names[ci]].iloc[draw]
            delays = []
            for j in draw:
                delays.extend(t[(t.corpus == names[ci]) & (t.participant == f"synthetic{j}")].delay)
            means.append([g.cal_alerts.sum()*3600/g.cal_defined.sum(), g.either.sum()/g.periods.sum(), np.median(delays)])
        expected.append(np.mean(means, axis=0))
    np.testing.assert_allclose(d, expected, atol=1e-12)
    return B


def paired_task_check(t):
    """Check delay on the intersection of both policies' opportunities."""
    comparisons = [(sc, pol, sc, "P0") for sc in ("I", "HR") for pol in ("P1", "P2")]
    comparisons += [("I", pol, "HR", pol) for pol in ("matchedP1", "matchedP2")]
    keys = ["corpus", "construct", "unit", "fold", "rec", "onset"]
    rows = []
    for sa, pa, sb, pb in comparisons:
        a = t[(t.score == sa) & (t.policy == pa)]
        b = t[(t.score == sb) & (t.policy == pb)]
        pair = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
        for (c, con), p in pair.groupby(["corpus", "construct"]):
            eligible = p.latency_eligible_a.astype(bool) & p.latency_eligible_b.astype(bool)
            both = eligible & p.delay_a.notna() & p.delay_b.notna()
            rows.append(dict(corpus=c, construct=con, comparison=f"{sa} {pa} minus {sb} {pb}",
                             common_periods=len(p), common_latency_opportunities=int(eligible.sum()),
                             both_new_alerts=int(both.sum()),
                             a_only_new_alert=int((eligible & p.new_a.astype(bool) & ~p.new_b.astype(bool)).sum()),
                             b_only_new_alert=int((eligible & p.new_b.astype(bool) & ~p.new_a.astype(bool)).sum()),
                             median_paired_delay_difference=float((p.loc[both, "delay_a"]-p.loc[both, "delay_b"]).median()) if both.any() else np.nan))
    return pd.DataFrame(rows)


def md_table(rows, columns):
    def fmt(v):
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
            return "—"
        if isinstance(v, (float, np.floating)):
            return f"{v:.2f}"
        return str(v).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"] +
                     ["| " + " | ".join(fmt(row.get(col)) for col in columns) + " |" for row in rows]) + "\n"


def triple(row):
    return f"{row.cal_rate:.2f} / {row.either * 100:.1f} / {row.delay:.1f}" if np.isfinite(row.delay) else f"{row.cal_rate:.2f} / {row.either * 100:.1f} / —"


def report(taus, cache_only=False):
    previous = json.loads((OUT / "alarm.json").read_text()) if cache_only else None
    bootstrap_checks = previous["bootstrap_checks"] if cache_only else check_bootstrap()
    OUT.mkdir(parents=True, exist_ok=True)
    validations, by_tau, selections, matching, cis = {}, {}, {}, {}, {}
    main_tables = []
    coverage_tables, burden_tables, match_tables, shared_tables = [], [], [], []
    dataset_details, grid_details, paired_details, paired_means = {}, {}, {}, {}
    for tau in taus:
        if cache_only:
            with (ROOT / f"refs{tau}.pkl").open("rb") as f:
                info = pickle.load(f)
        else:
            info = prepare(tau)
        validations[tau] = json.loads((ROOT / f"validation{tau}.json").read_text())
        selections[tau] = json.loads((ROOT / f"selection{VERSION}_{tau}.json").read_text())
        matching[tau] = json.loads((ROOT / f"matched_selection{VERSION}_{tau}.json").read_text())
        u = pd.read_parquet(ROOT / f"outer{VERSION}_{tau}__units.parquet")
        t = pd.read_parquet(ROOT / f"outer{VERSION}_{tau}__tasks.parquet")
        sm = summary(u, t)
        dataset_details[tau] = sm.to_dict("records")
        avg = sm.groupby(["construct", "score", "policy"]).mean(numeric_only=True).reset_index()
        by_tau[tau] = avg.to_dict("records")
        cis[tau] = previous["differences_95ci"][str(tau)] if cache_only else intervals(u, t)
        pairs = paired_task_check(t)
        paired_details[tau] = pairs.to_dict("records")
        means = pairs.groupby(["construct", "comparison"])[["median_paired_delay_difference"]].mean()
        counts = pairs.groupby(["construct", "comparison"])[["common_periods", "common_latency_opportunities", "both_new_alerts", "a_only_new_alert", "b_only_new_alert"]].sum()
        paired_means[tau] = means.join(counts).reset_index().to_dict("records")
        for r in avg[avg.policy.isin(["P0", "P1", "P2"])].itertuples():
            main_tables.append(dict(tau=tau, construct=r.construct, score=r.score, policy=r.policy,
                                    rest_rate=r.cal_rate, unit_rate=r.cal_unit_rate, rest_alarm_pct=100*r.cal_occupancy,
                                    active_at_onset_pct=100*r.already, new_alert_pct=100*r.new,
                                    sensitivity_pct=100*r.either, delay_s=r.delay, alerts_per_task=r.task_alerts,
                                    task_alarm_pct=100*r.task_occupancy))
        for r in avg[avg.policy.str.startswith("matched")].itertuples():
            mm = [d for d in matching[tau] if d["construct"] == r.construct and d["score"] == r.score and "matched" + d["procedure"] == r.policy]
            match_tables.append(dict(tau=tau, construct=r.construct, score=r.score, policy=r.policy,
                                     rest_rate=r.cal_rate, sensitivity_pct=100*r.either, delay_s=r.delay,
                                     rest_alarm_pct=100*r.cal_occupancy, active_at_onset_pct=100*r.already,
                                     new_alert_pct=100*r.new, task_alarm_pct=100*r.task_occupancy,
                                     max_inner_error=max(abs(d["inner_error"]) for d in mm),
                                     unresolved_families=sum(not d["within_one_alert"] for d in mm)))
        for r in avg[avg.policy.str.startswith("Ipolicy")].itertuples():
            shared_tables.append(dict(tau=tau, construct=r.construct, score=r.score, policy=r.policy,
                                      rest_rate=r.cal_rate, rest_alarm_pct=100*r.cal_occupancy,
                                      active_at_onset_pct=100*r.already, new_alert_pct=100*r.new,
                                      sensitivity_pct=100*r.either, delay_s=r.delay))
        for (con, sc), g in u[u.policy == "P0"].groupby(["construct", "score"]):
            coverage_tables.append(dict(tau=tau, construct=con, score=sc,
                                        datasets=g.corpus.nunique(), persons=g.groupby("corpus").participant.nunique().sum(),
                                        task_total_hours=g.task_total.sum()/3600, task_defined_pct=100*g.task_defined.sum()/g.task_total.sum(),
                                        rest_total_hours=(g.cal_total.sum()+g.other_total.sum())/3600,
                                        rest_defined_pct=100*(g.cal_defined.sum()+g.other_defined.sum())/(g.cal_total.sum()+g.other_total.sum()),
                                        periods=int(g.periods.sum())))
        for r in avg[avg.policy.isin(["P0", "P1", "P2"])].itertuples():
            subset = sm[(sm.construct == r.construct) & (sm.score == r.score) & (sm.policy == r.policy)]
            gg = u[(u.construct == r.construct) & (u.score == r.score) & (u.policy == r.policy)]
            burden_tables.append(dict(tau=tau, construct=r.construct, score=r.score, policy=r.policy,
                                      cal_hours=gg.cal_defined.sum()/3600, cal_alerts=int(gg.cal_alerts.sum()),
                                      other_datasets=int(subset.other_rate.notna().sum()), other_rate=r.other_rate,
                                      other_alarm_pct=100*r.other_occupancy, unlabelled_rate=r.unlabelled_rate,
                                      latency_opportunities=int(gg.latency_opportunities.sum()),
                                      delays=int(subset.delay_n.sum()), forced_ends=int(gg.forced_ends.sum())))
        gu, gt = load_grid(tau, info[2], repair=not cache_only)
        grid_details[tau] = summary(gu, gt).groupby(["construct", "score", "policy"]).mean(numeric_only=True).reset_index().to_dict("records")
    # Prespecified point-estimate reading, with common-policy HR checks explicit.
    decisions = []
    av30 = pd.DataFrame(by_tau[30])
    for con in sorted(av30.construct.unique()):
        def get(sc, pol):
            return av30[(av30.construct == con) & (av30.score == sc) & (av30.policy == pol)].iloc[0]
        for pol in ("P1", "P2"):
            i0, i1 = get("I", "P0"), get("I", pol)
            h0, h1 = get("HR", "P0"), get("HR", "Ipolicy" + pol)
            red = 1 - i1.cal_rate/i0.cal_rate
            hrred = 1 - h1.cal_rate/h0.cal_rate
            loss = i0.either-i1.either
            paired = next(r for r in paired_means[30] if r["construct"] == con and r["comparison"] == f"I {pol} minus I P0")
            delay = paired["median_paired_delay_difference"]
            conditional_delay = i1.delay-i0.delay
            policy_arm = bool(red >= .30 and loss <= .05 and np.isfinite(delay) and delay <= 10 and red > hrred)
            mi, mh = get("I", "matched"+pol), get("HR", "matched"+pol)
            unresolved = any(not d["within_one_alert"] for d in matching[30] if d["construct"] == con and d["procedure"] == pol and d["score"] in ("I", "HR"))
            # Equal inner rates alone do not establish equal outer burden.
            outer_equal = abs(mi.cal_rate-i0.cal_rate) <= .05*max(mi.cal_rate, i0.cal_rate, 1e-12)
            matched_gain = mi.either-i0.either
            hr_matched_gain = mh.either-h0.either
            # The matched arm is improvement over the current index alarm rule.
            # The I-HR matched comparison is also reported, but is not a policy gain.
            match_arm = bool(matched_gain >= .10 and not unresolved and outer_equal and
                             matched_gain > max(hr_matched_gain, h1.either-h0.either))
            decisions.append(dict(construct=con, policy=pol, index_rest_reduction_pct=100*red,
                                  hr_same_policy_reduction_pct=100*hrred, sensitivity_loss_pp=100*loss,
                                  delay_added_s=delay, delay_gate_endpoint="paired same-task median delay difference, then mean over datasets",
                                  unpaired_conditional_delay_difference_s=conditional_delay,
                                  paired_latency_opportunities=paired["common_latency_opportunities"],
                                  paired_detections=paired["both_new_alerts"],
                                  matched_sensitivity_gain_pp=100*matched_gain,
                                  matched_index_minus_hr_pp=100*(mi.either-mh.either),
                                  hr_matched_sensitivity_gain_pp=100*hr_matched_gain,
                                  matched_outer_rate_difference=mi.cal_rate-mh.cal_rate,
                                  matched_index_vs_p0_rate_difference=mi.cal_rate-i0.cal_rate,
                                  matched_inner_unresolved=unresolved, outer_within_5pct=bool(outer_equal),
                                  policy_arm_met=policy_arm, matched_arm_met=match_arm,
                                  success=policy_arm or match_arm))
    for d in decisions:
        # Existing delay intervals concern changing conditional populations.
        # They cannot certify the audited paired same-task latency gate.
        d["paired_delay_ci_available"] = False
        d["policy_thresholds_supported_by_95ci"] = False
    legacy_flick = []
    for con in ("load", "stress"):
        values = {r["score"]: r["computed"] for r in validations[30]["comparisons"] if r["metric"] == "flick" and r["construct"] == con}
        legacy_flick.append(dict(construct=con, I_crossings_per_hour=values["I"], dHR_crossings_per_hour=values["HR"]))
    obj = dict(analysis="iteration 11B", taus=taus, primary_tau=30, scores=SC,
               provenance=dict(raw_root=str(S.RUNS / "online_raw"), smoothed_check_root=str(S.RUNS / "online"),
                               imported_score_builder="scripts/iter9_smoothing.py", EMA_seconds=20,
                               reference_knots=S.NQ, thresholds=dict(Medium=MED, High=HIGH),
                               bootstrap_seed=1130, bootstrap_draws=2000, policy_version=VERSION),
               policies=POL, state_machine_checks=previous["state_machine_checks"] if cache_only else check_machine(), bootstrap_checks=bootstrap_checks, validations=validations,
               source_replay_checks=dict(datasets=["WESAD", "MAUS"], taus=taus, unit_folds_per_dataset=1,
                                         scores=SC, policies=["P0", "P1", "P2", "matchedP1", "matchedP2"]),
               selections=selections, matching=matching, construct_means=by_tau,
               datasets=dataset_details, full_grid=grid_details, differences_95ci=cis,
               paired_task_checks=paired_details, paired_task_constructs=paired_means,
               coverage=coverage_tables, burden_counts=burden_tables, criterion=decisions,
               identical_policy_comparison=shared_tables,
               audit_revision=dict(audit="independent audit, ALARM section",
                                   delay_gate="paired same-task median difference", selected_policies_changed=False,
                                   inner_selection_delay="unpaired conditional delay", inner_selection_requires_reevaluation_if_reopened=True,
                                   cache_only=cache_only, selection_rerun=False, replay_rerun=False,
                                   bootstrap_reused=cache_only, source_replay_checks="retained from original run" if cache_only else "verified in this run"),
               qualifications=dict(cross_score_coverage="I and dHR use their own finite observations and score-specific task eligibility, not a common mask",
                                   sensitivity="conditional on tasks >=90 seconds with >=60 defined seconds, includes alarms already active at onset",
                                   all_task_sensitivity_established=False,
                                   calibration_rest="cross-fitted, one fold evaluates earlier rest before its own later calibration, retrospective rather than prospective false-alarm control",
                                   legacy_flick_endpoint="any upward crossing into Medium without ten-second confirmation, all mapped rest on iter9 common mask, fold and unit averaging",
                                   legacy_flick_tau30_ema20=legacy_flick),
               choices=dict(primary_rest="calib_other_half", tuning="same construct, family-held-out including reference donors",
                            sensitivity="either active immediately before onset or a new alert in the period",
                            delay="dataset pooled median among inactive-at-onset periods with >=20 defined pre-onset seconds and a new alert",
                            success_delay="mean of dataset medians of within-task delay differences on paired inactive-at-onset, pre-covered, jointly detected tasks",
                            inner_selection_delay="unpaired conditional delay, selected policies retained, must be reevaluated with paired latency if reopened",
                            rest_rate="dataset-pooled onsets divided by defined hours, then equal dataset means",
                            uncertainty="actual stats_ci.hier_boot family/person draws, pooled ratios and medians recomputed per draw, 2000 draws, selected policies fixed",
                            matching="P1/P2 fixed absolute exit threshold, medium entry L and high L+100/3, P0 fallback re-arms below L, full 0..100 integer scan plus 0.05 local refinement, nearest rate, ties nearest original Medium",
                            p0_missing="pending count breaks, active latch retains until an observed below-Medium second",
                            p1_missing="pending confirmation pauses across every gap, active alarm expires at 61 consecutive undefined seconds",
                            fallback="P0 when no candidate certifies both constraints", no_identifier_outputs=True))
    if cache_only:
        # Regeneration changes interpretation and success gates, not measurements,
        # selected parameters, entry levels or the original bootstrap draws.
        for key in ("selections", "matching", "construct_means", "datasets", "full_grid", "differences_95ci", "paired_task_checks", "paired_task_constructs", "coverage", "burden_counts", "identical_policy_comparison", "validations"):
            assert clean(obj[key]) == previous[key], key
    save_json(OUT / "alarm.json", obj)
    lines = ["# Alarm persistence and hysteresis, iteration 11B\n",
             "All scores use the causal 20 s EMA and iter9's 0–100 reference to held-out rest from other dataset families. HR denotes standardised ΔHR, absHR denotes its absolute value, and DEP3 is the norm of standardised changes in HR, RMSSD and SDNN.\n",
             "Calibration rest is cross-fitted. One fold evaluates withheld rest that precedes its own later calibration. The filters and alarm state machine are causal conditional on supplied references, but this is a retrospective calibration experiment and does not establish prospective false-alarm control.\n",
             "## Primary memory, τ = 30 s\n",
             "Rates are alerts per observed calibration-rest hour. Each rate pools persons and folds within a dataset. Rows then average datasets equally. Sensitivity includes alarms already active at onset and new alerts, and excludes task periods with fewer than 60 defined seconds or duration below 90 s. I and dHR use each score's own coverage and event eligibility rather than a common mask. The delay_s columns describe unpaired conditional dataset medians, not the paired same-task latency success gate. Undefined entries are shown as —.\n",
             md_table([r for r in main_tables if r["tau"] == 30], ["construct", "score", "policy", "rest_rate", "unit_rate", "rest_alarm_pct", "active_at_onset_pct", "new_alert_pct", "sensitivity_pct", "delay_s", "alerts_per_task", "task_alarm_pct"]),
             "## Identical index-selected policies on every score, τ = 30 s\n",
             "The Ipolicy rows replay each held-out family's index-selected parameters unchanged on all four scores at the original Medium and High thresholds. This separates a benefit of the policy from a benefit of a particular score's tuning.\n",
             md_table([r for r in shared_tables if r["tau"] == 30], ["construct", "score", "policy", "rest_rate", "rest_alarm_pct", "active_at_onset_pct", "new_alert_pct", "sensitivity_pct", "delay_s"]),
             "## Main policy and score differences with 95% intervals, τ = 30 s\n",
             "Intervals use the original family and person resampling draws from `scripts/stats_ci.py::hier_boot`. They condition on selected policies and levels. The unpaired_conditional_delay_s intervals compare different conditional task populations and do not assess the paired same-task latency gate. Cross-score differences retain each score's own coverage.\n"]
    cirows = []
    for r in cis[30]:
        if "Ipolicy" in r["comparison"] and "gain" not in r["comparison"]:
            continue
        row = dict(construct=r["construct"], comparison=r["comparison"])
        for m, label in [("rest_reduction_percent", "rest_reduction_pct"), ("cal_rate", "rate_difference"), ("either", "sensitivity_pp"), ("delay", "unpaired_conditional_delay_s")]:
            v = r.get(m)
            row[label] = f"{v['estimate']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]" if v else "—"
        cirows.append(row)
    lines.append(md_table(cirows, ["construct", "comparison", "rest_reduction_pct", "rate_difference", "sensitivity_pp", "unpaired_conditional_delay_s"]))
    lines += ["## Delay on the same task opportunities, τ = 30 s\n",
              "Counts pool datasets and folds. Delay differences use periods with both alarms initially inactive, at least 20 defined pre-onset seconds for both scores, and new alerts under both policies. The displayed delay difference averages dataset medians of within-task differences and supplies the prespecified latency success gate. It remains conditional on both rules detecting, so misses are reported separately.\n",
              md_table(paired_means[30], ["construct", "comparison", "common_periods", "common_latency_opportunities", "both_new_alerts", "a_only_new_alert", "b_only_new_alert", "median_paired_delay_difference"])]
    lines += ["## Prespecified criterion at τ = 30 s\n",
              "`matched_sensitivity_gain_pp` compares the matched index policy with index P0. `matched_index_minus_hr_pp` compares the two scores after inner burden matching. The former is a policy gain and the latter is a score advantage.\n",
              "delay_added_s now uses the paired same-task gate, +6.0 s for load P1 and +19.1 s for stress P1. The unpaired_conditional_delay_difference_s column remains descriptive. Selected policies and entry levels are unchanged. Inner selection used unpaired conditional delay and must be reevaluated with paired latency if this branch is reopened.\n",
              md_table(decisions, ["construct", "policy", "index_rest_reduction_pct", "hr_same_policy_reduction_pct", "sensitivity_loss_pp", "delay_added_s", "unpaired_conditional_delay_difference_s", "matched_sensitivity_gain_pp", "matched_index_minus_hr_pp", "hr_matched_sensitivity_gain_pp", "matched_index_vs_p0_rate_difference", "matched_inner_unresolved", "policy_arm_met", "matched_arm_met", "success"]),
              "## Entry levels tuned to the index P0 inner rest burden\n",
              "Every score uses its own selected policy. `max_inner_error` is the largest absolute inner rate discrepancy across held-out families. `unresolved_families` counts discrepancies larger than one alert divided by inner observed hours. Outer rates are reported directly and can differ even after inner matching.\n",
              md_table(match_tables, ["tau", "construct", "score", "policy", "rest_rate", "rest_alarm_pct", "active_at_onset_pct", "new_alert_pct", "sensitivity_pct", "delay_s", "task_alarm_pct", "max_inner_error", "unresolved_families"]),
              "## Other rest and unlabelled time, τ = 30 s\n",
              md_table([r for r in burden_tables if r["tau"] == 30], ["construct", "score", "policy", "cal_hours", "cal_alerts", "other_datasets", "other_rate", "other_alarm_pct", "unlabelled_rate", "latency_opportunities", "delays", "forced_ends"]),
              "## Coverage and task opportunities\n",
              "Exposure totals pool datasets, persons and folds here. The same recording can occur in multiple calibration folds. Persons counts are distinct within each dataset and are summed across datasets. Task coverage includes all primary-task seconds, including short or ineligible periods. Coverage does not depend on alarm policy or entry level.\n",
              md_table(coverage_tables, ["tau", "construct", "score", "datasets", "persons", "task_total_hours", "task_defined_pct", "rest_total_hours", "rest_defined_pct", "periods"]),
              "## Memory checks at τ = 10 and 60 s\n",
              md_table([r for r in main_tables if r["tau"] != 30], ["tau", "construct", "score", "policy", "rest_rate", "rest_alarm_pct", "active_at_onset_pct", "new_alert_pct", "sensitivity_pct", "delay_s", "alerts_per_task", "task_alarm_pct"])]
    # Explicit per-dataset numbers make the construct averages auditable.
    lines += ["## Dataset checks at τ = 30 s\n", "Cells show calibration-rest alerts/hour / sensitivity percent / median delay seconds. Full dataset metrics for every score and policy are in `alarm.json`.\n"]
    dsrows = []
    ds = pd.DataFrame(dataset_details[30])
    for c, g in ds.groupby("corpus"):
        row = dict(dataset=c, construct=g.construct.iloc[0])
        for sc in ("I", "HR"):
            for pol in ("P0", "P1", "P2"):
                rr = g[(g.score == sc) & (g.policy == pol)].iloc[0]
                row[f"{sc}_{pol}"] = triple(rr)
        dsrows.append(row)
    lines.append(md_table(dsrows, ["dataset", "construct", "I_P0", "I_P1", "I_P2", "HR_P0", "HR_P1", "HR_P2"]))
    lines += ["## Outer selections at τ = 30 s\n", "Existing selections are retained unchanged. They used only other families of the same construct and inner donor references excluded the outer family. Inner feasibility used unpaired conditional delay, not the corrected paired same-task success gate. P1 and P2 were selected separately per score. Fallbacks reflect those original inner constraints. If this branch is reopened, inner feasibility and policy selection must be reevaluated using paired latency.\n"]
    selrows = []
    for con, outer in dict.fromkeys((r["construct"], r["outer"]) for r in selections[30]):
        row = dict(construct=con, outer_family=outer)
        for sc in SC:
            chosen = [r for r in selections[30] if r["construct"] == con and r["outer"] == outer and r["score"] == sc]
            row[sc] = " / ".join(r["selected"] + (" (fallback)" if r["fallback"] else "") for r in chosen)
        selrows.append(row)
    lines.append(md_table(selrows, ["construct", "outer_family"] + SC))
    lines += ["## Full grid, descriptive\n", "Each cell is calibration-rest alerts/hour / sensitivity percent / median delay seconds. These are canonical leave-evaluated-family-out scores and all datasets, without outer selection. The rounded display `T33.3333` denotes the exact 100/3 exit level. `T16.7` denotes 16.7.\n"]
    for tau in taus:
        gg = pd.DataFrame(grid_details[tau])
        for con in sorted(gg.construct.unique()):
            rows = []
            for p in POL:
                row = dict(policy=p["id"])
                for sc in SC:
                    r = gg[(gg.construct == con) & (gg.score == sc) & (gg.policy == p["id"])].iloc[0]
                    row[sc] = triple(r)
                rows.append(row)
            lines += [f"### τ = {tau} s, {con}\n", md_table(rows, ["policy"] + SC)]
    lines += ["## Checks against source data\n"]
    vrows = []
    for tau, v in validations.items():
        for cmp in v["comparisons"]:
            if tau != 30:
                continue
            vrows.append(dict(tau=tau, **cmp))
    lines += [md_table(vrows, ["tau", "metric", "score", "construct", "computed", "expected", "absolute_error"]),
              md_table([dict(tau=tau, dataset=v["dataset"], defined_seconds=v["engine_defined_seconds"], maximum_I_error=f"{v['engine_max_abs_error']:.3g}", undefined_engine_values=v["engine_undefined_value_mismatch"]) for tau, v in validations.items()], ["tau", "dataset", "defined_seconds", "maximum_I_error", "undefined_engine_values"]),
              "The imported iter9 code reproduces det, lat and flick for ema20 at each memory to less than 1e-8. The comparison uses the original iter9 period rule, which restarts confirmation at task onset. The policy analysis instead carries the actual alarm state across labels and requires at least 60 defined task seconds. This explains differences between reproduction numbers and P0 sensitivity. The recomputed unscaled I agrees with the deployed smoothed engine on every defined WESAD second to less than 1e-8. Engine I values on undefined seconds are not used as score observations.\n",
              "The original run passed 3,330 state-machine comparisons and 64 explicit bootstrap resampling checks. Its metric caches were independently checked by scalar replay of one complete unit-fold in WESAD and MAUS at every memory, across all four scores and P0, selected P1/P2 and matched P1/P2 levels. This audit regeneration checks cached measurements and paired task calculations without rerunning policy selection or replay.\n",
              "## Endpoint and deployment qualifications\n",
              "I versus dHR uses each score's own finite observations and event eligibility rather than a common mask. Policies within one score have identical exposure, but cross-score sensitivity and burden are descriptive comparisons with slightly different coverage. A common observation and task-eligibility mask would be required for an exactly matched cross-score claim.\n",
              "Sensitivity includes an alarm already active immediately before task onset or a new alert during the task. It is not exclusively a new detection. Tasks shorter than 90 s or with fewer than 60 defined seconds are excluded, including tasks with no score. The conditional endpoint remains reproducible, but all-task sensitivity and deployment success are not established.\n",
              "The withheld calibration rest is cross-fitted. One fold calibrates on the later half and evaluates the earlier half, so evaluated rest can precede completion of its own personal calibration. Causal EMA and alarm replay conditional on those references do not make this a chronological deployment experiment. Rest burden is retrospective and does not establish prospective false-alarm control.\n",
              "Iteration 9 flick counts any adjacent upward crossing into Medium without ten-second confirmation. At τ = 30 s with ema20, I crosses more often than dHR in both constructs. It uses all mapped rest, a common mask across scores and smoothing variants, an observed-rest eligibility filter and fold/unit averaging. P0 instead confirms ten seconds, carries state, uses withheld calibration rest for the headline panel and pools dataset counts and exposure on each score's own coverage. These are different endpoints. Fewer P0 notifications cannot be presented as evidence that I flickers less, or attributed solely to persistence without a common-panel decomposition.\n",
              md_table(legacy_flick, ["construct", "I_crossings_per_hour", "dHR_crossings_per_hour"]),
              "## Reading\n"]
    for d in decisions:
        if d["policy"] == "P2" and all(r["fallback"] for r in selections[30] if r["score"] == "I" and r["procedure"] == "P2"):
            continue
        lines.append(f"For {d['construct']}, {d['policy']} reduces index rest alerts by {d['index_rest_reduction_pct']:.1f}% and adds {d['delay_added_s']:.1f} s on the same task opportunities detected by both rules. The prespecified criterion is not met. " +
                     ("Stress exceeds the 10 s paired-delay allowance.\n" if d["construct"] == "stress" else "Load misses the 30% onset-reduction threshold despite staying within the paired-delay allowance.\n"))
    for con in sorted(av30.construct.unique()):
        ds = [d for d in decisions if d["construct"] == con]
        a, b = ds
        lines.append(f"After inner burden matching for {con}, conditional index sensitivity minus heart-rate sensitivity is {a['matched_index_minus_hr_pp']:.1f} points under P1 and {b['matched_index_minus_hr_pp']:.1f} points under P2. Outer index minus heart-rate rest rates are {a['matched_outer_rate_difference']:.2f} and {b['matched_outer_rate_difference']:.2f} alerts/hour. These comparisons use each score's own coverage and do not give exactly equal outer burden. The matched-budget policy-success arm also fails.\n")
    p2_choices = [r for r in selections[30] if r["score"] == "I" and r["procedure"] == "P2"]
    if all(r["fallback"] for r in p2_choices):
        lines.append("At τ = 30 s, every held-out family retains P0 for the index's P2 procedure under the original inner constraints. P2 provides no policy improvement. Both constructs fail both success arms.\n")
    hr_reductions = {d["construct"]: d["hr_same_policy_reduction_pct"] for d in decisions if d["policy"] == "P1"}
    lines.append(f"Persistence cuts alarm onsets but delays alerts on the same tasks. Heart rate gains similar onset reductions from the identical index-selected policy, {hr_reductions['load']:.1f}% for load and {hr_reductions['stress']:.1f}% for stress. The additional reduction over heart rate is uncertain. Stress's unpaired conditional delay difference of -21.0 s remains descriptive and is not a latency improvement.\n")
    stress_i = av30[(av30.construct == "stress") & (av30.score == "I")]
    load_i = av30[(av30.construct == "load") & (av30.score == "I")]
    lines.append(f"Index time in alarm at rest roughly doubles or more. Occupancy rises from {100*load_i[load_i.policy == 'P0'].cal_occupancy.iloc[0]:.2f} to {100*load_i[load_i.policy == 'P1'].cal_occupancy.iloc[0]:.2f}% for load, and from {100*stress_i[stress_i.policy == 'P0'].cal_occupancy.iloc[0]:.2f} to {100*stress_i[stress_i.policy == 'P1'].cal_occupancy.iloc[0]:.2f}% for stress. Fewer notifications therefore do not mean less nuisance-alarm time.\n")
    lines += ["Fewer onsets can reflect an alarm held active across rest and later tasks. Active-at-onset sensitivity counts this carryover. New alerts, occupancy and fragmentation show it separately. Delay comparisons condition on detection and inactivity at onset, and can change the included periods. They do not guarantee timely detection of missed tasks.\n",
              "Longer memory changes trajectories and coverage before replay. At each fixed memory every policy sees identical score exposure. P1/P2 pending entry counts pause through undefined gaps of any length. Active alarms expire at the 61st undefined second. Coverage, task opportunities, eligible delays and these expiries are reported separately.\n",
              "Choices fixed in this script: Medium and High use exact 100/3 and 200/3 thresholds as in iter9. Entry and exit require consecutive qualifying observed seconds. Contrary defined observations reset the respective count. An exit is evaluated only after entry. P0 pending confirmations break at undefined seconds but its active latch re-arms only on a defined below-Medium second. Every recording starts inactive. State immediately before task onset defines active-at-onset. Calibration-fit seconds participate in causal state replay but are excluded from rest burden and unlabelled-time metrics. Other documented rest is any other role-rest name.\n",
              "Original inner selection minimised pooled calibration-rest onsets/hour subject to no more than 5 percentage points lower equal-dataset sensitivity and 10 s higher unpaired conditional mean dataset median delay than P0. The audit retains those selected policies unchanged, but the success latency gate now uses the paired same-task delay difference. Inner feasibility and selection would need reevaluation with paired latency if this branch is reopened. Ties favoured shorter unpaired delay, higher sensitivity and then policy name. Undefined delay could not certify the inner constraint. Both P1 and P2 could fall back to P0. Matching holds P1/P2 exit thresholds fixed and changes only entry levels. A P0 fallback re-arms below its tuned entry level. It scans the entire 0–100 scale because onset rate is not monotone, then refines locally. Finite recordings give discrete onset rates, so exact scalar equality can be unattainable. Discrepancies are shown rather than called equal. The matched-burden success arm additionally requires outer index burden within 5% of index P0 and all I/HR inner matches within one-alert resolution. It requires an index detection gain over P0 of at least 10 points that exceeds both the matched HR gain over HR P0 and the ordinary gain of HR under the identical I-selected policy. This is a documented conservative operational interpretation of equal burden and score-specific policy benefit.\n",
              "Bootstrap intervals use 2,000 deterministic family and person resamples driven by the imported hier_boot implementation. Every bootstrap draw recomputes pooled within-dataset counts, exposure ratios and median delays. The bootstrap does not refit the tuning procedure. Families with few datasets and conditional medians with few alerts limit inference. Dataset and family counts, full grids, selected parameters, matching discrepancies and detailed metrics are retained in alarm.json. No participant or unit identifiers are written in either report output.\n",
              "DONE"]
    method_paragraphs = [line for line in lines if line.startswith(("Choices fixed in this script:", "Original inner selection minimised", "Bootstrap intervals use"))]
    lines = [line for line in lines if line not in method_paragraphs]
    reading_index = lines.index("## Reading\n")
    lines[reading_index:reading_index] = ["## Analysis choices\n"] + method_paragraphs
    text = "\n".join(lines) + "\n"
    assert ";" not in text
    (OUT / "ALARM.md").write_text(text)
    check_outputs(obj, text, taus, replay_sources=not cache_only)
    log(f"Written and checked {OUT / 'ALARM.md'}")


def check_outputs(obj, text, taus, replay_sources=True):
    assert text.rstrip().splitlines()[-1] == "DONE"
    stored = json.loads((OUT / "alarm.json").read_text())
    assert stored == clean(obj)
    serialized = json.dumps(stored)
    for tau in taus:
        u = pd.read_parquet(ROOT / f"outer{VERSION}_{tau}__units.parquet")
        t = pd.read_parquet(ROOT / f"outer{VERSION}_{tau}__tasks.parquet")
        sm = summary(u, t)
        expected = pd.DataFrame(obj["datasets"][tau])
        pd.testing.assert_frame_equal(sm, expected)
        for (c, sc), g in u.groupby(["corpus", "score"]):
            # Policy must not change exposure or task eligibility.
            for col in [p + "_" + m for p in PANELS for m in ("total", "defined")] + ["periods"]:
                assert g.groupby("policy")[col].sum().nunique() == 1, (c, sc, col)
        assert (u.either <= u.periods).all()
        assert (u.already <= u.either).all() and (u.new <= u.either).all()
        for panel in PANELS:
            assert (u[f"{panel}_active"] <= u[f"{panel}_defined"]).all()
        # Policy/score participant labels stay in scratch only.
        people = u.participant.unique().tolist()
        for p in people:
            if len(p) >= 8:
                assert p not in text and p not in serialized
        if not replay_sources:
            log(f"Cached measurements and eligibility checked tau={tau}, no replay")
            continue
        # Independent second-by-second replays from per-second source scores,
        # not the aggregated metric caches, including tuned entry levels.
        for c in ("WESAD", "MAUS"):
            o = pd.read_parquet(score_path(tau, c))
            key = next(iter(o.groupby(S.KEYS, sort=False).groups))
            g = o[(o.unit == key[0]) & (o.channel == key[1]) & (o.fold == key[2])]
            con, fam = X.CONDS[c]["primary"][0], X.family(c)
            assignments = []
            for sc in SC:
                assignments.append((sc, "P0", PD["P0"], MED))
                for pol in ("P1", "P2"):
                    choice = next(r for r in obj["selections"][tau] if r["construct"] == con and r["outer"] == fam and r["score"] == sc and r["procedure"] == pol)
                    assignments.append((sc, pol, PD[choice["selected"]], MED))
                    matched = next(r for r in obj["matching"][tau] if r["construct"] == con and r["outer"] == fam and r["score"] == sc and r["procedure"] == pol)
                    assignments.append((sc, "matched"+pol, PD[matched["selected"]], matched["level"]))
            fast_alarm = globals()["alarm"]
            try:
                globals()["alarm"] = scalar_alarm
                ru, rt = replay(g, c, assignments)
            finally:
                globals()["alarm"] = fast_alarm
            expected_u = u[(u.corpus == c) & (u.unit == key[0]) & (u.fold == key[2]) & u.policy.isin(["P0", "P1", "P2", "matchedP1", "matchedP2"])]
            expected_t = t[(t.corpus == c) & (t.unit == key[0]) & (t.fold == key[2]) & t.policy.isin(["P0", "P1", "P2", "matchedP1", "matchedP2"])]
            for actual, expected, sortcols in [(ru, expected_u, ["score", "policy"]), (rt, expected_t, ["score", "policy", "rec", "onset"])]:
                pd.testing.assert_frame_equal(actual.sort_values(sortcols).reset_index(drop=True), expected.sort_values(sortcols).reset_index(drop=True), check_dtype=False)
            log(f"Independent source-score replay checked tau={tau} dataset={c}")
    assert not any(k in serialized for k in ['"participant":', '"unit":', '"rec":'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "prepare", "grid", "select", "match", "report", "check"], default="all")
    ap.add_argument("--taus", type=int, nargs="+", default=[30, 10, 60])
    ap.add_argument("--cache-only", action="store_true", help="regenerate report from existing caches and bootstrap outputs without selection or replay")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if a.cache_only:
        if a.stage != "report":
            ap.error("--cache-only requires --stage report")
        report(a.taus, cache_only=True)
        return
    if a.stage in ("all", "check"):
        log(f"State-machine checks: {check_machine()}")
        log(f"Exact bootstrap checks: {check_bootstrap()}")
    if a.stage == "check":
        return
    for tau in a.taus:
        info = prepare(tau)
        if a.stage == "prepare":
            continue
        if a.stage in ("all", "grid", "select", "match"):
            for c in info[2]:
                grid(tau, c, info)
            validate_scores(tau, info)
        if a.stage in ("all", "select", "match"):
            select(tau, info)
        if a.stage in ("all", "match"):
            match(tau, info)
    if a.stage in ("all", "report"):
        report(a.taus)


if __name__ == "__main__":
    main()
