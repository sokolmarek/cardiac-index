"""Iteration 7 (corrected after review): task trajectories, persistence, habituation, recovery after stress and the
stability of a person's reactivity.

All scores are rest-centred within their fold (score minus the mean of the same unit's held-out calibration half,
iter7_common.rest_centre), so unsigned scores (index, ‖ΔHRV‖₄) and signed ones (ΔHR) share a resting null of 0.
Windows are attached to the labelled span that fully contains them. Intervals: persons resampled within datasets
(datasets fixed), datasets weighted equally.

1. Trajectory on a fixed cohort: task blocks of at least 5 min with every 15-s bin present, 30 s to 5 min.
2. Habituation: prespecified early (windows ending 30-90 s after onset) vs late (240-300 s) contrast on that cohort;
   retention = late / early.
3. Persistence: first block per person; mean of the first minute vs mean of the windows that start after the first
   minute (disjoint); within-dataset Spearman. Descriptive: each score predicts itself.
4. Recovery after acute stress: windows of recovery spans starting within 2 min of a stress span's end, by time since
   the end, as a fraction of the last minute of stress (windows entirely inside it); fixed cohort for the first
   3 min. Drift control: ADABase's early resting baseline, 80-90 min before the calibration rest.
5. Reactivity as a trait: (a) within session, first block vs the later blocks with the two responses taken from the
   two different cross-fitting folds (independent reference halves; a shared-reference error then biases the
   correlation downwards) and, for comparison, from the same fold; (b) across sessions (persons with two or more
   units, each with its own baseline).
6. Resting baseline -> reactivity: descriptors from the first calibration half (fold 0), response from the other
   fold's model (reference = second half), leave-one-dataset-out ridge with training-only standardisation.

    python scripts/iter7_traj.py --window 30
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402

SC = ["I", "K", "D", "S", "H_HR", "H_absHR", "H_dep4"]
MAIN = ["I", "H_HR", "H_dep4"]
E = [f"e_{s}" for s in SC]
DESC = ["rest_hr", "rest_sdnn", "rest_rmssd", "rest_cv", "rest_ig_cv", "rest_ar_persistence"]


def spearman_stat(pairs: list[tuple[str, str]]):
    def f(v):
        out = []
        for i in range(0, 2 * len(pairs), 2):
            a, b = v[:, i], v[:, i + 1]
            ok = np.isfinite(a) & np.isfinite(b)
            out.append(stats.spearmanr(a[ok], b[ok])[0] if ok.sum() >= 8 else np.nan)
        return np.array(out)
    return f


def trajectory(t: pd.DataFrame, W: int, res: dict):
    t = t.assign(t_end=t.t_on + W, dur=t.span_t1 - t.span_t0)
    t = t[(t.dur >= 300) & (t.t_end <= 300 + 1e-6)]
    t["bin"] = (np.ceil((t.t_end - 1e-6) / 15) * 15).astype(int)
    b = t.groupby(["corpus", "participant", "unit", "span_id", "bin", "construct"])[E].mean().reset_index()
    need = set(range(W, 301, 15))
    full = b.dropna(subset=["e_I", "e_H_HR"]).groupby("span_id").bin.agg(lambda v: need <= set(v))
    b = b[b.span_id.isin(full[full].index)]
    out = {}
    for con, g in b.groupby("construct"):
        ok = g.groupby("corpus").unit.nunique()
        g = g[g.corpus.isin(ok[ok >= 5].index)]
        rows = []
        for bn, gb in g.groupby("bin"):
            cb = C.corpus_boot(gb, [f"e_{s}" for s in SC], B=300)
            rows.append({"bin": bn, **{s: cb.loc[f"e_{s}", "est"] for s in SC},
                         **{f"{s}_lo": cb.loc[f"e_{s}", "lo"] for s in MAIN},
                         **{f"{s}_hi": cb.loc[f"e_{s}", "hi"] for s in MAIN}})
        tab = pd.DataFrame(rows)
        n = {"corpora": int(g.corpus.nunique()), "persons": int(g.participant.nunique()), "blocks": int(g.span_id.nunique())}
        print(f"\n== 1. trajectory, {con}: fixed cohort {n} (rest-centred, rest units)")
        print(tab[tab.bin.isin([30, 45, 60, 90, 120, 180, 240, 300])].round(2).to_string(index=False))
        # 2. habituation: early 30-90 s vs late 240-300 s
        g = g.assign(phase=np.where(g.bin <= 90, "early", np.where(g.bin >= 240, "late", "mid")))
        per = g[g.phase != "mid"].groupby(["corpus", "participant", "unit", "phase"])[[f"e_{s}" for s in SC]].mean()
        per = per.unstack("phase")
        per.columns = [f"{a}|{b}" for a, b in per.columns]
        per = per.reset_index()
        cols = [f"e_{s}|{ph}" for s in SC for ph in ("early", "late")]
        _, pt, dr = C.corpus_boot(per, cols, B=1000, draws=True)
        hab = {}
        for j, s in enumerate(SC):
            e_, l_ = 2 * j, 2 * j + 1
            ratio = dr[:, l_] / dr[:, e_]
            hab[s] = {"early": float(pt[e_]), "late": float(pt[l_]), "retention": float(pt[l_] / pt[e_]),
                      "lo": float(np.nanquantile(ratio, 0.025)), "hi": float(np.nanquantile(ratio, 0.975))}
        iI = SC.index("I")
        for ref in ("H_HR", "H_dep4"):
            k = SC.index(ref)
            dd = dr[:, 2 * iI + 1] / dr[:, 2 * iI] - dr[:, 2 * k + 1] / dr[:, 2 * k]
            hab[f"I-{ref}"] = {"retention": hab["I"]["retention"] - hab[ref]["retention"],
                               "lo": float(np.nanquantile(dd, 0.025)), "hi": float(np.nanquantile(dd, 0.975))}
        print(f"-- 2. habituation, {con}: late (240-300 s) / early (30-90 s) of the rest-centred response")
        print(pd.DataFrame(hab).T.round(2).to_string())
        out[con] = {"cohort": n, "trajectory": tab.to_dict("records"), "habituation": hab}
    res["trajectory"] = out


def persistence(t: pd.DataFrame, W: int, res: dict):
    t = t.assign(t_end=t.t_on + W)
    first = t.sort_values(["rec", "span_t0"]).groupby("unit").span_id.first()
    t = t[t.span_id.isin(first.to_numpy())]
    u1 = t.groupby("participant").unit.first()
    t = t[t.unit.isin(u1.to_numpy())]
    early = t[t.t_end <= 60].groupby(["corpus", "participant", "construct"])[E].mean()
    later = t[t.t_on >= 60].groupby(["corpus", "participant", "construct"])[E].mean()
    j = early.join(later, lsuffix="|early", rsuffix="|later", how="inner").reset_index()
    out = {}
    for con, g in j.groupby("construct"):
        n = g.groupby("corpus").size()
        g = g[g.corpus.isin(n[n >= 8].index)]
        cols = [c for s in MAIN for c in (f"e_{s}|early", f"e_{s}|later")]
        cb = C.corpus_boot(g, cols, B=1000, stat=spearman_stat([(s, s) for s in MAIN]))
        cb.index = MAIN
        out[con] = {"corpora": int(g.corpus.nunique()), "persons": int(len(g)), **cb.to_dict("index")}
        print(f"\n== 3. persistence, {con}: first minute vs rest of the first block ({out[con]['persons']} persons, "
              f"{out[con]['corpora']} datasets; Spearman, mean over datasets)")
        print(cb.round(2).to_string())
    res["persistence"] = out


def recovery(w: pd.DataFrame, sp: pd.DataFrame, W: int, res: dict):
    rows = []
    corp = ["WESAD", "Stress-Predict", "VitaStress", "WDDFIS"]
    ww = C.fold_mean(w[w.corpus.isin(corp) & (w.role == "cond")], E)
    ww["t1"] = ww.t0 + W
    for c in corp:
        s = sp[sp.corpus == c]
        for (unit, rec), g in s.groupby(["unit", "rec"]):
            st = g[(g.role == "cond") & (g.construct == "stress")]
            rc = g[(g.role == "cond") & (g.construct == "recovery")]
            x = ww[(ww.corpus == c) & (ww.unit == unit) & (ww.rec == rec)]
            if x.empty:
                continue
            for r in rc.itertuples():
                prev = st[(st.span_t1 <= r.span_t0 + 1) & (st.span_t1 >= r.span_t0 - 120)]
                if prev.empty:
                    continue
                p = prev.sort_values("span_t1").iloc[-1]
                last = x[(x.construct == "stress") & (x.t0 >= p.span_t1 - 60 - 1) & (x.t1 <= p.span_t1 + 1)]
                rw = x[(x.name == r.name) & (x.t0 >= r.span_t0 - 1) & (x.t1 <= r.span_t1 + 1)]
                if last.empty or rw.empty:
                    continue
                base = {"corpus": c, "unit": unit, "participant": str(x.participant.iloc[0]), "event": f"{rec}|{p.span_t1}"}
                rows.append({**base, "bin": 0, **last[E].mean().to_dict()})
                tb = np.ceil((rw.t1 - p.span_t1) / 60.0) * 60
                for bn, gb in rw.assign(bin=tb).groupby("bin"):
                    if bn <= 600:
                        rows.append({**base, "bin": int(bn), **gb[E].mean().to_dict()})
    rv = pd.DataFrame(rows).groupby(["corpus", "participant", "unit", "event", "bin"])[E].mean().reset_index()
    wide = rv.pivot_table(index=["corpus", "participant", "unit", "event"], columns="bin", values=E)
    cohort = wide[[("e_I", 0), ("e_I", 60), ("e_I", 120), ("e_I", 180)]].notna().all(axis=1)
    cnt = rv.groupby("bin").agg(persons=("participant", "nunique"), corpora=("corpus", "nunique"))
    print(f"\n== 4. recovery after stress: persons per bin\n{cnt.T.to_string()}")
    out = {"counts": cnt.reset_index().to_dict("records")}
    for label, sel in (("fixed_cohort_0_180s", cohort), ("all", pd.Series(True, index=wide.index))):
        sub = rv.set_index(["corpus", "participant", "unit", "event"]).loc[sel[sel].index].reset_index()
        bins = [0, 60, 120, 180] if label.startswith("fixed") else sorted(sub.bin.unique())
        per = sub[sub.bin.isin(bins)].pivot_table(index=["corpus", "participant", "unit", "event"], columns="bin",
                                                  values=[f"e_{s}" for s in SC])
        per.columns = [f"{a}|{b}" for a, b in per.columns]
        per = per.reset_index()
        cols = [f"e_{s}|{b}" for s in SC for b in bins]
        _, pt, dr = C.corpus_boot(per, cols, B=1000, draws=True)
        tab = {}
        for j, s in enumerate(SC):
            i0 = cols.index(f"e_{s}|0")
            for b in bins[1:]:
                k = cols.index(f"e_{s}|{b}")
                fr = dr[:, k] / dr[:, i0]
                tab[(s, b)] = {"level": float(pt[k]), "last_stress": float(pt[i0]), "fraction": float(pt[k] / pt[i0]),
                               "lo": float(np.nanquantile(fr, 0.025)), "hi": float(np.nanquantile(fr, 0.975))}
        t = pd.DataFrame(tab).T
        print(f"-- {label}: {per.participant.nunique()} persons, {per.corpus.nunique()} datasets; fraction of the "
              f"last-minute stress response remaining (rest-centred)")
        print(t.loc[MAIN + ["D", "S"]].round(2).to_string())
        out[label] = {f"{s}|{b}": v for (s, b), v in tab.items()}
    # drift control: ADABase resting baseline 80-90 min before the calibration rest
    a = C.fold_mean(w[(w.corpus == "ADABASE") & (w.role == "rest") & (w.name == "k-drive/baseline/1")], E)
    cb = C.corpus_boot(a, E, B=1000)
    print("-- drift control: ADABase early rest (80-90 min before calibration), rest-centred level")
    print(cb.round(2).to_string())
    out["drift_adabase_early_rest"] = cb.to_dict("index")
    res["recovery"] = out


def trait(w: pd.DataFrame, t_f: pd.DataFrame, res: dict):
    out = {}
    # (a) within session: first block vs later blocks, responses from different folds vs the same fold
    first = t_f.sort_values(["rec", "span_t0"]).groupby("unit").span_id.first()
    t_f = t_f.assign(is_first=t_f.span_id.isin(first.to_numpy()))
    m = t_f.groupby(["corpus", "participant", "unit", "construct", "fold", "is_first"])[E].mean()
    m = m.unstack(["fold", "is_first"])
    rows = []
    for (c, p, u, con), r in m.iterrows():
        row = {"corpus": c, "participant": p, "unit": u, "construct": con}
        for s in MAIN:
            row[f"{s}|A0"] = r.get((f"e_{s}", 0, True), np.nan)
            row[f"{s}|B1"] = r.get((f"e_{s}", 1, False), np.nan)
            row[f"{s}|B0"] = r.get((f"e_{s}", 0, False), np.nan)
        rows.append(row)
    d = pd.DataFrame(rows)
    d = d[d.unit.isin(d.groupby("participant").unit.first().to_numpy())]
    ta = {}
    for con, g in d.groupby("construct"):
        n = g.dropna(subset=["I|A0", "I|B1"]).groupby("corpus").size()
        g = g[g.corpus.isin(n[n >= 8].index)]
        for lab, suf in (("cross_fold", "B1"), ("same_fold", "B0")):
            cols = [c for s in MAIN for c in (f"{s}|A0", f"{s}|{suf}")]
            cb = C.corpus_boot(g, cols, B=1000, stat=spearman_stat([(s, s) for s in MAIN]))
            cb.index = MAIN
            ta[(con, lab)] = cb
        print(f"\n== 5a. within session, first block vs later blocks, {con} ({g.corpus.nunique()} datasets, "
              f"{g.participant.nunique()} persons): Spearman, different folds | same fold")
        print(pd.concat({k[1]: v for k, v in ta.items() if k[0] == con}, axis=1).round(2).to_string())
    out["within_session"] = {f"{k[0]}|{k[1]}": v.to_dict("index") for k, v in ta.items()}
    # (b) across sessions: persons with >= 2 units, each unit with its own baseline
    pm = C.fold_mean(C.primary(w), E).groupby(["corpus", "participant", "unit", "construct"])[E].mean().reset_index()
    rows = []
    for (c, p, con), g in pm.groupby(["corpus", "participant", "construct"]):
        if len(g) >= 2:
            g = g.sort_values("unit")
            rows.append({"corpus": c, "participant": p, "construct": con,
                         **{f"{s}|1": g[f"e_{s}"].iloc[0] for s in MAIN},
                         **{f"{s}|2": g[f"e_{s}"].iloc[1:].mean() for s in MAIN}})
    xs = pd.DataFrame(rows)
    tb = []
    for c, g in xs.groupby("corpus"):
        r = {"corpus": c, "persons": len(g)}
        for s in MAIN:
            ok = g[[f"{s}|1", f"{s}|2"]].dropna()
            r[s] = stats.spearmanr(ok.iloc[:, 0], ok.iloc[:, 1])[0] if len(ok) >= 8 else np.nan
        tb.append(r)
    tb = pd.DataFrame(tb)
    print("\n== 5b. across sessions (first session vs the mean of the others), Spearman per dataset")
    print(tb.round(2).to_string(index=False))
    out["across_sessions"] = tb.to_dict("records")
    res["trait"] = out


def baseline_prediction(w: pd.DataFrame, res: dict):
    from sklearn.linear_model import Ridge
    units = pd.read_parquet(C.RUNS / "iter7" / "units.parquet")
    pw = C.primary(w)
    resp = pw[pw.fold == 1].groupby(["corpus", "unit", "construct"])[MAIN].mean().reset_index()   # ref = half B
    d = resp.merge(units, on=["corpus", "unit"]).dropna(subset=DESC)
    d = d[d.unit.isin(d.groupby("participant").unit.first().to_numpy())]
    out = []
    for con, g in d.groupby("construct"):
        for c in g.corpus.unique():
            tr, te = g[g.corpus != c], g[g.corpus == c]
            if len(te) < 10:
                continue
            mu, sd = tr[DESC].mean(), tr[DESC].std()
            r = {"construct": con, "corpus": c, "n": len(te)}
            for s in MAIN:
                ok = tr[s].notna()
                y = (tr.loc[ok, s] - tr.loc[ok, s].mean()) / tr.loc[ok, s].std()
                mdl = Ridge(alpha=10.0).fit((tr.loc[ok, DESC] - mu) / sd, y)
                pr = mdl.predict((te[DESC] - mu) / sd)
                okt = te[s].notna().to_numpy()
                r[s] = stats.spearmanr(pr[okt], te[s].to_numpy()[okt])[0]
                r[f"{s}|rest_hr_only"] = stats.spearmanr(-te.rest_hr[okt], te[s].to_numpy()[okt])[0]
            out.append(r)
    t = pd.DataFrame(out)
    print("\n== 6. resting descriptors (half A) -> task response (model referenced to half B), LODO ridge; "
          "Spearman in the held-out dataset, mean over datasets")
    print(t.groupby("construct")[[c for c in t.columns if c not in ("construct", "corpus", "n")]].mean().round(2)
          .to_string())
    res["baseline_prediction"] = t.to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    a = ap.parse_args()
    W = a.window
    w = C.rest_centre(C.windows(W), SC)
    sp = C.spans()
    t_f = C.attach(C.primary(w), sp, W)                 # fold-specific rows
    t = C.fold_mean(t_f, E)
    res = {"W": W}
    trajectory(t, W, res)
    persistence(t, W, res)
    recovery(w, sp, W, res)
    trait(w, t_f, res)
    baseline_prediction(w, res)
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"traj_W{W}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
