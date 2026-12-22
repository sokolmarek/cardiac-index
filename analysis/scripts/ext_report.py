"""External evaluation: AUROCs, paired differences and resting false alarms (see external/README.md).

    python scripts/ext_report.py thresholds   95th percentile of development rest per score (people and datasets equal)
    python scripts/ext_report.py MIST
    python scripts/ext_report.py AutonomicAging   (needs the package: pip install ..)

J is the extended index I+ of the paper.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from ext_validation import NAMES, ROOT, M

B = 3000
SHOW = ["I", "J", "H_HR", "H_absHR", "H_dep2", "H_dep4"]
AGES = {"18-29": (1, 3), "30-44": (4, 6), "45-59": (7, 9), "60+": (10, 15)}


def auc_units(d: pd.DataFrame, names, pos, neg) -> pd.DataFrame:
    """Per-unit AUROC of pos vs neg windows, folds averaged, one row per unit."""
    q = pd.concat([d[neg].assign(y=0), d[pos].assign(y=1)]).reset_index(drop=True)
    gid = q.groupby(M.KEYS, sort=False).unit.first().reset_index(drop=True)
    r = pd.DataFrame({"unit": gid})
    for n in names:
        r[n] = M.unit_aucs(q, q[n].to_numpy(float)).reindex(range(len(r))).to_numpy()
    r = r.groupby("unit")[list(names)].mean()
    return r.assign(participant=[u.split("/")[0] for u in r.index])


def boot(v: np.ndarray, seed=0) -> np.ndarray:
    """Bootstrap means over people. v: people x scores without missing rows."""
    ix = np.random.default_rng(seed).integers(len(v), size=(B, len(v)))
    return v[ix].mean(axis=1)


def ci(x):
    return [float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def compare(u: pd.DataFrame, names, refs=("I", "J")) -> dict:
    q = u[list(names)].dropna()
    dr = boot(q.to_numpy())
    out = {"people": int(len(q)), "represented": int(len(u)), "auc": {}, "inverted": {}, "diff": {}}
    for k, n in enumerate(names):
        out["auc"][n] = [float(q[n].mean())] + ci(dr[:, k])
        out["inverted"][n] = float((q[n] < .4).mean())
    for a in refs:
        for b in names:
            if a in names and a != b:
                i, j = names.index(a), names.index(b)
                x = (q[a] - q[b]).to_numpy()
                p = stats.wilcoxon(x).pvalue if (x != 0).any() else 1.0
                out["diff"][f"{a}-{b}"] = [float(x.mean())] + ci(dr[:, i] - dr[:, j]) + [float(p)]
    return out


def mist():
    res = {}
    for W in (10, 15, 30, 60, 90, 120):
        d = pd.read_parquet(ROOT / f"MIST_W{W}.parquet")
        fin = np.isfinite(d[NAMES]).all(axis=1)
        d["use"] = fin & (d.role != "calib_fit")
        r = {}
        for con in ("load", "stress"):
            sess = d.unit.str.endswith("control" if con == "load" else "stress")
            g = d[sess]
            task, rest, rec = g.construct == con, g.role == "rest", g.construct == "recovery"
            names = NAMES + ["J"]
            use = g.use & g.J.notna() if W in (30, 60) else g.use
            names = names if W in (30, 60) else NAMES
            u = auc_units(g, names, use & task, use & rest)
            e = compare(u, names)
            e["windows"] = {"task_retained": int((task & (g.fold == 0)).sum()), "task_used": int((use & task & (g.fold == 0)).sum())}
            # elapsed-time control: task against post-task recovery
            if (use & rec).any():
                e["vs_recovery"] = compare(auc_units(g, names, use & task, use & rec), names)
                e["recovery_vs_rest"] = compare(auc_units(g, names, use & rec, use & rest), names)
            # graded response among task windows, and per-level AUROC
            rho = []
            for (un, f), h in g[use & task].groupby(["unit", "fold"]):
                if h.level.nunique() > 2:
                    rho.append(dict(unit=un, **{n: stats.spearmanr(h.level, h[n])[0] for n in names}))
            rho = pd.DataFrame(rho).groupby("unit")[names].mean().dropna()
            dr = boot(rho.to_numpy())
            e["rho_level"] = {n: [float(rho[n].mean())] + ci(dr[:, k]) for k, n in enumerate(names)}
            e["by_level"] = {str(int(l)): {n: float(v) for n, v in
                                           auc_units(g, names, use & task & (g.level == l), use & rest)[names].mean().items()}
                             for l in (1, 2, 3, 4)}
            # development threshold (95th percentile of development rest)
            if W in (30, 60):
                th = json.loads((ROOT / "thresholds.json").read_text())[str(W)]
                e["above_dev95"] = {n: {lab: float((g[use & m][n] >= th[n]).groupby(g[use & m].participant).mean().mean())
                                        for lab, m in (("rest", rest), ("task", task), ("recovery", rec))} for n in SHOW}
            r[con] = e
        res[str(W)] = r
        t = pd.DataFrame({f"{c}{W}": {n: r[c]["auc"][n][0] for n in r[c]["auc"]} for c in r})
        res[str(W)]["table"] = t.round(4).to_dict()
    (ROOT / "MIST.json").write_text(json.dumps(res, indent=1))
    show_mist(res)


def show_mist(res):
    for W in ("30", "60"):
        for con in ("load", "stress"):
            e = res[W][con]
            print(f"\n=== {con} {W} s  people {e['people']}/{e['represented']}  windows {e['windows']}")
            for n in SHOW:
                a, v = e["auc"][n], e.get("vs_recovery", {}).get("auc", {}).get(n, [np.nan] * 3)
                print(f"  {n:8s} AUC {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}] inv {e['inverted'][n]:.3f} "
                      f"rho {e['rho_level'][n][0]:+.3f} vsRec {v[0]:.3f} dev95 rest {e['above_dev95'][n]['rest']:.3f} "
                      f"task {e['above_dev95'][n]['task']:.3f}")
            for k in ("I-H_HR", "I-H_absHR", "I-H_dep4", "J-I", "J-H_HR", "J-H_dep4"):
                x = e["diff"][k]
                print(f"  {k:10s} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}] p={x[3]:.3g}")
    print("\nI by window:", {W: {c: round(res[W][c]["auc"]["I"][0], 3) for c in ("load", "stress")} for W in res})
    print("dHR by window:", {W: {c: round(res[W][c]["auc"]["H_HR"][0], 3) for c in ("load", "stress")} for W in res})


def aging():
    from importlib.resources import files
    from cardiac_index import scoring as sc
    pop = json.loads(files("cardiac_index").joinpath("data/population.json").read_text(encoding="utf-8"))["windows"]
    info = pd.read_csv(ROOT / "AutonomicAging_beats.csv", dtype={"pid": str}).set_index("pid")
    grp = pd.Series(None, index=info.index, dtype=object)
    for k, (lo, hi) in AGES.items():
        grp[(info.age_group >= lo) & (info.age_group <= hi)] = k
    res = {}
    for W in (30, 60):
        d = pd.read_parquet(ROOT / f"AutonomicAging_W{W}.parquet")
        th = json.loads((ROOT / "thresholds.json").read_text())[str(W)]
        q = d[d.role == "rest"].copy()
        sched = np.floor((info.dur - 180 - W) / (W / 2) + 1e-9).clip(lower=-1) + 1
        q["med"] = np.nan
        ok = np.isfinite(q[NAMES]).all(axis=1) & q.J.notna()
        q = q[ok]
        s = sc.score_index(q.I.to_numpy(float), pop[str(W)])
        q["Medium_or_High"] = (s >= 100 / 3 - 1e-9).astype(float)
        q["High"] = (s >= 200 / 3 - 1e-9).astype(float)
        cols = ["Medium_or_High", "High"]
        for n in SHOW:
            q["x_" + n] = (q[n] >= th[n]).astype(float)
            cols.append("x_" + n)
        p = q.groupby("participant")[cols].mean()
        p["kept"] = (q.groupby("participant").size() / sched.reindex(p.index)).clip(upper=1)
        lost = info.index.difference(p.index)
        r = {"people": int(len(p)), "unscored_people": int(len(lost)), "recordings": int(len(info))}
        dr = boot(p[cols].to_numpy())
        r["all"] = {c: [float(p[c].mean())] + ci(dr[:, k]) for k, c in enumerate(cols)}
        kept = p.kept.reindex(info.index).fillna(0)
        r["kept_all"] = float(kept.mean())
        r["age"] = {}
        for g in AGES:
            h = p[grp.reindex(p.index) == g]
            dd = boot(h[cols].to_numpy())
            r["age"][g] = {"people": int(len(h)), "recordings": int((grp == g).sum()), "kept": float(kept[grp == g].mean()),
                           **{c: [float(h[c].mean())] + ci(dd[:, k]) for k, c in enumerate(cols)}}
        r["sex"] = {str(int(v)): {"people": int((info.sex.reindex(p.index) == v).sum()),
                                  **{c: float(p[c][info.sex.reindex(p.index) == v].mean()) for c in cols}} for v in (0.0, 1.0)}
        a = info.age_group.reindex(p.index)
        r["spearman_age"] = {c: [float(x) for x in stats.spearmanr(a[a.notna()], p[c][a.notna()])] for c in cols}
        res[str(W)] = r
        print(f"\n=== rest {W} s: people {r['people']} (unscored {r['unscored_people']}), windows kept {r['kept_all']:.3f}")
        t = pd.DataFrame({"all": {c: r["all"][c][0] for c in cols}} | {g: {c: r["age"][g][c][0] for c in cols} for g in AGES})
        t.loc["kept"] = [r["kept_all"]] + [r["age"][g]["kept"] for g in AGES]
        t.loc["people"] = [r["people"]] + [r["age"][g]["people"] for g in AGES]
        print(t.round(4).to_string())
        print("spearman with age bin", {c: round(v[0], 3) for c, v in r["spearman_age"].items()})
    (ROOT / "AutonomicAging.json").write_text(json.dumps(res, indent=1))


def thresholds():
    """Weighted 95th percentile of development held-out rest: datasets equal, people equal, windows equal."""
    out = {}
    for W in (30, 60):
        d = pd.read_parquet(ROOT / f"development_W{W}.parquet")
        g = d[d.role == "rest"]
        w = 1 / (g.groupby(["corpus", "participant"]).role.transform("size") * g.groupby("corpus").participant.transform("nunique"))
        out[W] = {}
        for n in SHOW:
            v = g[n].to_numpy(float)
            o = np.argsort(v)
            out[W][n] = float(v[o][np.searchsorted(np.cumsum(w.to_numpy()[o]) / w.sum(), .95)])
    (ROOT / "thresholds.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    {"thresholds": thresholds, "MIST": mist, "AutonomicAging": aging}[sys.argv[1]]()
