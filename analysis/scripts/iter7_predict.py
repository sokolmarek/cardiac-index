"""Iteration 7 (corrected after review): per-person reactivity and the VerBIO questionnaires.

1. Reactivity per unit: per-unit AUROC of the fold's held-out rest vs primary-task windows scored by the same fold's
   model, on one joint window mask for all scores, averaged over folds; response = rest-centred task mean
   (iter7_common.rest_centre, averaged over folds). Written to RUNS/iter7/reactivity_W{W}.parquet (used by
   iter7_misc.py). Baseline -> reactivity and cross-task stability moved to iter7_traj.py (independent reference
   halves).
2. VerBIO: trait questionnaires (PRPSA, STAI trait, BFNE, CAI) and the anticipation period -> talk response and
   post-talk state anxiety; one value per person (sessions averaged); 95 % intervals from resampling persons. The
   anticipation -> talk link is also computed with the two responses from different folds (independent references).
3. VerBIO continuous observer-rated stress within each talk (1 Hz 'Fused' annotation).

    python scripts/iter7_predict.py --window 30
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402
import xeval as X  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

RUNS = Path("runs")
OUT = REPO / "reports/benchmark/iter7"
SC = ["I", "H_HR", "H_absHR", "H_dep4", "K", "D", "S"]
DESC = ["rest_hr", "rest_rmssd", "rest_sdnn", "rest_cv", "rest_ig_cv", "rest_ar_persistence"]


def reactivity(w: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        con = cfg["primary"][0]
        g = w[(w.corpus == c)].dropna(subset=SC)                                     # joint window mask
        for (u, f), gu in g.groupby(["unit", "fold"]):
            t = gu[(gu.role == "cond") & (gu.construct == con)]
            r = gu[gu.role == "rest"]
            if t.empty or r.empty:
                continue
            row = {"corpus": c, "construct": con, "unit": u, "fold": f, "participant": str(t.participant.iloc[0]),
                   "n_task": len(t), "n_rest": len(r)}
            y = np.r_[np.zeros(len(r)), np.ones(len(t))]
            for s in SC:
                row[f"{s}_resp"] = float(t[f"e_{s}"].mean())
                row[f"{s}_auc"] = float(M._auc(y, np.r_[r[s].to_numpy(float), t[s].to_numpy(float)]))
            rows.append(row)
    d = pd.DataFrame(rows)
    return d.groupby(["corpus", "construct", "unit", "participant"]).mean(numeric_only=True).reset_index() \
        .drop(columns="fold")


def boot_rho(x: np.ndarray, y: np.ndarray, B: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    r = [stats.spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(B))]
    return float(np.nanquantile(r, 0.025)), float(np.nanquantile(r, 0.975))


def verbio_tables() -> pd.DataFrame:
    """Participant/session questionnaire values of VerBIO (trait and post-talk state)."""
    rows = []
    for f in glob.glob(str(REPO / "data/processed/VerBIO/signals/*/*/*/labels.parquet")):
        rel = f.split("/signals/")[1].rsplit("/labels.parquet", 1)[0]
        lab = pd.read_parquet(f)
        if "item" not in lab:
            continue
        lab = lab[~lab["item"].isin(["R1", "R2", "R3", "R4", "R5", "Fused"])]
        for it, g in lab.groupby("item"):
            v = pd.to_numeric(g.value, errors="coerce").dropna()
            if len(v):
                rows.append({"rec": rel, "participant": rel.split("/")[0], "session": rel.split("/")[1],
                             "item": it, "value": float(v.iloc[0])})
    t = pd.DataFrame(rows)
    return t


def verbio_annotations() -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(REPO / "data/processed/VerBIO/signals/*/*/*/labels.parquet")):
        rel = f.split("/signals/")[1].rsplit("/labels.parquet", 1)[0]
        lab = pd.read_parquet(f)
        if "item" not in lab:
            continue
        lab = lab[lab["item"] == "Fused"]
        if lab.empty:
            continue
        ev = pd.read_parquet(f.replace("labels.parquet", "events.parquet"))
        x = lab.merge(ev[["event_id", "onset_s"]], on="event_id")
        rows.append(pd.DataFrame({"rec": rel, "t": x.onset_s.to_numpy(float),
                                  "fused": pd.to_numeric(x.value, errors="coerce").to_numpy(float)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    a = ap.parse_args()
    W = a.window
    OUT.mkdir(parents=True, exist_ok=True)
    w = C.rest_centre(C.windows(W), SC)
    res = {}
    rx = reactivity(w)
    print(f"\n== 1. reactivity table: {len(rx)} units, {rx.corpus.nunique()} datasets")

    # 3. VerBIO
    vt = verbio_tables()
    E = [f"e_{s}" for s in SC]
    vbf = w[(w.corpus == "VerBIO") & (w.role == "cond")].copy()
    vbf["session"] = vbf.rec.str.split("/").str[1]
    vbf["participant"] = vbf.rec.str.split("/").str[0]
    talk_f = vbf[vbf.construct == "stress"].groupby(["participant", "session", "fold"])[E].mean()
    prep_f = vbf[vbf.construct == "anticipation"].groupby(["participant", "session", "fold"])[E].mean()
    talk = talk_f.groupby(level=[0, 1]).mean()
    prep = prep_f.groupby(level=[0, 1]).mean()
    talk.columns = [f"{s}_talk" for s in SC]
    prep.columns = [f"{s}_prep" for s in SC]
    j = talk.join(prep, how="left").reset_index()
    # anticipation (fold 0) -> talk (fold 1): independent reference halves
    xf = prep_f.xs(0, level="fold").add_suffix("|prep0").join(talk_f.xs(1, level="fold").add_suffix("|talk1"),
                                                              how="inner").groupby(level=0).mean()
    for s in ("I", "H_HR", "H_dep4"):
        ok = xf[[f"e_{s}|prep0", f"e_{s}|talk1"]].dropna()
        r = stats.spearmanr(ok.iloc[:, 0], ok.iloc[:, 1])[0]
        lo, hi = boot_rho(ok.iloc[:, 0].to_numpy(), ok.iloc[:, 1].to_numpy())
        print(f"anticipation (fold 0) -> talk (fold 1), {s}: rho {r:.2f} [{lo:.2f}, {hi:.2f}], {len(ok)} persons")
        res.setdefault("verbio_prep_talk_crossfold", {})[s] = {"rho": r, "lo": lo, "hi": hi, "persons": len(ok)}
    print("sessions with anticipation windows:", int(j.I_prep.notna().sum()))
    items = ["PRPSA Score", "STAI Trait Score", "Brief fear of Negative Evaluation Score", "CAI Trait Public Speaking Score",
             "STAI State Score", "CAI State Score", "State Anxiety Enthusiasm Score", "Post Presentation Performance Score",
             "How many cups of caffeinated drinks (e.g. coffee, tea, red bull) have you consumed today?"]
    trait = vt[vt["item"].isin(items[:4])].groupby(["participant", "item"]).value.mean().unstack()
    state = vt[vt["item"].isin(items[4:])].groupby(["participant", "session", "item"]).value.mean().unstack()
    j = j.merge(trait, left_on="participant", right_index=True, how="left")
    j = j.merge(state, left_on=["participant", "session"], right_index=True, how="left")
    print(f"\n== 3. VerBIO: {len(j)} talks, {j.participant.nunique()} persons")
    vrows = []
    for x in ["I_prep", "H_HR_prep", "H_dep4_prep", *items]:
        for y in ["I_talk", "H_HR_talk", "H_dep4_talk", "STAI State Score", "CAI State Score"]:
            if x == y or x not in j or y not in j:
                continue
            g = j[[x, y, "participant"]].dropna()
            if len(g) < 15:
                continue
            # one value per person (mean over sessions) to avoid pseudo-replication
            p = g.groupby("participant")[[x, y]].mean()
            r, pv = stats.spearmanr(p[x], p[y])
            lo, hi = boot_rho(p[x].to_numpy(), p[y].to_numpy())
            vrows.append({"x": x, "y": y, "persons": len(p), "rho": r, "lo": lo, "hi": hi, "p": pv})
    vr = pd.DataFrame(vrows)
    print(vr.round(3).to_string(index=False))
    res["verbio"] = vr.to_dict("records")

    # 3b. continuous perceived stress annotation within the talk
    ann = verbio_annotations()
    if len(ann):
        cr = []
        vb = C.fold_mean(vbf[vbf.construct == "stress"], SC)
        for rec, g in vb.groupby("rec"):
            an = ann[ann.rec == rec]
            if len(an) < 30 or len(g) < 6:
                continue
            tt = g.t0.astype(float).to_numpy()
            fz = np.array([an[(an.t >= t0) & (an.t < t0 + W)].fused.mean() for t0 in tt])
            if np.nanstd(fz) == 0 or np.isnan(fz).all():
                continue
            row = {"rec": rec, "n": len(g)}
            for s in SC:
                v = g[s].to_numpy(float)
                ok = np.isfinite(v) & np.isfinite(fz)
                if ok.sum() >= 6:
                    row[s] = stats.spearmanr(v[ok], fz[ok])[0]
            cr.append(row)
        cr = pd.DataFrame(cr)
        print(f"\n== 3b. within-talk Spearman between score and continuous perceived-stress annotation "
              f"({len(cr)} talks)")
        print(cr[SC].agg(["mean", "median"]).round(3).to_string())
        res["verbio_continuous"] = cr[SC].mean().to_dict()
    (OUT / f"predict_W{W}.json").write_text(json.dumps(res, indent=1, default=float))
    rx.to_parquet(RUNS / "iter7" / f"reactivity_W{W}.parquet", index=False)
    j.to_parquet(RUNS / "iter7" / f"verbio_W{W}.parquet", index=False)


if __name__ == "__main__":
    main()
