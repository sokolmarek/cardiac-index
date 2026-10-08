"""Iteration 8: a cardiac state map with a moving point.

Every window becomes a point relative to the person's own resting reference. Coordinates (rest units, centred on the
mean of the unit-fold's calibration windows, so no evaluated window enters its own origin; then averaged over the two
folds): the index I (how far from rest), its signed component S (heart speeding up vs slowing down, from the resting
renewal model), the pattern component D, the distribution misfit K, and the classic autonomic pair ΔHR, ΔRMSSD.

Questions:
1. Where does each labelled state sit? Per state: median over persons of the person's mean position; datasets with at
   least 5 persons in the state.
2. How well does the position identify the state? Leave-one-dataset-family-out multinomial logistic regression
   (quadratic features, classes and persons weighted equally), on windows and on whole labelled spans (probabilities
   averaged over the span), with all eight states possible and with only the states present in the held-out
   dataset. Feature sets: index plane (I, S), index components (K, D, S), autonomic pair (ΔHR, ΔRMSSD), all five.
3. Trajectories of the moving point for figures (RUNS/iter8/map_traj_W{W}.parquet).

    python scripts/iter8_map.py --window 30
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402
import xeval as X  # noqa: E402

SC = ["I", "K", "D", "S", "H_HR", "dRMSSD"]
STATES = ["rest", "load", "stress", "physical", "breathing", "emotion", "anticipation", "recovery"]
FEATS = {"index_plane": ["e_I", "e_S"], "index_components": ["e_K", "e_D", "e_S"],
         "autonomic_pair": ["e_H_HR", "e_dRMSSD"], "all_five": ["e_K", "e_D", "e_S", "e_H_HR", "e_dRMSSD"]}
OUT8 = REPO / "reports/benchmark/iter8"
RUN8 = C.RUNS / "iter8"


def calib_centre(w: pd.DataFrame, scores: list[str]) -> pd.DataFrame:
    """e_<score> = score - mean over the unit-fold's calibration windows (the reference period itself)."""
    r = w[w.role == "calib_fit"].groupby(["corpus", "unit", "fold"])[scores].mean()
    lvl = r.reindex(pd.MultiIndex.from_frame(w[["corpus", "unit", "fold"]])).to_numpy()
    w = w.copy()
    for j, s in enumerate(scores):
        w[f"e_{s}"] = w[s].to_numpy(float) - lvl[:, j]
    return w


def load(W: int) -> pd.DataFrame:
    w = C.windows(W)
    w["dRMSSD"] = -w.H_RMSSD
    w = calib_centre(w, SC)
    w = w[w.role.isin(["rest", "cond"])].copy()
    w["state"] = np.where(w.role == "rest", "rest", w.construct)
    w = w[w.state.isin(STATES)]
    E = [f"e_{s}" for s in SC]
    sp = C.spans()
    t = C.attach(w, sp, W)
    f = C.fold_mean(t, E, extra=["state"])
    f["family"] = f.corpus.map(X.family)
    return f.dropna(subset=E)


def weights(df: pd.DataFrame) -> np.ndarray:
    """Every (state) class weighs the same; within a class every dataset, and within a dataset every person."""
    n_ps = df.groupby(["state", "corpus", "participant"]).t0.transform("size").to_numpy(float)
    n_p = df.groupby(["state", "corpus"]).participant.transform("nunique").to_numpy(float)
    n_c = df.groupby("state").corpus.transform("nunique").to_numpy(float)
    return 1.0 / (n_ps * n_p * n_c)


def lodo(f: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    rows = []
    for fam in f.family.unique():
        tr, te = f[f.family != fam], f[f.family == fam]
        if te.state.nunique() < 2:
            continue
        mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=2000))
        Xtr = np.clip(tr[feats].to_numpy(float), -30, 30)
        mdl.fit(Xtr, tr.state.to_numpy(), logisticregression__sample_weight=weights(tr) * len(tr))
        cls = list(mdl.classes_)
        P = mdl.predict_proba(np.clip(te[feats].to_numpy(float), -30, 30))
        te = te.assign(**{f"p_{c}": P[:, i] for i, c in enumerate(cls)})
        present = sorted(te.state.unique())
        for c in te.corpus.unique():
            g = te[te.corpus == c]
            pres = [s for s in present if (g.state == s).any()]
            if len(pres) < 2:
                continue
            for level, gg in (("window", g),
                              ("span", g.groupby(["participant", "unit", "state", "span_id"])
                               [[f"p_{k}" for k in cls]].mean().reset_index())):
                full = np.array(cls)[gg[[f"p_{k}" for k in cls]].to_numpy().argmax(1)]
                restr = np.array(pres)[gg[[f"p_{k}" for k in pres]].to_numpy().argmax(1)]
                for mode, pred in (("all_states", full), ("present_states", restr)):
                    rec = {s: float((pred[gg.state.to_numpy() == s] == s).mean()) for s in pres}
                    rows.append({"corpus": c, "level": level, "mode": mode, "n_states": len(pres),
                                 "chance": 1.0 / (len(cls) if mode == "all_states" else len(pres)),
                                 "balanced_accuracy": float(np.mean(list(rec.values()))),
                                 **{f"recall_{s}": v for s, v in rec.items()}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    a = ap.parse_args()
    W = a.window
    f = load(W)
    res = {"W": W}
    # 1. where does each state sit
    E = [f"e_{s}" for s in SC]
    per = f.groupby(["state", "corpus", "participant"])[E].mean()
    n = per.groupby(level=["state", "corpus"]).size()
    med = per.groupby(level=["state", "corpus"]).median()[n >= 5]
    cen = med.groupby(level="state").mean().join(med.groupby(level="state").size().rename("datasets"))
    cen.columns = [c.replace("e_", "") for c in cen.columns]
    print(f"\n== 1. position of each state, W{W} (median over persons, mean over datasets; rest units from the "
          f"calibration centre)")
    print(cen.loc[[s for s in STATES if s in cen.index]].round(2).to_string())
    res["centroids"] = cen.reset_index().to_dict("records")
    # 2. state identification
    res["lodo"] = {}
    for name, feats in FEATS.items():
        r = lodo(f, feats)
        s = r.groupby(["level", "mode"])[["balanced_accuracy", "chance"]].mean()
        rec = r[(r.level == "span") & (r["mode"] == "all_states")].filter(like="recall_").mean()
        print(f"\n== 2. {name} {feats}: leave-one-family-out state identification (mean over {r.corpus.nunique()} "
              f"datasets)")
        print(s.round(3).to_string())
        print("span-level recall per state (all states possible):", rec.round(2).to_dict())
        res["lodo"][name] = {"summary": s.reset_index().to_dict("records"), "per_corpus": r.to_dict("records")}
    RUN8.mkdir(parents=True, exist_ok=True)
    f.to_parquet(RUN8 / f"map_W{W}.parquet", index=False)
    OUT8.mkdir(parents=True, exist_ok=True)
    (OUT8 / f"map_W{W}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
