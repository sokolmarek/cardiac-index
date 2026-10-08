"""Iteration 8: the effort curve. Does the cardiac response follow task demand in an inverted U (effort mobilised
up to a point, withdrawn when the task becomes too hard), as motivational intensity theory predicts and as the
"Goldilocks" load-performance curve assumes?

Block table from iter8_blocks.py (responses per task block, designed level, ratings, performance). Scores: the index
I, its components D and S (signed: heart speeding up), ΔHR, ‖ΔHRV‖₄ and ΔRMSSD, centred on the unit's calibration
windows (defined for every unit; all analyses here are within-person contrasts, so the centre cancels).
HPO-CLD accuracy = task accuracy from the event log (iter8_hpocld_perf.py), not the released CRR.

1. Designed levels, within person: mean response per level; contrasts between adjacent levels and between the peak
   level (the level with the highest mean S over persons) and the hardest level; persons resampled for intervals.
   HPO-CLD (low / medium / high, order randomised, 38-s VR trials: 10-s windows) is the cleanest test; ADABase's
   levels always ascend, so its drop at the top can also be time on task.
2. Rated demand as the load axis: within person, demand (or effort, TLX, Paas) and the response are centred on the
   person's mean; per dataset a linear and a quadratic coefficient (least squares on person-centred data), pooled
   over datasets with persons resampled. A negative quadratic coefficient = inverted U.
3. Performance: within person, accuracy (HPO-CLD, UNIVERSE) or rated performance vs response; the Yerkes-Dodson
   question is whether accuracy is best at intermediate response.

    python scripts/iter8_curve.py
"""
from __future__ import annotations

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

SC = ["I", "D", "S", "H_HR", "H_dep4", "dRMSSD"]
OUT8 = REPO / "reports/benchmark/iter8"
B = 1000


def blocks(W: int) -> pd.DataFrame:
    b = pd.read_parquet(C.RUNS / "iter8" / f"blocks_W{W}.parquet")
    b["participant"] = b.participant.astype(str)
    for s in SC:
        b[f"r_{s}"] = b[s]                     # rest-centred (units with a held-out rest only)
        b[s] = b[f"c_{s}"]                     # calibration-centred (all units)
    # ADABase: two n-back series (1-3, 4-6) and the driving task (k-drive 1-3) are separate ladders
    ada = b.corpus == "ADABASE"
    b.loc[ada, "ladder"] = np.where(b[ada].name.str.startswith("k-drive"), "k-drive",
                                    np.where(b[ada].level <= 3, "n-back 1-3", "n-back 4-6"))
    b.loc[ada & (b.ladder == "n-back 4-6"), "level"] -= 3
    b["ladder"] = b.ladder.fillna("")
    # H_dep4 is a norm; values far outside the resting range (> 50 rest units) are artefacts of tiny resting spreads
    b.loc[b.H_dep4.abs() > 50, "H_dep4"] = np.nan
    return b


def person_boot(per: pd.DataFrame, f, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """per: rows = persons. f(per) -> vector. Returns point estimate and draws (persons resampled)."""
    rng = np.random.default_rng(seed)
    pt = np.asarray(f(per), float)
    dr = np.array([np.asarray(f(per.iloc[rng.integers(0, len(per), len(per))]), float) for _ in range(B)])
    return pt, dr


def levels(b: pd.DataFrame, res: dict):
    out = {}
    cols = SC + [c for c in ("tlx", "accuracy", "follow_ok", "demand", "effort", "frustration", "perf_rating", "rt",
                             "stress") if c in b]
    for (c, lad), g in b[b.level.notna()].groupby(["corpus", "ladder"]):
        lv = sorted(g.level.unique())
        if len(lv) < 3 or c in ("SenseCobot", "CLARE", "StressID"):
            continue
        per = g.groupby(["participant", "level"])[cols].mean().unstack("level")
        per = per.dropna(subset=[("S", l) for l in lv], how="any")
        if len(per) < 8:
            continue
        mean = {s: [per[(s, l)].mean() for l in lv] for s in cols if (s, lv[0]) in per}
        peak = lv[int(np.argmax(mean["S"]))]
        top = lv[-1]
        rows = {}
        for s in SC:
            for a_, b_ in list(zip(lv[:-1], lv[1:])) + ([(peak, top)] if peak not in (top,) else []):
                pt, dr = person_boot(per, lambda p: [(p[(s, b_)] - p[(s, a_)]).mean()])
                rows[(s, f"{b_:g} - {a_:g}")] = {"diff": float(pt[0]), "lo": float(np.nanquantile(dr, 0.025)),
                                                 "hi": float(np.nanquantile(dr, 0.975))}
        name = f"{c} {lad}".strip()
        out[name] = {"levels": [float(l) for l in lv], "persons": int(len(per)), "peak_level_S": float(peak),
                     "means": {s: [float(v) for v in m] for s, m in mean.items()},
                     "contrasts": {f"{k[0]}|{k[1]}": v for k, v in rows.items()}}
        print(f"\n== 1. {name}: {len(per)} persons; level means (rest units; ratings as given)")
        print(pd.DataFrame(mean, index=[f"{l:g}" for l in lv]).round(2).to_string())
        ct = pd.DataFrame({k: v for k, v in rows.items() if k[0] in ("S", "H_HR", "I")}).T
        print(ct.round(2).to_string())
    res["levels"] = out


def centred_fit(g: pd.DataFrame, x: str, y: str) -> tuple[float, float]:
    """Linear and quadratic coefficients of y on x, both centred on the person's mean (x also scaled by the pooled
    within-person SD so that coefficients compare across datasets)."""
    d = g[["participant", x, y]].dropna()
    d = d[d.groupby("participant")[x].transform("nunique") >= 3]
    if d.participant.nunique() < 8:
        return np.nan, np.nan
    xc = d[x] - d.groupby("participant")[x].transform("mean")
    sd = xc.std()
    if not sd > 0:
        return np.nan, np.nan
    xc = xc / sd
    yc = d[y] - d.groupby("participant")[y].transform("mean")
    x2 = xc ** 2 - (xc ** 2).groupby(d.participant).transform("mean")
    A = np.c_[xc, x2]
    beta = np.linalg.lstsq(A, yc.to_numpy(), rcond=None)[0]
    return float(beta[0]), float(beta[1])


def rated_axis(b: pd.DataFrame, res: dict):
    axes = {"HPO-CLD": "tlx", "MAUS": "demand", "ADABASE": "demand", "UNIVERSE": "demand", "WAUC_MULES": "demand",
            "CL-Drive": "effort", "CLARE": "effort", "StressID": "stress", "SWELL": "effort"}
    rows = []
    for c, x in axes.items():
        g = b[(b.corpus == c)]
        if x not in g or g[x].notna().sum() < 30:
            continue
        for y in SC:
            parts = {p: gp for p, gp in g.groupby("participant")}
            keys = list(parts)
            pt = centred_fit(g, x, y)
            rng = np.random.default_rng(1)
            dr = []
            for _ in range(300):
                pick = rng.integers(0, len(keys), len(keys))
                gg = pd.concat([parts[keys[i]].assign(participant=f"{keys[i]}#{j}") for j, i in enumerate(pick)])
                dr.append(centred_fit(gg, x, y))
            dr = np.array(dr)
            rows.append({"corpus": c, "axis": x, "score": y, "persons": g[g[x].notna()].participant.nunique(),
                         "linear": pt[0], "lin_lo": np.nanquantile(dr[:, 0], 0.025),
                         "lin_hi": np.nanquantile(dr[:, 0], 0.975), "quadratic": pt[1],
                         "quad_lo": np.nanquantile(dr[:, 1], 0.025), "quad_hi": np.nanquantile(dr[:, 1], 0.975)})
    t = pd.DataFrame(rows)
    print("\n== 2. response vs rated demand within person: linear and quadratic coefficients (response in rest units "
          "per within-person SD of the rating)")
    for s in ["S", "H_HR", "I"]:
        print(f"-- {s}")
        print(t[t.score == s].drop(columns="score").round(3).to_string(index=False))
    res["rated_axis"] = t.to_dict("records")


def performance(b: pd.DataFrame, res: dict):
    rows = []
    for c, y in (("HPO-CLD", "accuracy"), ("HPO-CLD", "follow_ok"), ("UNIVERSE", "accuracy"), ("MAUS", "perf_rating"),
                 ("ADABASE", "perf_rating"), ("WAUC_MULES", "perf_rating"), ("UNIVERSE", "perf_rating")):
        g = b[b.corpus == c]
        if y not in g or g[y].notna().sum() < 30:
            continue
        for x in SC:
            pt = centred_fit(g, x, y)
            parts = {p: gp for p, gp in g.groupby("participant")}
            keys = list(parts)
            rng = np.random.default_rng(2)
            dr = np.array([centred_fit(pd.concat([parts[keys[i]].assign(participant=f"{keys[i]}#{j}")
                                                  for j, i in enumerate(rng.integers(0, len(keys), len(keys)))]), x, y)
                           for _ in range(300)])
            rows.append({"corpus": c, "outcome": y, "score": x, "linear": pt[0],
                         "lin_lo": np.nanquantile(dr[:, 0], 0.025), "lin_hi": np.nanquantile(dr[:, 0], 0.975),
                         "quadratic": pt[1], "quad_lo": np.nanquantile(dr[:, 1], 0.025),
                         "quad_hi": np.nanquantile(dr[:, 1], 0.975)})
    t = pd.DataFrame(rows)
    print("\n== 3. performance vs response within person (accuracy: fraction correct; perf_rating: NASA-TLX, higher = "
          "worse); coefficients per within-person SD of the response")
    print(t.round(3).to_string(index=False))
    res["performance"] = t.to_dict("records")


def adabase_order(b: pd.DataFrame, res: dict):
    """ADABase runs n-back 1-6 then k-drive 1-3, or k-drive first. If the fall at n-back 6 were general exhaustion,
    the k-drive that follows it should stay low; within the n-back-first group compare k-drive 2-3 with n-back 6."""
    a = b[b.corpus == "ADABASE"].copy()
    first = a.sort_values("span_t0").groupby("participant").name.first()
    a["order"] = np.where(a.participant.map(first).str.startswith("n-back"), "n-back first", "k-drive first")
    a["step"] = a.name.str.replace("/test/", " ")
    out = {}
    for o, g in a.groupby("order"):
        per = g.pivot_table(index="participant", columns="step", values=["I", "S", "H_HR"])
        out[o] = {"persons": int(len(per)), "means": {s: per[s].mean().round(3).to_dict() for s in ["I", "S", "H_HR"]}}
        print(f"\n== ADABase, {o} ({len(per)} persons): mean response per block")
        print(pd.DataFrame({s: per[s].mean() for s in ["I", "S", "H_HR"]}).round(2).T.to_string())
        if o == "n-back first":
            for s in ["I", "S", "H_HR"]:
                f = lambda p: [((p[(s, "k-drive 2")] + p[(s, "k-drive 3")]) / 2 - p[(s, "n-back 6")]).mean()]
                pt, dr = person_boot(per, f)
                out[o][f"{s}: k-drive 2-3 minus n-back 6"] = [float(pt[0]), float(np.nanquantile(dr, .025)),
                                                             float(np.nanquantile(dr, .975))]
                print(f"   {s}: k-drive 2-3 (after n-back 6) minus n-back 6: {pt[0]:+.2f} "
                      f"[{np.nanquantile(dr, .025):+.2f}, {np.nanquantile(dr, .975):+.2f}]")
    res["adabase_order"] = out


def curvature(p: pd.DataFrame, s: str, x: str, y: str, z: str) -> pd.Series:
    """Time-aware second difference of three blocks x, y, z of every person (rows of p; columns (score, block) and
    (tm_score, block) = the observation times): -2 x the departure of the middle response from the straight line
    through the outer two at the middle block's time. It cancels any linear trend in time whatever the spacing, and
    equals (z - y) - (y - x) when the blocks are equally spaced. Negative = concave (rise, then fall or plateau)."""
    t1, t2, t3 = p[(f"tm_{s}", x)], p[(f"tm_{s}", y)], p[(f"tm_{s}", z)]
    line = p[(s, x)] + (p[(s, z)] - p[(s, x)]) * (t2 - t1) / (t3 - t1)
    return -2.0 * (p[(s, y)] - line)


def adabase_local(b: pd.DataFrame, W: int, res: dict):
    """ADABase with each task referenced to its own preceding baseline (the n-back baseline is the calibration; the
    k-drive baseline is a separate 5-min rest up to ~70 min away from it), and the drift-free test of withdrawal at the
    hardest n-back level: the time-aware second difference (6 - 5) - (5 - 4) (curvature(): the blocks are not exactly
    equally spaced, so the plain second difference would not cancel a linear trend in time); likewise
    (3 - 2) - (2 - 1)."""
    import iter8_map as MAP
    w = C.windows(W)
    w = w[(w.corpus == "ADABASE")]
    w["dRMSSD"] = -w.H_RMSSD
    w = MAP.calib_centre(w, SC)
    kb = w[(w.role == "rest") & (w.name == "k-drive/baseline/1")].groupby(["unit", "fold"])[[f"e_{s}" for s in SC]].mean()
    kb = kb.groupby("unit").mean()                           # fold-averaged k-drive baseline level (calib-centred)
    a = b[b.corpus == "ADABASE"].copy()
    first = a.sort_values("span_t0").groupby("participant").name.first()
    a["order"] = np.where(a.participant.map(first).str.startswith("n-back"), "n-back first", "k-drive first")
    kd = a.name.str.startswith("k-drive")
    for s in SC:
        a.loc[kd, s] = a.loc[kd, s].to_numpy() - kb[f"e_{s}"].reindex(a.loc[kd, "unit"]).to_numpy()
    a["step"] = a.name.str.replace("/test/", " ")
    out = {}
    for o, g in list(a.groupby("order")) + [("both", a)]:
        per = g.pivot_table(index="participant", columns="step", values=SC + [f"tm_{s}" for s in SC])
        out[o] = {"persons": int(len(per)), "means": {s: per[s].mean().round(3).to_dict() for s in ["I", "S", "H_HR"]}}
        print(f"\n== ADABase, each task against its own baseline, {o} ({len(per)} persons)")
        print(pd.DataFrame({s: per[s].mean() for s in ["I", "S", "H_HR", "dRMSSD"]}).round(2).T.to_string())
        for s in ["I", "D", "S", "H_HR", "H_dep4"]:
            for lab, (x, y, z) in (("(6-5)-(5-4)", ("n-back 4", "n-back 5", "n-back 6")),
                                   ("(3-2)-(2-1)", ("n-back 1", "n-back 2", "n-back 3")),
                                   ("k-drive (3-2)-(2-1)", ("k-drive 1", "k-drive 2", "k-drive 3"))):
                f = lambda p: [curvature(p, s, x, y, z).mean()]
                pt, dr = person_boot(per, f)
                out[o][f"{s} {lab}"] = [float(pt[0]), float(np.nanquantile(dr, .025)), float(np.nanquantile(dr, .975))]
                gaps = per[(f"tm_{s}", z)] - 2 * per[(f"tm_{s}", y)] + per[(f"tm_{s}", x)]
                out[o][f"{s} {lab} spacing_s"] = [float(gaps.min()), float(gaps.median()), float(gaps.max())]
        print("   second differences (negative = concave: rise then fall/plateau), persons resampled:")
        for k, v in out[o].items():
            if isinstance(v, list) and k.split()[0] in ("I", "S", "H_HR"):
                print(f"   {k}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]")
    res["adabase_local"] = out


def hpo_engagement(b: pd.DataFrame, res: dict):
    """HPO-CLD (randomised order): does holding cardiac mobilisation at the High level go with better High-level
    performance? Between persons: Spearman of (response High - Med) and (response High - Low) with High accuracy and
    with the accuracy drop Med -> High; persons resampled."""
    from scipy.stats import spearmanr
    h = b[b.corpus == "HPO-CLD"]
    per = h.groupby(["participant", "level"])[SC + ["accuracy", "follow_ok", "tlx"]].mean().unstack("level")
    out = {}
    rows = []
    for s in SC:
        for ref in (1.0, 2.0):
            x = per[(s, 3.0)] - per[(s, ref)]
            for y, yv in (("acc_high", per[("accuracy", 3.0)]), ("acc_drop_med_high", per[("accuracy", 2.0)] - per[("accuracy", 3.0)]),
                          ("follow_high", per[("follow_ok", 3.0)]), ("tlx_high_minus_med", per[("tlx", 3.0)] - per[("tlx", 2.0)])):
                d = pd.concat([x, yv], axis=1).dropna().to_numpy()
                rho = spearmanr(d[:, 0], d[:, 1]).statistic
                rng = np.random.default_rng(3)
                dr = [spearmanr(*d[rng.integers(0, len(d), len(d))].T).statistic for _ in range(B)]
                rows.append({"score": s, "contrast": f"High-{'Low' if ref == 1 else 'Med'}", "outcome": y, "n": len(d),
                             "rho": rho, "lo": np.nanquantile(dr, .025), "hi": np.nanquantile(dr, .975)})
    t = pd.DataFrame(rows)
    print("\n== HPO-CLD: cardiac mobilisation at High vs performance at High, between persons (Spearman)")
    print(t[t.score.isin(["I", "S", "H_HR", "D"])].round(3).to_string(index=False))
    res["hpo_engagement"] = t.to_dict("records")


def main():
    res = {}
    for W in (10, 30):
        print(f"\n################ W{W}")
        b = blocks(W)
        r = {}
        levels(b, r)
        adabase_order(b, r)
        adabase_local(b, W, r)
        hpo_engagement(b, r)
        rated_axis(b, r)
        performance(b, r)
        res[W] = r
    OUT8.mkdir(parents=True, exist_ok=True)
    (OUT8 / "curve.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
