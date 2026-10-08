"""Iteration 8: the effort-efficiency plane (cardiac effort x task performance) and learning.

Paas & van Merriënboer's efficiency plot puts mental effort on one axis and performance on the other; efficiency
E = (z_performance - z_effort)/sqrt(2). Here effort is the cardiac response instead of a rating: S (heart speeding up
against the resting renewal model) and the index I, both centred on the unit's calibration windows; performance is
task accuracy (HPO-CLD event log, UNIVERSE) or the NASA-TLX performance rating (ADABase and MAUS: 0 = perfect, so
reversed; WAUC: higher = more successful). ADABase has no per-person objective performance (its /PERFORMANCE table is a
placeholder identical across subjects, docs/datasets/ADABASE.md).
z-scores are within person over that person's task blocks.

1. Level trajectories in the plane (mean z per level, persons resampled): easy -> engaged -> strained -> withdrawn.
2. Does effort pay off at a fixed difficulty? HPO-CLD, within person x level (three trials per level): slope of
   accuracy on the cardiac response.
3. Learning: HPO-CLD trial position (1..9, randomised levels) within person with level fixed effects: slopes of
   accuracy, rated demand, cardiac response and efficiency. MAUS: second vs first exposure to the same n-back level.
4. Within-block dynamics: slope of the response over time inside each block (ADABase n-back / k-drive, 10-s windows):
   does effort fade inside the hardest block?

    python scripts/iter8_efficiency.py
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
import iter8_curve as CU  # noqa: E402

OUT8 = REPO / "reports/benchmark/iter8"
B = 1000
EFF = ["S", "I", "H_HR"]


def zw(g: pd.DataFrame, col: str) -> pd.Series:
    m, s = g.groupby("participant")[col].transform("mean"), g.groupby("participant")[col].transform("std")
    return (g[col] - m) / s.replace(0, np.nan)


def boot_mean(per: pd.DataFrame, cols: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = per[cols].to_numpy(float)
    dr = np.array([np.nanmean(X[rng.integers(0, len(X), len(X))], axis=0) for _ in range(B)])
    return pd.DataFrame({"mean": np.nanmean(X, axis=0), "lo": np.nanquantile(dr, .025, axis=0),
                         "hi": np.nanquantile(dr, .975, axis=0)}, index=cols)


def plane(b: pd.DataFrame, res: dict):
    sets = {"HPO-CLD": ("accuracy", 1), "UNIVERSE": ("accuracy", 1), "ADABASE": ("perf_rating", -1),
            "MAUS": ("perf_rating", -1), "WAUC_MULES": ("perf_rating", 1)}
    out = {}
    for c, (pcol, sign) in sets.items():
        g = b[(b.corpus == c) & b[pcol].notna() & b.S.notna()].copy()
        if c == "ADABASE":
            g = g[g.name.str.startswith("n-back")]
        if c == "WAUC_MULES":
            g = g[g.level.notna()]
        g["perf"] = sign * g[pcol]
        g["z_perf"] = zw(g, "perf")
        for e in EFF:
            g[f"z_{e}"] = zw(g, e)
            g[f"eff_{e}"] = (g.z_perf - g[f"z_{e}"]) / np.sqrt(2)
        g["step"] = g.level if c != "ADABASE" else g.ladder.str[-3:].map({"1-3": 0, "4-6": 3}) + g.level
        key = "step"
        cols = ["z_perf"] + [f"z_{e}" for e in EFF] + [f"eff_{e}" for e in EFF]
        per = g.groupby(["participant", key])[cols].mean()
        tab = {}
        for lv, pl in per.groupby(level=key):
            bm = boot_mean(pl.droplevel(key), cols)
            tab[float(lv)] = bm.round(3).to_dict("index")
        out[c] = {"performance": pcol, "persons": int(g.participant.nunique()), "levels": tab}
        print(f"\n== 1. {c}: efficiency plane per level ({g.participant.nunique()} persons; z within person; "
              f"performance = {'+' if sign > 0 else '-'}{pcol})")
        show = pd.DataFrame({f"{lv:g}": {k: f"{v['mean']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]" for k, v in t.items()
                                         if k in ("z_perf", "z_S", "z_I", "eff_S", "eff_I")} for lv, t in tab.items()})
        print(show.to_string())
    res["plane"] = out


def payoff(b: pd.DataFrame, res: dict):
    h = b[(b.corpus == "HPO-CLD") & b.accuracy.notna()].copy()
    rows = []
    for e in ["S", "I", "D", "H_HR", "dRMSSD"]:
        d = h[["participant", "level", e, "accuracy", "follow_ok"]].dropna(subset=[e])
        for y in ("accuracy", "follow_ok"):
            grp = d.groupby(["participant", "level"])
            xc = d[e] - grp[e].transform("mean")
            yc = d[y] - grp[y].transform("mean")
            sd = xc.std()
            dd = pd.DataFrame({"p": d.participant, "lv": d.level, "x": xc / sd, "y": yc})

            def slope(t):
                return float((t.x * t.y).sum() / (t.x ** 2).sum())
            pt = slope(dd)
            parts = [g for _, g in dd.groupby("p")]
            rng = np.random.default_rng(5)
            dr = [slope(pd.concat([parts[i] for i in rng.integers(0, len(parts), len(parts))])) for _ in range(B)]
            lvl = {f"level {lv:g}": slope(dd[dd.lv == lv]) for lv in sorted(dd.lv.unique())}
            rows.append({"score": e, "outcome": y, "slope_per_sd": pt, "lo": np.quantile(dr, .025),
                         "hi": np.quantile(dr, .975), **lvl})
    t = pd.DataFrame(rows)
    print("\n== 2. HPO-CLD: does effort pay off at a fixed level? accuracy change per within-person-level SD of the "
          "response (98 persons x 3 levels x 3 trials)")
    print(t.round(3).to_string(index=False))
    res["payoff"] = t.to_dict("records")


def learning(b: pd.DataFrame, res: dict):
    h = b[(b.corpus == "HPO-CLD")].copy()
    h["pos"] = h.groupby("rec").span_t0.rank()
    h["rep"] = h.name.str.extract(r"(\d)$")[0].astype(float)
    h["z_acc"] = zw(h, "accuracy")
    for e in ["S", "I"]:
        h[f"z_{e}"] = zw(h, e)
    h["eff_S"] = (h.z_acc - h.z_S) / np.sqrt(2)
    h["eff_I"] = (h.z_acc - h.z_I) / np.sqrt(2)
    ys = ["accuracy", "follow_ok", "tlx", "S", "I", "D", "H_HR", "eff_S", "eff_I"]
    rows = []
    for x in ("pos", "rep"):
        per = {}
        for p, g in h.groupby("participant"):
            gg = g.copy()
            for col in ys + [x]:
                gg[col] = gg[col] - gg.groupby("level")[col].transform("mean")        # level fixed effects
            per[p] = {y: (float((gg[x] * gg[y]).sum() / (gg[x] ** 2).sum()) if gg[y].notna().all() else np.nan)
                      for y in ys}
        per = pd.DataFrame(per).T
        bm = boot_mean(per, ys, seed=7)
        bm["x"] = x
        rows.append(bm)
    t = pd.concat(rows)
    print("\n== 3a. HPO-CLD learning: change per trial position (pos, 1..9) and per repetition of the same level (rep, "
          "1..3), within person with level fixed effects (mean slope over persons)")
    print(t.round(3).to_string())
    res["learning_hpo"] = t.reset_index().rename(columns={"index": "y"}).to_dict("records")
    # MAUS: 0-back trials 1 and 6, 2-back trials 2 and 4, 3-back trials 3 and 5
    m = b[b.corpus == "MAUS"].copy()
    m["trial"] = m.name.str.extract(r"Trial (\d)")[0].astype(int)
    m["exposure"] = m.groupby(["participant", "level"]).trial.rank()
    cols = ["S", "I", "H_HR", "demand", "effort", "perf_rating"]
    per = m.pivot_table(index="participant", columns=["level", "exposure"], values=cols)
    rows = {}
    for lv in (2.0, 3.0):
        d = pd.DataFrame({c: per[(c, lv, 2.0)] - per[(c, lv, 1.0)] for c in cols})
        rows[f"{lv:g}-back"] = boot_mean(d, cols, seed=8).round(3).to_dict("index")
    print("\n== 3b. MAUS: second minus first exposure to the same level (2-back: trials 4-2, 3-back: 5-3)")
    for k, v in rows.items():
        print(k, {c: f"{x['mean']:+.2f} [{x['lo']:+.2f},{x['hi']:+.2f}]" for c, x in v.items()})
    res["learning_maus"] = rows


def within_block(res: dict, W: int = 10):
    import iter8_map as MAP
    w = C.windows(W)
    w = w[w.corpus.isin(["ADABASE", "MAUS", "HPO-CLD"])]
    w = MAP.calib_centre(w, ["I", "S", "H_HR"])
    w = w[w.role == "cond"]
    t = C.attach(w, C.spans(), W)
    t = C.fold_mean(t, ["e_I", "e_S", "e_H_HR"], extra=["span_id", "t_on", "level", "participant"])
    rows = []
    for (c, name), g in t.groupby(["corpus", "name"]):
        if c == "HPO-CLD":
            name = name.rstrip("123")
        per = []
        for (p, sid), gg in g.groupby(["participant", "span_id"]):
            if len(gg) < 4:
                continue
            x = gg.t_on.to_numpy() / 60.0
            x = x - x.mean()
            per.append({"participant": p, **{s: float((x * (gg[f"e_{s}"] - gg[f"e_{s}"].mean())).sum() / (x ** 2).sum())
                                             for s in ["I", "S", "H_HR"]}})
        if not per:
            continue
        per = pd.DataFrame(per).groupby("participant").mean()
        bm = boot_mean(per, ["I", "S", "H_HR"], seed=9)
        rows.append({"corpus": c, "block": name, "persons": len(per),
                     **{f"{s}": f"{bm.loc[s, 'mean']:+.2f} [{bm.loc[s, 'lo']:+.2f},{bm.loc[s, 'hi']:+.2f}]"
                        for s in ["I", "S", "H_HR"]}})
    tt = pd.DataFrame(rows).drop_duplicates(["corpus", "block"])
    print(f"\n== 4. within-block slope of the response (rest units per minute; W{W}; persons resampled)")
    print(tt.to_string(index=False))
    res["within_block"] = tt.to_dict("records")


def main():
    res = {}
    b = CU.blocks(10)
    plane(b, res)
    payoff(b, res)
    learning(b, res)
    within_block(res)
    OUT8.mkdir(parents=True, exist_ok=True)
    (OUT8 / "efficiency.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
