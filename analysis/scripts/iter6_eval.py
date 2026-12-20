"""Iteration 6: evaluate candidate closed-form indices against HR and HRV scores at every window length.

Same protocol as the manuscript (`paper_numbers.unit_rows`): headline corpora, primary construct vs held-out rest,
per-unit AUROC averaged over folds, every score on the joint window mask, family-excluded scale constants.
The historical ranking chooses a formula from the two construct means outside the target family.
The target family could still contribute reference data to the inner scales. For the revised
nested analysis, use revision_nested.py to exclude both the inner and outer families.

    python scripts/iter6_eval.py --windows 10 30 60 --cands S1 Sr2 ... [--boot]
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
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")
import paper_numbers as PN  # noqa: E402
from src.cardiac_index import metrics as M  # noqa: E402

TAG = "iter6"
OUT = REPO / "reports/benchmark/iter6"
M.DIR.update({"pp0_ks_pos": 1, "pp0_ks_neg": 1, "pp0_rq10": 1, "pp0_rq50": 1, "pp0_rq90": 1,
              "rg4h_dist": 1, "rg4h_level": 1, "rg4h_logdet": -1, "rg4s_dist": 1,
              "rg2_dist": 1, "rg2_level": 1, "rg2_logdet": -1, "rg3_dist": 1, "rg3_level": 1, "rg3_logdet": -1,
              "rgp4_dist": 1})
COMP = ["H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4", "H_HRV", "H_RMSSD", "H_SDNN", "H_SD1SD2", "H_BAE"]
MAIN_COMP = ["H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4"]
r2, r3 = np.sqrt(2), np.sqrt(3)


def _pos(x):
    return np.where(np.isfinite(x), np.maximum(x, 0), np.nan)


CANDS = {
    # manuscript index and single statistics
    "I_KSA": lambda g: (g("pp0_ks") + g("rg4_dist") + g("pp8_rlevel")) / r3,
    **{f"f:{f}": (lambda f: lambda g: g(f))(f) for f in
       ["pp0_ks", "pp0_ks_signed", "pp0_z_loc", "pp0_ks_pos", "pp0_ks_neg", "pp0_rq10", "pp0_rq50", "pp0_rq90",
        "pp8_rlevel", "rg4_dist", "rg4_level", "rg4h_dist", "rg4h_level", "rg4s_dist", "rg8_dist", "pp8_ks",
        "pp0_z_disp", "rg4_logdet", "rg2_dist", "rg3_dist", "pp0_ad"]},
    # signed renewal level instead of the history residual
    "S1": lambda g: (g("pp0_ks") + g("rg4_dist") + g("pp0_ks_signed")) / r3,
    "Sr2": lambda g: (g("pp0_ks") + g("rg4_dist") + r2 * g("pp0_ks_signed")) / 2,
}


def register(name: str, fn):
    CANDS[name] = fn


# ---- rest-calibrated scaling: every standardised statistic is divided by its spread in HELD-OUT resting windows
# (median over unit-folds of the robust SD), taken as the median over donor corpora outside the held-out corpus family
# (rest_scale.py). Uses resting windows only, never task labels; it corrects the in-sample optimism of
# calibration-window spreads. The returned constant divides the load_z output (itself divided by X.scale_const).
BASE_SCORES = PN.scores          # the manuscript scores, captured once (unit_table installs a wrapper on PN.scores)


def rest_const(W: int, corpus: str) -> pd.Series:
    import rest_scale as RS
    return RS.rest_const(TAG, W, corpus) / PN.X.scale_const(TAG, W, corpus)


def scores_factory(names: list[str]):
    def sc(z, W):
        cs = BASE_SCORES(z, W)
        g = lambda c: z[c].to_numpy(float) if c in z else np.full(len(z), np.nan)  # noqa: E731
        rc = rest_const(W, z.corpus.iloc[0]) if len(z) else None
        grs = (lambda c: g(c) / rc.get(c, np.nan)) if rc is not None else g  # noqa: E731
        for n in names:
            if n in CANDS:
                cs[n] = CANDS[n](grs if n.startswith("rs|") else g)
        return cs
    return sc


def unit_table(W: int, cands: list[str], include=()) -> pd.DataFrame:
    PN.X.M.SCALE_MODE = "global"
    PN.scores = scores_factory(cands)
    return PN.unit_rows(TAG, W, cands + COMP, include=include)


def summarise(p: pd.DataFrame, cands: list[str]) -> dict:
    cm = p.groupby(["construct", "corpus"])[cands + COMP].mean()
    mm = cm.groupby(level=0).mean()
    res = {"means": mm.to_dict("index"), "per_corpus": cm.reset_index().to_dict("records")}
    best_h = {con: mm.loc[con, MAIN_COMP].max() for con in mm.index}
    res["margin_best"] = {c: {con: float(mm.loc[con, c] - best_h[con]) for con in mm.index} for c in cands}
    # leave-one-family-out selection among the candidates (objective: mean of the two construct means over the
    # datasets outside the held-out dataset's family, so that no label of the family enters its choice)
    held = []
    for (con, corp) in cm.index:
        rest = cm[[PN.X.donor(c2, corp) for (_, c2) in cm.index]]
        obj = rest.groupby(level=0)[cands].mean().mean()
        w = obj.idxmax()
        held.append({"construct": con, "corpus": corp, "chosen": w, "auc": float(cm.loc[(con, corp), w])})
    h = pd.DataFrame(held)
    res["lodo_select"] = {"means": h.groupby("construct").auc.mean().to_dict(),
                          "chosen": h.chosen.value_counts().to_dict()}
    return res


def show(W: int, res: dict, cands: list[str]):
    mm = pd.DataFrame(res["means"])
    cols = [c for c in cands] + MAIN_COMP
    t = mm.loc[cols].round(3)
    t["mean"] = t.mean(axis=1).round(3)
    print(f"\n=== W{W}  (n corpora: stress {int((pd.DataFrame(res['per_corpus']).construct == 'stress').sum())}, "
          f"load {int((pd.DataFrame(res['per_corpus']).construct == 'load').sum())})")
    print(t.to_string())
    print("LODO-selected:", {k: round(v, 3) for k, v in res["lodo_select"]["means"].items()},
          res["lodo_select"]["chosen"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 30, 60, 90, 120])
    ap.add_argument("--cands", nargs="+", default=["I_KSA", "S1", "Sr2"])
    ap.add_argument("--boot", nargs="*", default=None, help="candidates to bootstrap against the comparators")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    global TAG
    if a.tag:
        TAG = a.tag
    import fnmatch
    import iter6_cands
    iter6_cands.register_all()
    CANDS.update(iter6_cands.E.CANDS)          # iter6_cands registers into the imported module (not __main__)
    cands = [c for pat in a.cands for c in (fnmatch.filter(CANDS, pat) if any(ch in pat for ch in "*?[") else [pat])]
    a.cands = list(dict.fromkeys(cands))
    OUT.mkdir(parents=True, exist_ok=True)
    allres = {}
    for W in a.windows:
        p = unit_table(W, a.cands)
        res = summarise(p, a.cands)
        show(W, res, a.cands)
        if a.boot:
            res["boot"] = {}
            for c in a.boot:
                b = PN.boot(p, c, MAIN_COMP + (["I_KSA"] if c != "I_KSA" else []), B=1000)
                res["boot"][c] = b
                for con in ("stress", "load"):
                    s = " | ".join(f"{v}: {b[con][f'{c}-{v}_fixed']['diff']:+.3f} "
                                   f"rs[{b[con][f'{c}-{v}_resampled']['lo']:+.3f},{b[con][f'{c}-{v}_resampled']['hi']:+.3f}]"
                                   for v in MAIN_COMP)
                    print(f"  {c} {con}: {s}")
        allres[W] = res
    if a.out:
        (OUT / f"{a.out}.json").write_text(json.dumps(allres, indent=1, default=float))


if __name__ == "__main__":
    main()
