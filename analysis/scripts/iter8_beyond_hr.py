"""Iteration 8: information beyond heart rate for the new index (I = (K~ + D~ + S~)/sqrt(3), rest-calibrated).

Every score is first regressed, within each unit and fold, on the person's standardised heart-rate change (1, ΔHR,
|ΔHR|; "quad" adds ΔHR²) over all evaluated windows, rest and task alike (no labels); the per-unit AUROC of the
residual (held-out rest vs primary task) measures what the score detects that a linear or quadratic function of
heart rate does not. Joint window mask across scores; persons and dataset families resampled for intervals.

    python scripts/iter8_beyond_hr.py --windows 10 15 30 60 90 120
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
warnings.simplefilter("ignore")
import iter6_eval as E  # noqa: E402

INDEX = "rs|stouffer:K+D+S"
SINGLES = ["f:pp0_ks", "f:rg4_dist", "f:pp0_ks_signed"]
COMPS = ["H_HR", "H_absHR", "H_dep2", "H_dep4", "H_HRV"]
OUT = REPO / "reports/benchmark/iter8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 30, 60, 90, 120])
    a = ap.parse_args()
    import iter6_cands
    iter6_cands.register_all()
    E.CANDS.update(iter6_cands.E.CANDS)
    E.TAG = "paper3"
    cands = [INDEX] + [s for s in SINGLES if s in E.CANDS]
    res = {}
    for W in a.windows:
        E.PN.X.M.SCALE_MODE = "global"
        E.PN.scores = E.scores_factory(cands)
        res[W] = {}
        for mode in (False, True, "quad"):
            p = E.PN.unit_rows(E.TAG, W, cands + COMPS, resid=mode)
            h = E.PN.headline_means(p, cands + COMPS)
            b = E.PN.boot(p, INDEX, ["H_dep2", "H_dep4", "H_absHR"], B=1000)
            key = {False: "raw", True: "linear", "quad": "quadratic"}[mode]
            res[W][key] = {"means": h, "boot": b}
            t = pd.DataFrame({con: {s: v[s] for s in cands + COMPS} for con, v in h.items()})
            print(f"\n=== W{W} {key} residual of (ΔHR, |ΔHR|{', ΔHR²' if mode == 'quad' else ''})" if mode else
                  f"\n=== W{W} raw")
            print(t.round(3).to_string())
            for con in ("load", "stress"):
                s = " | ".join(f"{v}: {b[con][f'{INDEX}-{v}_resampled']['diff']:+.3f} "
                               f"[{b[con][f'{INDEX}-{v}_resampled']['lo']:+.3f}, {b[con][f'{INDEX}-{v}_resampled']['hi']:+.3f}]"
                               for v in ["H_dep2", "H_dep4", "H_absHR"])
                print(f"  index − comparator, {con}: {s}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "beyond_hr.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
