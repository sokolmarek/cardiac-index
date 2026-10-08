"""Evidence-based 0-100 scoring: Bayes factors / e-values of departure from rest, with guaranteed false-evidence rates.

For a window with index value x (fixed LODO scale, as in scoring_v2 "global"), the null is the distribution of the
index on held-out rest windows of the OTHER corpora (leave-one-dataset-out; it contains the calibration-to-rest drift
that made person-nominal bands miscalibrated). Two evidence measures, both with E_null[e] <= 1, so that
P_null(e >= k) <= 1/k for every k (Markov / Ville) without any distributional assumption beyond exchangeability
of the test window with the null sample:
    BF   Bayes factor of a positive shift: f1(x) = int f0(x - d) pi(d) dd, pi = half-normal(scale 2 SD0) (a priori),
         f0 = Gaussian KDE of the null sample (tails: mixed with 1 % of a Student-t(3) of the same scale).
    CE   conformal e-value: p = (1 + #{null >= x}) / (n + 1), mixture calibrator e = (1 - p + p log p) / (p log^2 p)
         (Vovk & Wang 2021; Shafer 2021) -- nonparametric.
Evidence bands on the Jeffreys / Kass-Raftery scale: < 3 "no evidence" (rest-like), 3-20 "positive", 20-150 "strong",
>= 150 "very strong"; guaranteed rest rates <= 1/3, 1/20, 1/150. Score 0-100 = 100 e / (1 + e) (posterior
probability of departure at even prior odds). Temporal aggregation: the mean of e over the current and previous 3
windows of the same span is again an e-value (averages of e-values are e-values under any dependence).
Per-person AUROC is unchanged (monotone map); the question is calibration and usefulness of the bands.

    python scripts/bayes_score.py --tag stream --window 30 [--out reports/benchmark/bayes_score_W30.md]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from scoring_v2 import prepare  # noqa: E402
from xeval import donor  # noqa: E402
from eval_suite import md_table  # noqa: E402

KS = (3.0, 20.0, 150.0)
GROUP = ["unit", "channel", "fold", "rec", "name", "role"]


def null_sample(data, held, col, n_per=4000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for c, d in data.items():
        if not donor(c, held):                  # the held-out dataset's family never enters its null
            continue
        v = d[col].to_numpy(float)[d.target.to_numpy() == 0]
        v = v[np.isfinite(v)]
        out.append(rng.choice(v, min(n_per, len(v)), replace=len(v) < n_per) if len(v) else v)
    return np.concatenate(out)


def bf_fn(null):
    """Bayes factor of a half-normal positive shift vs the KDE null, tabulated on a grid."""
    sd = stats.median_abs_deviation(null, scale="normal") or np.std(null)
    grid = np.linspace(null.min() - 10 * sd, null.max() + 30 * sd, 4000)
    kde = stats.gaussian_kde(null)(grid)
    f0 = 0.99 * kde + 0.01 * stats.t.pdf(grid, 3, loc=np.median(null), scale=sd)
    dx = grid[1] - grid[0]
    d = np.arange(0, 12 * sd, dx)
    pi = stats.halfnorm.pdf(d, scale=2 * sd) * dx
    f1 = np.convolve(f0, pi)[: len(grid)]           # f1(x) = sum_d f0(x - d) pi(d)
    bf = f1 / np.maximum(f0, 1e-300)
    return lambda x: np.interp(x, grid, bf, left=bf[0], right=bf[-1])


def ce_fn(null):
    s = np.sort(null)
    n = len(s)

    def f(x):
        ge = n - np.searchsorted(s, x, side="left")
        p = (1 + ge) / (n + 1)
        lp = np.log(p)
        e = np.where(p < 1, (1 - p + p * lp) / (p * lp * lp + 1e-300), 0.0)
        return np.where(np.isfinite(x), e, np.nan)
    return f


def rolling_mean(d, e, k=4):
    """Mean of e over the current and previous k-1 windows of the same span (positional; index may repeat)."""
    f = d[GROUP + ["t0"]].reset_index(drop=True).assign(_e=e, _i=np.arange(len(d)))
    f = f.sort_values(GROUP + ["t0"])
    f["_m"] = f.groupby(GROUP, sort=False)._e.transform(lambda v: v.rolling(k, min_periods=1).mean())
    out = np.empty(len(d))
    out[f._i.to_numpy()] = f._m.to_numpy()
    return out


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    data = prepare(a.tag, a.window, "global")
    rows = []
    for c, d in data.items():
        con = d.construct[d.role == "cond"].iloc[0]
        for s in ("I", "HR"):
            col = f"dep_{s}"
            null = null_sample(data, c, col)
            x = d[col].to_numpy(float)
            ok = np.isfinite(x)
            ev = {"BF": bf_fn(null)(x), "CE": ce_fn(null)(x)}
            ev["BF4"] = rolling_mean(d, ev["BF"])
            ev["CE4"] = rolling_mean(d, ev["CE"])
            q90, q99 = np.quantile(null, [0.9, 0.99])
            y = d.target.to_numpy() > 0
            for m, e in ev.items():
                r = {"corpus": c, "construct": con, "score": s, "evidence": m}
                for k in KS:
                    r[f"rest>={k:g}"] = float(np.mean(e[ok & ~y] >= k))
                    r[f"task>={k:g}"] = float(np.mean(e[ok & y] >= k))
                r["rest_mean_e"] = float(np.mean(e[ok & ~y]))
                rows.append(r)
            rows.append({"corpus": c, "construct": con, "score": s, "evidence": "conformal q90/q99",
                         "rest>=3": float(np.mean(x[ok & ~y] >= q90)), "task>=3": float(np.mean(x[ok & y] >= q90)),
                         "rest>=20": float(np.mean(x[ok & ~y] >= q99)), "task>=20": float(np.mean(x[ok & y] >= q99))})
    t = pd.DataFrame(rows)
    num = [c for c in t.columns if c not in ("corpus", "construct", "score", "evidence")]
    agg = t.groupby(["construct", "score", "evidence"])[num].mean().reset_index()
    L = [f"# Evidence-based scoring (Bayes factors / conformal e-values), tag {a.tag}, W = {a.window} s\n",
         "Bands: e < 3 rest-like; 3-20 positive; 20-150 strong; >= 150 very strong. Guaranteed rest rates "
         "<= 0.333 / 0.050 / 0.0067 (Markov). 'conformal q90/q99' = the population-conformal bands of scoring_v2 "
         "(Medium / High) for comparison, reported in the >=3 / >=20 columns.\n",
         "## Means over corpora\n", md_table(agg), "\n## Per corpus\n", md_table(t)]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
