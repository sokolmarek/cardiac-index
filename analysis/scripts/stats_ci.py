"""Statistical hardening: hierarchical bootstrap CIs, paired superiority tests, ECG-PPG equivalence.

1. Per-person AUROC (rest vs primary construct; folds averaged within person) for the index and comparators.
2. Headline mean = mean over corpora of the mean over persons. 95 % CI by a two-level bootstrap (corpora with
   replacement, then persons within each drawn corpus), B = 2000; the same draws give CIs of the paired differences
   index - comparator and P(diff <= 0).
3. Per corpus: Wilcoxon signed-rank test of the per-person difference (index - comparator), Holm-corrected within
   comparator; count of corpora with a significant win / loss.
4. Device equivalence: persons recorded with chest ECG and finger/wrist PPG simultaneously; per-person AUROC
   difference; two one-sided tests (TOST, margin 0.05) on the pooled paired differences.

    python scripts/stats_ci.py --tag stream --window 30 [--scale-mode global] [--out FILE]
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
import xeval as X  # noqa: E402
from eval_suite import md_table  # noqa: E402

INDEX = "I_KSA"
COMPS = ["H_HR", "H_HRmed", "H_absHR", "H_dep2", "H_dep4", "H_HRV"]


def person_aucs(tag, W, first_channel=True, scores=None):
    scores = scores or [INDEX] + COMPS
    out = []
    for c, cfg in X.CONDS.items():
        if not X.headline(c):
            continue
        df = X.raw(tag, W, c, first_channel)
        if df is None:
            continue
        chans = list(dict.fromkeys(df.channel))
        for ch in chans:
            z = X.load_z(tag, W, c, first_channel=False)
            z = z[z.channel == ch]
            con = cfg["primary"][0]
            full = X.all_cands(z)
            d = X.detection(z, con)
            if d.y.nunique() < 2:
                continue
            pos = z.index.get_indexer(d.index)
            keys = d.groupby(X.M.KEYS, sort=False).ngroup()
            meta = d.groupby(X.M.KEYS, sort=False).agg(unit=("unit", "first"), modality=("modality", "first"),
                                                        site=("site", "first"))
            rows = meta.reset_index(drop=True)
            for s in scores:
                a = X.M.unit_aucs(d, np.asarray(full[s])[pos])
                rows[s] = a.reindex(range(len(rows))).to_numpy()
            rows = rows.groupby(["unit", "modality", "site"], as_index=False)[scores].mean()
            out.append(rows.assign(corpus=c, construct=con, channel=ch))
            if first_channel:
                break
    return pd.concat(out, ignore_index=True)


def hier_boot(p: pd.DataFrame, scores, B=2000, seed=0, fixed_corpora=False, cluster: str = "participant"):
    """Two-level bootstrap of the headline mean (mean over corpora of the mean over rows). Within a corpus, whole
    persons are resampled when p carries a `cluster` column (every unit/session of a drawn person comes along);
    otherwise rows. With fixed_corpora=False, dataset families (xeval.FAMILY: CLARE with CL-Drive, the AdVitam
    experiments) are resampled as blocks, so corpora that share people or a lab are never treated as independent."""
    rng = np.random.default_rng(seed)
    corp = {}
    for c, g in p.groupby("corpus"):
        v = g[scores].to_numpy(float)
        if cluster in g:
            lab = pd.factorize(g[cluster].astype(str))[0]
            fin = np.isfinite(v)
            S = np.zeros((lab.max() + 1, len(scores)))
            N = np.zeros_like(S)
            np.add.at(S, lab, np.where(fin, v, 0.0))
            np.add.at(N, lab, fin)
            corp[c] = (S, N)
        else:
            fin = np.isfinite(v)
            corp[c] = (np.where(fin, v, 0.0), fin.astype(float))
    names = list(corp)
    fam_of = [X.family(c) for c in names]
    fam_members = [[j for j, f in enumerate(fam_of) if f == u] for u in dict.fromkeys(fam_of)]
    draws = np.empty((B, len(scores)))
    for b in range(B):
        if fixed_corpora:
            cs = np.arange(len(names))
        else:
            pick = rng.integers(0, len(fam_members), len(fam_members))
            cs = np.concatenate([fam_members[k] for k in pick])
        means = []
        for i in cs:
            S, N = corp[names[i]]
            idx = rng.integers(0, len(S), len(S))
            with np.errstate(invalid="ignore", divide="ignore"):
                means.append(S[idx].sum(0) / N[idx].sum(0))
        draws[b] = np.nanmean(means, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        point = np.nanmean([corp[n][0].sum(0) / corp[n][1].sum(0) for n in names], axis=0)
    return point, draws


def holm(pv):
    pv = np.asarray(pv, float)
    order = np.argsort(pv)
    adj = np.empty_like(pv)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(pv) - k) * pv[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="stream")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--scale-mode", default="global")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    X.M.SCALE_MODE = a.scale_mode
    scores = [INDEX] + COMPS
    p = person_aucs(a.tag, a.window, True, scores)
    L = [f"# Statistical hardening — tag {a.tag}, W = {a.window} s, {a.scale_mode} scale\n",
         "Per-person AUROC; headline mean = mean over corpora of person means. 95 % CIs: two-level bootstrap "
         f"(corpora, then persons), B = {a.B}.\n"]
    for con, g in p.groupby("construct"):
        point, draws = hier_boot(g, scores, a.B)
        rows = []
        for j, s in enumerate(scores):
            r = {"score": s, "mean": point[j], "ci_lo": np.percentile(draws[:, j], 2.5),
                 "ci_hi": np.percentile(draws[:, j], 97.5)}
            if s != INDEX:
                dd = draws[:, 0] - draws[:, j]
                r |= {"diff": point[0] - point[j], "diff_lo": np.percentile(dd, 2.5),
                      "diff_hi": np.percentile(dd, 97.5), "P(diff<=0)": float(np.mean(dd <= 0))}
            rows.append(r)
        _, dfix = hier_boot(g, scores, a.B, seed=1, fixed_corpora=True)
        for j, r in enumerate(rows):
            if r["score"] != INDEX:
                dd = dfix[:, 0] - dfix[:, j]
                r |= {"diff_lo_fixedC": np.percentile(dd, 2.5), "diff_hi_fixedC": np.percentile(dd, 97.5),
                      "P_fixedC": float(np.mean(dd <= 0))}
        L += [f"\n## {con} ({g.corpus.nunique()} corpora, {len(g)} persons)\n",
              "(diff_lo/hi, P: corpora and persons resampled; *_fixedC: these corpora fixed, persons resampled)\n",
              md_table(pd.DataFrame(rows))]
        # per-corpus Wilcoxon, Holm within comparator
        per = []
        for s in COMPS:
            pvs, wins = [], []
            for c, gc in g.groupby("corpus"):
                d = (gc[INDEX] - gc[s]).dropna()
                if len(d) >= 6 and (d != 0).any():
                    pv = stats.wilcoxon(d).pvalue
                    pvs.append(pv)
                    wins.append(np.sign(d.median()))
            adj = holm(pvs) if pvs else []
            per.append({"comparator": s, "corpora": len(pvs),
                        "index_sig_better": int(sum((q < 0.05) and (w > 0) for q, w in zip(adj, wins))),
                        "index_sig_worse": int(sum((q < 0.05) and (w < 0) for q, w in zip(adj, wins))),
                        "index_median_better": int(sum(w > 0 for w in wins))})
        L += ["\nPer-corpus paired Wilcoxon (index - comparator over persons, Holm within comparator):\n",
              md_table(pd.DataFrame(per))]
    # device equivalence
    pa = person_aucs(a.tag, a.window, False, [INDEX, "H_HR", "H_absHR", "H_dep4"])
    rows, diffs = [], {s: [] for s in [INDEX, "H_HR", "H_absHR", "H_dep4"]}
    for c, g in pa.groupby("corpus"):
        if g.modality.nunique() < 2 or "ecg" not in set(g.modality):
            continue
        ecg = g[g.modality == "ecg"].set_index("unit")
        for ch, gp in g[g.modality == "ppg"].groupby("channel"):
            gp = gp.set_index("unit")
            common = ecg.index.intersection(gp.index)
            if len(common) < 5:
                continue
            r = {"corpus": c, "ppg_channel": ch, "site": gp.site.iloc[0], "persons": len(common)}
            for s in diffs:
                d = (gp.loc[common, s] - ecg.loc[common, s].groupby(level=0).mean()).dropna()
                diffs[s] += list(d)
                r[f"{s} ppg-ecg"] = float(d.mean())
            rows.append(r)
    if rows:
        L += ["\n## ECG vs PPG in the same persons (per-person AUROC difference, PPG - ECG)\n", md_table(pd.DataFrame(rows))]
        eq = []
        for s, d in diffs.items():
            d = np.asarray(d)
            m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            p_lo = 1 - stats.t.cdf((m + 0.05) / se, len(d) - 1)
            p_hi = stats.t.cdf((m - 0.05) / se, len(d) - 1)
            eq.append({"score": s, "pairs": len(d), "mean_diff": m, "ci90_lo": m - stats.t.ppf(0.95, len(d) - 1) * se,
                       "ci90_hi": m + stats.t.ppf(0.95, len(d) - 1) * se, "TOST_p": max(p_lo, p_hi)})
        L += ["\nEquivalence (TOST, margin ±0.05 AUROC; equivalent if TOST_p < 0.05):\n", md_table(pd.DataFrame(eq))]
    txt = "\n".join(L)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
