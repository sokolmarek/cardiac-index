"""Post hoc analyses on MIST, added after the planned evaluation had been read (see external/README.md).

    python scripts/ext_posthoc.py W      (W = 30 or 60)

1. Ablation of I+ (J in this code): which term carries the gain over I, on MIST and on the development datasets.
2. Random forest on the eight personally referenced HRV changes, trained on every development dataset of the matching
   construct with the settings of iter12_ml.py and tested once on MIST.
"""
from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit

import ext_validation as E
from ext_report import auc_units, boot, ci, compare

HRV = ["hrv_hr", "hrv_hr_med", "hrv_rmssd", "hrv_sdnn", "hrv_sd1", "hrv_sd2", "hrv_sd1_sd2", "hrv_baevsky"]
TERMS = ["base", "reversal", "pattern", "rate"]


def assemble(I, h, f, t, D):
    """J and its reduced forms from the prototype's terms."""
    base = np.arcsinh(I / np.sqrt(3))
    q = {"base": base, "reversal": np.maximum(0, np.tanh(6 * t)), "pattern": 4 * D, "rate": np.clip((h - 2) / 4, 0, 2)}
    act = np.maximum(np.minimum(np.maximum(h / 22, 2 * f), 10 * t), np.minimum(h / 40, 2 + 10 * t))
    damp = lambda L: L - expit(10 * (act - 1)) * np.maximum(0, L - 2)  # noqa: E731
    out = {"J": damp(sum(q.values()))}
    for k in TERMS:
        out[f"J without {k}"] = damp(sum(v for n, v in q.items() if n != k))
    out["J without attenuation"] = sum(q.values())
    out["I + rate"] = base + q["rate"]
    out["I + reversal"] = base + q["reversal"]
    out["I + pattern"] = base + q["pattern"]
    out["pattern only"] = q["pattern"]
    out["reversal only"] = np.tanh(6 * t)
    return pd.DataFrame(out)


def _tj(a):
    return E.terms(*a)


def mist(W):
    E.frozen_mode()
    A, R = E._const((W, "MIST"))
    with E.mp.Pool(E.WORKERS) as pool:
        res = pool.map(E._unit_windows, [j[:4] + ((W,), j[5]) for j in E.jobs_mist()], chunksize=2)
        raw = pd.DataFrame([r for _, rr, _ in res for r in rr[W]])
        raw["level"] = pd.to_numeric(raw.level, errors="coerce")
        E.X.scale_const, E.RS.rest_const = (lambda *_: A), (lambda *_: R)
        s = E.score_raw(raw, W, "MIST", A)
        E.M.FIXED_SCALE = A
        s[HRV] = E.M.standardise(raw, scale_mode="fixed")[HRV].to_numpy()
        blocks = {u: b for u, _, b in res}
        parts = [g.index.to_numpy() for _, g in s.groupby(["unit", "fold"], sort=False)]
        tv = pool.map(_tj, [(s.loc[i], blocks[s.unit[i[0]]][int(s.fold[i[0]])], W) for i in parts], chunksize=4)
    s[E.TERMS] = np.nan
    for i, v in zip(parts, tv):
        s.loc[i, E.TERMS] = v
    ref = pd.read_parquet(E.ROOT / f"MIST_W{W}.parquet")
    a = assemble(s.I, s.dh, s.df, s.drho, s.dpattern)
    ok = s.role != "calib_fit"
    assert np.nanmax(np.abs(a.J[ok] - ref.J[ok])) < 1e-9 and (s.I[ok] - ref.I[ok]).abs().max() < 1e-9
    return pd.concat([s, a], axis=1)


def forest(W):
    """Development training sets in the frame that a new dataset gets (all development constants)."""
    import iter12_ml as L
    E.frozen_mode()
    models = {}
    for con in ("load", "stress"):
        tr = {}
        for c, cfg in E.X.CONDS.items():
            if E.X.headline(c) and cfg["primary"][0] == con:
                z = E.X.load_z(E.P.TAG, W, c, frame="MIST")
                if z is not None:
                    d = E.X.detection(z, con).reset_index(drop=True)
                    if d.y.nunique() == 2:
                        tr[c] = d
        d, w, _ = L.cap_training(tr, "RF")
        x = d[HRV].replace([np.inf, -np.inf], np.nan)
        med = x.median()
        m = L.estimator("RF").set_params(n_jobs=4)
        models[con] = (m.fit(x.fillna(med), d.y, sample_weight=w * len(w) / w.sum()), med, sorted(tr))
    return models


def development(W):
    """The same terms on the development datasets (ext_validation.py development)."""
    d = pd.read_parquet(E.ROOT / f"development_W{W}.parquet")
    a = assemble(d.I, d.dh, d.df, d.drho, d.dpattern)
    assert np.allclose(a.J, d.J)
    a["I"], a["H_HR"] = d.I, d.H_HR
    s = pd.concat([d[["corpus", "participant", "unit", "channel", "fold", "role", "construct"]], a], axis=1)
    rows = {"load": [], "stress": []}
    for c, g in s.groupby("corpus"):
        con = E.X.CONDS[c]["primary"][0]
        rows[con].append(auc_units(g, list(a), (g.role == "cond") & (g.construct == con), g.role == "rest")[list(a)].mean())
    return {k: pd.concat(v, axis=1).mean(axis=1).to_dict() for k, v in rows.items()}


def main(W):
    warnings.simplefilter("ignore")
    with ThreadPoolExecutor(1) as ex:
        dev = ex.submit(development, W).result()
    models = forest(W)
    s = mist(W)
    names = ["I", "H_HR", "J"] + [c for c in s.columns if c.startswith(("J without", "I +")) or c.endswith(" only")] + ["RF"]
    s["RF"] = np.nan
    out = {"development": dev, "rf_training": {k: v[2] for k, v in models.items()}}
    fin = np.isfinite(s[E.NAMES]).all(axis=1) & s.J.notna()
    for con, ses in (("load", "control"), ("stress", "stress")):
        g = s[s.unit.str.endswith(ses)].copy()
        m, med, _ = models[con]
        g["RF"] = m.predict_proba(g[HRV].replace([np.inf, -np.inf], np.nan).fillna(med))[:, 1]
        k = fin.reindex(g.index)
        out[con] = compare(auc_units(g, names, k & (g.construct == con), k & (g.role == "rest")), names, refs=("I", "J"))
    (E.ROOT / f"posthoc_W{W}.json").write_text(json.dumps(out, indent=1))
    t = pd.DataFrame({"dev load": dev["load"], "dev stress": dev["stress"],
                      "MIST load": {n: v[0] for n, v in out["load"]["auc"].items()},
                      "MIST stress": {n: v[0] for n, v in out["stress"]["auc"].items()}}).reindex(names)
    print(f"W={W}\n" + t.round(4).to_string())
    for con in ("load", "stress"):
        print(con, {k: [round(x, 3) for x in out[con]["diff"][k]] for k in ("J-I + rate", "J-J without pattern", "J-J without rate", "J-RF", "I-RF")})


if __name__ == "__main__":
    main(int(sys.argv[1]))
