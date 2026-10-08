"""Iteration 8: the states beyond load and stress - affect (eustress / distress, boredom, calm), drowsiness and
improvement - on the rest-centred window scores (I, D, S, ΔHR, ΔRMSSD).

A. CASE (30 persons, eight videos in random order: boring, relaxed, amusing, scary; continuous joystick valence and
   arousal at 20 Hz): position of each video category; within-person association of the window scores with the
   momentary valence and arousal, across all video windows and within video (video means removed).
B. K-EmoCon (debate; 5-s annotations of the debater's own felt affect: arousal, valence, boredom, concentration,
   frustration, nervousness, and the aggregated external raters): within-person association over debate windows.
C. DMDT_EXP4 (63 drivers, 2 x 30-min monotonous automated drives, between-person sleep condition: alert >= 7 h vs
   drowsy < 6 h; KSS sleepiness before and after): time-on-task course of the scores, by sleep group; relation of the
   course to the change in KSS.
D. VerBIO (53 persons, up to 10 public-speaking sessions over two weeks, relaxation baseline on the four study days,
   continuous third-party perceived-stress rating during the talk): the talk response across sessions (improvement),
   its relation to the session's state-anxiety score, and the within-talk association with rated stress.

Within-person associations are Spearman correlations computed per person (windows) and averaged over persons, with
persons resampled for intervals.

    python scripts/iter8_affect.py
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
warnings.simplefilter("ignore")
import iter7_common as C  # noqa: E402

STORE = REPO / "data/processed"
SC = ["I", "D", "S", "H_HR", "dRMSSD"]
E = [f"e_{s}" for s in SC]
OUT8 = REPO / "reports/benchmark/iter8"
B = 1000


def scored(W: int, corpus: str, roles=("cond",)) -> pd.DataFrame:
    """Rest-centred scores; units without any held-out rest (K-EmoCon: 90-s baseline, all of it used for calibration)
    are centred on their calibration windows instead (within-person associations do not depend on the centre)."""
    import iter8_map as MAP
    w = C.windows(W)
    w = w[w.corpus == corpus].copy()
    w["dRMSSD"] = -w.H_RMSSD
    w = C.rest_centre(w, SC, fallback=True)
    cc = MAP.calib_centre(w, SC)
    for e in E:
        w[e] = w[e].fillna(cc[e])
    w = w[w.role.isin(roles)]
    t = C.attach(w, C.spans(), W)
    return C.fold_mean(t, E, extra=["participant", "span_id", "t_on"])


def boot(v: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    dr = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.quantile(dr, .025)), float(np.quantile(dr, .975))


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def within_corr(df: pd.DataFrame, xs: list[str], ys: list[str], group: str = "participant", min_n: int = 8,
                demean: str | None = None) -> dict:
    """Spearman per person between each score and each label, averaged over persons (persons resampled)."""
    out = {}
    for y in ys:
        for x in xs:
            r = []
            for _, g in df.groupby(group):
                g = g[[x, y] + ([demean] if demean else [])].dropna()
                if demean:
                    g = g.assign(**{x: g[x] - g.groupby(demean)[x].transform("mean"),
                                    y: g[y] - g.groupby(demean)[y].transform("mean")})
                if len(g) < min_n or g[y].nunique() < 2 or g[x].nunique() < 2:
                    continue
                r.append(spearmanr(g[x], g[y]).statistic)
            if len(r) >= 5:
                out[f"{x}~{y}"] = (*boot(np.array(r)), len(r))
    return out


def print_corr(title: str, d: dict):
    print(title)
    for k, v in d.items():
        print(f"   {k:28s} rho {fmt(v[:3])}  persons {v[3]}")


def rec_labels(corpus: str, rec: str) -> pd.DataFrame:
    d = STORE / corpus / "signals" / rec
    lab = pd.read_parquet(d / "labels.parquet")
    ev = pd.read_parquet(d / "events.parquet")
    x = lab.merge(ev[["event_id", "onset_s", "offset_s", "kind", "label_a"]], on="event_id", how="left")
    x["value"] = pd.to_numeric(x.value, errors="coerce")
    return x


def window_mean(t_s: np.ndarray, v: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    o = np.argsort(t_s)
    t_s, v = t_s[o], v[o]
    cs = np.r_[0, np.cumsum(v)]
    a, b = np.searchsorted(t_s, t0), np.searchsorted(t_s, t1)
    n = b - a
    return np.where(n > 0, (cs[b] - cs[a]) / np.maximum(n, 1), np.nan)


def case(res: dict):
    W = 10
    t = scored(W, "CASE")
    t["cat"] = t.name.str.split("-").str[0]
    per = t.groupby(["participant", "cat"])[E].mean().unstack("cat")
    out = {"position": {}, "contrasts": {}}
    print("\n== A. CASE: mean rest-centred position per video category (rest = blue screens between videos)")
    print(pd.DataFrame({c: per.xs(c, axis=1, level=1).mean() for c in ["relaxed", "boring", "amusing", "scary"]})
          .round(2).to_string())
    for c in ["relaxed", "boring", "amusing", "scary"]:
        out["position"][c] = {s: fmt(boot(per[(f"e_{s}", c)].to_numpy())) for s in SC}
    for a, b in (("boring", "relaxed"), ("amusing", "relaxed"), ("scary", "relaxed"), ("scary", "amusing"),
                 ("boring", "amusing")):
        out["contrasts"][f"{a}-{b}"] = {s: fmt(boot((per[(f"e_{s}", a)] - per[(f"e_{s}", b)]).to_numpy()))
                                        for s in SC}
    for k, v in out["contrasts"].items():
        print(f"   {k:16s} " + "  ".join(f"{s}: {x}" for s, x in v.items()))
    # continuous joystick annotation
    rows = []
    for rec, g in t.groupby("rec"):
        x = rec_labels("CASE", rec)
        for it in ("valence", "arousal"):
            xi = x[x["item"] == it].dropna(subset=["onset_s", "value"])
            g = g.assign(**{it: window_mean(xi.onset_s.to_numpy(), xi.value.to_numpy(), g.t0.to_numpy(),
                                            g.t0.to_numpy() + W)})
        rows.append(g)
    tt = pd.concat(rows)
    c_all = within_corr(tt, E, ["arousal", "valence"])
    c_vid = within_corr(tt, E, ["arousal", "valence"], demean="name")
    print_corr("   within person, all video windows:", c_all)
    print_corr("   within person and video (video means removed):", c_vid)
    out["continuous_all"], out["continuous_within_video"] = c_all, c_vid
    res["CASE"] = out


def kemocon(res: dict):
    W = 10
    t = scored(W, "K-EmoCon")
    t = t[t.name == "debate"]
    rows = []
    items = ["arousal", "valence", "boredom", "concentration", "frustration", "nervous", "confusion", "delight"]
    for rec, g in t.groupby("rec"):
        x = rec_labels("K-EmoCon", rec)
        x = x[x["item"].astype(str).str.contains(r"^(self|aggregated_external)\.", regex=True)]
        m = x["item"].str.extract(r"^(\w+)\.(\w+)\[(\d+)\]$")
        x = x.assign(src=m[0], it=m[1], k=pd.to_numeric(m[2]))
        x = x.dropna(subset=["k"])
        x["t_mid"] = x.onset_s + (x.k - 0.5) * 5.0
        # BROMP states are recorded as presence (1) only: absent bins are missing; fill them with 0 on the bin grid of
        # the same source's arousal track
        full = []
        for src, xs in x.groupby("src"):
            grid = xs[xs.it == "arousal"][["k", "t_mid"]].drop_duplicates("k")
            for it in ("boredom", "concentration", "frustration", "confusion", "delight"):
                xi = xs[xs.it == it][["k", "value"]]
                f = grid.merge(xi, on="k", how="left").fillna({"value": 0.0})
                full.append(f.assign(src=src, it=it))
        x = pd.concat([x[~x.it.isin(["boredom", "concentration", "frustration", "confusion", "delight"])]] + full)
        for (src, it), xi in x.groupby(["src", "it"]):
            if it not in items:
                continue
            g = g.assign(**{f"{src}_{it}": window_mean(xi.t_mid.to_numpy(), xi.value.to_numpy(), g.t0.to_numpy() - 2.5,
                                                       g.t0.to_numpy() + W + 2.5)})
        rows.append(g)
    tt = pd.concat(rows)
    labs = [c for c in tt.columns if c.startswith(("self_", "aggregated_external_"))]
    print(f"\n== B. K-EmoCon debate: {tt.participant.nunique()} persons, {len(tt)} windows; label prevalence/mean:")
    print(tt[labs].mean().round(2).to_dict())
    cc = within_corr(tt, ["e_I", "e_S", "e_D", "e_H_HR"], labs, min_n=8)
    print_corr("   within person over debate windows:", cc)
    res["K-EmoCon"] = {"within": cc, "persons": int(tt.participant.nunique())}


def dmdt4(res: dict):
    W = 30
    t = scored(W, "DMDT_EXP4")
    meta = []
    for rec in t.rec.unique():
        x = rec_labels("DMDT_EXP4", rec)
        v = x.set_index("item").value
        kss_post = [v.get(k) for k in ("KSS_1", "KSS_2") if k in v]
        meta.append({"rec": rec, "sleep": v.get("participant_sleep_condition"), "kss0": v.get("KSS_0"),
                     "kss_post": np.nanmean(kss_post) if kss_post else np.nan,
                     "kss_b": np.nanmean([v.get(k) for k in ("KSS_B_1", "KSS_B_2") if k in v])})
    meta = pd.DataFrame(meta)
    t = t.merge(meta, on="rec", how="left")
    t["bin"] = np.minimum(t.t_on // 300, 5)
    per = t.groupby(["participant", "sleep", "bin"])[E].mean().reset_index()
    print("\n== C. DMDT_EXP4: rest-centred course over the 30-min monotonous drives (5-min bins, both drives), by sleep "
          "group (1 alert >= 7 h, 2 drowsy < 6 h)")
    tab = per.groupby(["sleep", "bin"])[E].mean().round(2)
    print(tab.to_string())
    out = {"course": tab.reset_index().to_dict("records")}
    # within-person slope per 10 min over the drive, both scenarios pooled
    sl = []
    for (p, sleep), g in t.groupby(["participant", "sleep"]):
        x = g.t_on.to_numpy() / 600.0
        row = {"participant": p, "sleep": sleep}
        for e in E:
            y = g[e].to_numpy()
            ok = np.isfinite(y)
            if ok.sum() > 10:
                xx = x[ok] - x[ok].mean()
                row[e] = float((xx * (y[ok] - y[ok].mean())).sum() / (xx ** 2).sum())
        sl.append(row)
    sl = pd.DataFrame(sl).merge(meta.assign(participant=t.groupby("rec").participant.first().reindex(meta.rec).values)
                                [["participant", "kss0", "kss_post", "kss_b"]], on="participant", how="left")
    out["slope_per_10min"] = {}
    for grp, g in list(sl.groupby("sleep")) + [("all", sl)]:
        out["slope_per_10min"][str(grp)] = {e: fmt(boot(g[e].to_numpy())) for e in E}
        print(f"   slope per 10 min, sleep={grp} ({len(g)} persons): " +
              "  ".join(f"{e[2:]}: {out['slope_per_10min'][str(grp)][e]}" for e in E))
    d = sl.assign(dkss=sl.kss_post - sl.kss0)
    print("   KSS before / after (mean):", d.groupby("sleep")[["kss0", "kss_post"]].mean().round(2).to_dict())
    rows = {}
    for e in E:
        ok = d[[e, "dkss"]].dropna()
        rho = spearmanr(ok[e], ok.dkss).statistic
        rng = np.random.default_rng(4)
        dr = [spearmanr(*ok.to_numpy()[rng.integers(0, len(ok), len(ok))].T).statistic for _ in range(B)]
        rows[e] = f"{rho:+.3f} [{np.nanquantile(dr, .025):+.3f}, {np.nanquantile(dr, .975):+.3f}] n={len(ok)}"
    print("   between persons: Spearman of the drive slope with the KSS rise (after - before):", rows)
    out["slope_vs_kss_rise"] = rows
    # between groups: drowsy - alert difference in slope and in mean level
    lv = t.groupby(["participant", "sleep"])[E].mean().reset_index()
    diff = {}
    for e in E:
        a, b = lv[lv.sleep == 2][e].to_numpy(), lv[lv.sleep == 1][e].to_numpy()
        rng = np.random.default_rng(6)
        dr = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
        diff[e] = f"{a.mean() - b.mean():+.2f} [{np.quantile(dr, .025):+.2f}, {np.quantile(dr, .975):+.2f}]"
    print("   drowsy - alert, mean level over the drives:", diff)
    out["drowsy_minus_alert_level"] = diff
    res["DMDT_EXP4"] = out


def verbio(res: dict):
    W = 30
    t = scored(W, "VerBIO")
    t = t[t.name == "PPT"]
    sess = {}
    for rec in t.rec.unique():
        rj = json.loads((STORE / "VerBIO" / "signals" / rec / "recording.json").read_text())
        p = [f["path"] for f in rj.get("raw_files", [])]
        m = re.search(r"VerBIO_v2/(PRE|POST|TEST\d\d)/", " ".join(p))
        sess[rec] = m.group(1) if m else None
    t["session"] = t.rec.map(sess)
    order = {"PRE": 0, **{f"TEST{i:02d}": i for i in range(1, 9)}, "POST": 9}
    t["k"] = t.session.map(order)
    # session-level scores and continuous rated stress
    lab_rows, win_rows = [], []
    for rec, g in t.groupby("rec"):
        x = rec_labels("VerBIO", rec)
        v = x.dropna(subset=["value"])
        sc = v[v["item"].isin(["STAI State Score", "Post Presentation Performance Score", "State Anxiety Enthusiasm Score",
                               "CAI State Score"])].set_index("item").value
        lab_rows.append({"rec": rec, **sc.to_dict()})
        f = v[v["item"] == "Fused"]
        if len(f):
            win_rows.append(g.assign(fused=window_mean(f.onset_s.to_numpy(), f.value.to_numpy(), g.t0.to_numpy(),
                                                       g.t0.to_numpy() + W)))
    per = t.groupby(["participant", "unit", "rec", "session", "k"])[E].mean().reset_index()
    per = per.merge(pd.DataFrame(lab_rows), on="rec", how="left")
    # the relaxation baseline exists only on the four study days (PRE, TEST01, TEST05, POST); other sessions borrow the
    # participant's first one (another day), so the clean improvement contrasts use own-day references only:
    # PRE -> POST (real audience, two weeks and eight VR talks apart) and TEST01 -> TEST05 (first VR talk of days 2, 3)
    own = per[per.session.isin(["PRE", "TEST01", "TEST05", "POST"])]
    pv = own.pivot_table(index="participant", columns="session", values=E + ["STAI State Score"])
    clean = {}
    for a, b in (("PRE", "POST"), ("TEST01", "TEST05")):
        cols = [c for c in E + ["STAI State Score"] if (c, a) in pv and (c, b) in pv]
        d = pd.DataFrame({c: pv[(c, b)] - pv[(c, a)] for c in cols}).dropna(subset=["e_I"])
        clean[f"{b}-{a}"] = {c: fmt(boot(d[c].dropna().to_numpy())) for c in cols}
        clean[f"{b}-{a}"]["persons"] = int(len(d))
        clean[f"{b}-{a}"]["share_decreasing_I"] = float((d.e_I < 0).mean())
        clean[f"{b}-{a}"]["share_decreasing_HR"] = float((d.e_H_HR < 0).mean())
        print(f"   own-day reference, {b} - {a} ({len(d)} persons):", clean[f"{b}-{a}"])
    print(f"\n== D. VerBIO: {per.participant.nunique()} persons, {len(per)} talks; mean rest-centred talk response per "
          f"session")
    print(per.groupby("k")[E + ["STAI State Score"]].mean().round(2).to_string())
    out = {"own_day_contrasts": clean}
    sl = []
    for p, g in per.groupby("participant"):
        if g.k.nunique() < 4:
            continue
        x = g.k - g.k.mean()
        sl.append({"participant": p, **{e: float((x * (g[e] - g[e].mean())).sum() / (x ** 2).sum()) for e in E},
                   "stai": float((x * (g["STAI State Score"] - g["STAI State Score"].mean())).sum() / (x ** 2).sum())
                   if g["STAI State Score"].notna().all() else np.nan})
    sl = pd.DataFrame(sl)
    out["slope_per_session"] = {e: fmt(boot(sl[e].to_numpy())) for e in E + ["stai"]}
    print(f"   within-person slope per session ({len(sl)} persons with >= 4 talks):", out["slope_per_session"])
    cc = within_corr(per, E, ["STAI State Score", "Post Presentation Performance Score"], min_n=4)
    print_corr("   within person across sessions: talk response vs session scores", cc)
    out["session_scores"] = cc
    if win_rows:
        ww = pd.concat(win_rows)
        c2 = within_corr(ww, E, ["fused"], group="rec", min_n=6)
        print_corr("   within talk: window score vs third-party perceived stress (Fused), per talk", c2)
        out["within_talk_rated_stress"] = c2
    res["VerBIO"] = out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["case", "kemocon", "dmdt4", "verbio"])
    a = ap.parse_args()
    res = json.loads((OUT8 / "affect.json").read_text()) if (OUT8 / "affect.json").exists() else {}
    for f in [globals()[n] for n in a.parts]:
        try:
            f(res)
        except Exception as ex:  # keep the other analyses running; report the failure
            print(f"!! {f.__name__} failed: {ex!r}")
            raise
    OUT8.mkdir(parents=True, exist_ok=True)
    (OUT8 / "affect.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
