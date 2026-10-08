"""Small, predeclared, training-free multimodal analysis on the window tables of a benchmark tag (default paper3/W60).

Run with TMPDIR=runs/tmp python
scripts/iter9_multimodal.py. No source data or existing analysis is modified.
Extraction checkpoints one table per corpus. --reuse skips those checkpoints.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import xeval as X
import rest_scale as RS
from src.cardiac_index import metrics as M
from src.data import tier_s, tier_s_access as A
from src.data.respiration import process_resp_window

TAG, W = "paper3", 60
OUT = Path("runs/iter9_multimodal")
REPORT = REPO / "reports/benchmark/iter9/MULTIMODAL.md"
STORE = REPO / "data/processed"
FEATURES = {"eda_level": 1, "eda_scr": 1, "resp_rate": 1,
            "temperature_level": -1, "temperature_slope": -1, "pupil_log_level": 1}
MODALITIES = {"EDA": ["eda_level", "eda_scr"], "respiration": ["resp_rate"],
              "temperature": ["temperature_level", "temperature_slope"], "pupil": ["pupil_log_level"]}
EDA_CHANNELS = yaml.safe_load((REPO / "configs/benchmark/beat_channels.yaml").read_text())
ID_COLS = ["corpus", "unit", "channel", "fold", "rec", "t0", "role", "construct"]


def append_report(s: str) -> None:
    with REPORT.open("a") as f:
        f.write(s + "\n")


def aligned(value: str) -> bool:
    return value in {"same_hardware_clock", "author_synchronised"} or value.startswith("offset_applied:")


def select_channels(corpus: str, meta: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Selection depends only on channel metadata, never labels or responses."""
    choices, audit = {}, []
    groups = {k: g for k, g in meta.groupby("channel_id", sort=True)}
    eda = EDA_CHANNELS.get(corpus + "__eda")
    for modality in MODALITIES:
        candidates = []
        for ch, g in groups.items():
            r = g.iloc[0]
            match = ((modality == "EDA" and ch == eda)
                     or (modality == "respiration" and r.kind == "resp")
                     or (modality == "temperature" and r.kind == "skt")
                     or (modality == "pupil" and "pupil" in ch.lower()))
            if not match:
                continue
            present = g[g.channel_state == "present"]
            usable = present[present.alignment_status.map(aligned)]
            reason = "eligible"
            if present.empty:
                reason = "no present segment"
            elif usable.empty:
                reason = "unaligned"
            elif modality == "temperature" and not ("°C" in str(r.units) or "degC" in str(r.units)):
                reason = "temperature units unverified"
            elif modality == "respiration" and r.tier_kind == "derived_1hz" and "breaths/min" not in str(r.units):
                reason = "derived rate units unverified"
            row = {"corpus": corpus, "modality": modality, "channel": ch,
                   "units": str(r.units), "tier_kind": str(r.tier_kind), "reason": reason,
                   "segments": len(g), "aligned_present_segments": len(usable)}
            audit.append(row)
            if reason == "eligible":
                # Fixed anatomical/channel priority. Left eye is always preferred.
                priority = (0 if ch.startswith("chest") else 1,
                            0 if ch.endswith("_l") or ch.endswith("_abdom_hx") else 1, ch)
                candidates.append((priority, ch, usable))
        if candidates:
            _, ch, rows = sorted(candidates, key=lambda v: v[0])[0]
            choices[modality] = (ch, rows)
    for row in audit:
        row["selected"] = choices.get(row["modality"], (None,))[0] == row["channel"]
    return choices, audit


def read_channel(root: Path, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Read only the chosen signal with legal Tier S recording-clock axes.

    Avoid read_recording, which eagerly opens every channel and label table.
    The time-axis legality checks are the existing access layer's checks.
    """
    records = []
    for row in rows.to_dict("records"):
        row["release_processing"] = list(row["release_processing"])
        row["mask_codes_present"] = list(row["mask_codes_present"])
        records.append(tier_s.ChannelRecord(**row))
    rec = SimpleNamespace(channels=records, timestamps={})
    ts, xs = [], []
    for r in records:
        stem = root / f"{r.channel_id}.{r.segment_id}"
        tp = Path(str(stem) + ".t.npy")
        if tp.exists():
            # Gaze can have thousands of tiny segments. Ordinary loads close
            # each file immediately rather than retaining one mmap per segment.
            rec.timestamps[(r.channel_id, r.segment_id)] = np.load(tp, allow_pickle=False)
        t = A.channel_time_axis(rec, r.channel_id, r.segment_id)
        x = np.asarray(np.load(str(stem) + ".npy", mmap_mode="r", allow_pickle=False), float).reshape(-1)
        mask = np.load(str(stem) + ".mask.npy", mmap_mode="r", allow_pickle=False).reshape(len(x), -1)
        x = np.where(np.all(mask == 0, axis=1) & np.isfinite(x), x, np.nan)
        if len(t) != len(x) or not np.isfinite(t).all() or (np.diff(t) < 0).any():
            raise ValueError("invalid or nonmonotone time axis")
        ts.append(t)
        xs.append(x)
    t, x = np.concatenate(ts), np.concatenate(xs)
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    # Duplicate samples would otherwise inflate coverage. Keep the first.
    unique = np.r_[True, np.diff(t) > 0]
    t, x = t[unique], x[unique]
    dt = np.diff(t)
    fs = float(1 / np.median(dt[dt > 0])) if (dt > 0).any() else np.nan
    return t, x, fs


def respiration_grid(t: np.ndarray, x: np.ndarray, fs: float):
    """10 Hz block means before filtering, preserving missing blocks."""
    start = np.floor(t[0] * 10) / 10
    bins = np.floor((t - start) * 10 + 1e-7).astype(int)
    ok = np.isfinite(x)
    count = np.bincount(bins[ok], minlength=int(bins.max()) + 1)
    sums = np.bincount(bins[ok], weights=x[ok], minlength=len(count))
    y = np.full(len(count), np.nan)
    good = count >= max(1, 0.7 * fs / 10)
    y[good] = sums[good] / count[good]
    return start + (np.arange(len(y)) + 0.5) / 10, y, 10.0


def valid_window(t: np.ndarray, x: np.ndarray, fs: float, t0: float,
                 max_gap: float = 2.0) -> tuple[np.ndarray, np.ndarray] | None:
    i, j = np.searchsorted(t, [t0, t0 + W])
    tw, v = t[i:j], x[i:j]
    good = np.isfinite(v)
    if not np.isfinite(fs) or good.sum() < 0.7 * W * fs:
        return None
    tv = tw[good]
    if len(tv) < 3 or tv[-1] - tv[0] + 1 / fs < 0.7 * W:
        return None
    gaps = np.diff(np.r_[t0, tv, t0 + W])
    if np.max(gaps) > max_gap + 1 / fs + 1e-6:
        return None
    return tw, v


def extract_corpus(corpus: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = X.raw(TAG, W, corpus).reset_index(drop=True)
    out = raw[ID_COLS].copy()
    for feat in FEATURES:
        out[feat] = raw[feat].to_numpy(float) if feat in {"eda_level", "eda_scr"} and feat in raw else np.nan
    inventory, errors = [], []
    for rel, g in raw.groupby("rec", sort=False):
        root = STORE / corpus / "signals" / rel
        meta = pd.read_parquet(root / "channels.parquet")
        selected, audit = select_channels(corpus, meta)
        inventory.extend(dict(r, rec=rel) for r in audit)
        if "EDA" not in selected:
            out.loc[g.index, ["eda_level", "eda_scr"]] = np.nan
        # Features are independent of fold and role. Cache each physical window.
        starts = g.t0.unique()
        for modality, (ch, rows) in selected.items():
            out.loc[g.index, modality + "_channel"] = ch
            try:
                t, x, fs = read_channel(root, rows)
                derived = str(rows.iloc[0].tier_kind) == "derived_1hz"
                if modality == "temperature":
                    x[(x < 10) | (x > 45)] = np.nan
                elif modality == "pupil":
                    x[x <= 0] = np.nan
                elif modality == "respiration":
                    if derived:
                        x[(x < 4) | (x > 40)] = np.nan
                    else:
                        t, x, fs = respiration_grid(t, x, fs)
                values = {}
                for t0 in starts:
                    sl = valid_window(t, x, fs, t0, 0.5 if modality == "respiration" and not derived else 2.0)
                    if sl is None:
                        values[t0] = [np.nan] * len(MODALITIES[modality])
                        continue
                    tw, v = sl
                    if modality == "EDA":
                        # EDA values come only from the unchanged benchmark.
                        values[t0] = [1.0, 1.0]
                    elif modality == "temperature":
                        good = np.isfinite(v)
                        a, b = tw[good], v[good]
                        a = a - a.mean()
                        values[t0] = [float(np.mean(b)), float(np.dot(a, b - b.mean()) / np.dot(a, a))]
                    elif modality == "pupil":
                        values[t0] = [float(np.log(np.nanmedian(v)))]
                    elif derived:
                        values[t0] = [float(np.nanmedian(v))]
                    else:
                        # Only small gaps can pass valid_window. The existing
                        # estimator fills these for filtering, never for coverage.
                        stats = process_resp_window(v, fs)
                        values[t0] = [stats.breathing_rate_bpm if stats.qc_flag is None else np.nan]
                vals = np.array([values[s] for s in g.t0])
                if modality == "EDA":
                    for feat in MODALITIES[modality]:
                        out.loc[g.index, feat] = np.where(np.isfinite(vals[:, 0]), out.loc[g.index, feat], np.nan)
                else:
                    out.loc[g.index, MODALITIES[modality]] = vals
            except (OSError, ValueError, A.NoTimeAxis, A.TimeAxisMismatch) as exc:
                out.loc[g.index, MODALITIES[modality]] = np.nan
                errors.append({"corpus": corpus, "rec": rel, "modality": modality,
                               "error": type(exc).__name__, "detail": str(exc)})
    return out, pd.DataFrame(inventory), pd.DataFrame(errors)


def departures(df: pd.DataFrame) -> pd.DataFrame:
    cal = df[df.role == "calib_fit"].groupby(M.KEYS)[list(FEATURES)].median()
    centres = cal.reindex(pd.MultiIndex.from_frame(df[M.KEYS])).to_numpy()
    return pd.DataFrame(df[list(FEATURES)].to_numpy(float) - centres, columns=FEATURES, index=df.index)


def donor_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for corpus, df in frames.items():
        dep = departures(df)
        rest = df[M.KEYS].join(dep).loc[df.role == "rest"].groupby(M.KEYS)
        count = rest[list(FEATURES)].count()
        spread = (rest[list(FEATURES)].quantile(0.75) - rest[list(FEATURES)].quantile(0.25)) / 1.349
        spread = spread.where((count >= RS.MIN_REST) & (spread > 1e-9))
        rows[corpus] = spread.median()
    return pd.DataFrame(rows).T.rename_axis("corpus")


def evaluate_panel(corpus: str, df: pd.DataFrame, panel: str, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    con = X.CONDS[corpus]["primary"][0]
    take = (df.role == "rest") | ((df.role == "cond") & (df.construct == con))
    mask = take.to_numpy() & np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
    d = df.loc[mask].copy().assign(y=lambda g: (g.role == "cond").astype(int))
    rows = []
    for keys, g in d.groupby(M.KEYS, sort=False):
        if g.y.nunique() != 2:
            continue
        for name, score in scores.items():
            rows.append({"corpus": corpus, "construct": con, "panel": panel, "unit": keys[1],
                         "channel": keys[2], "fold": keys[3], "score": name,
                         "auc": float(M._auc(g.y.to_numpy(), score[g.index])),
                         "rest_windows": int((g.y == 0).sum()), "task_windows": int((g.y == 1).sum())})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    """No optional tabulate dependency."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "NA" if not np.isfinite(v) else f"{v:.3f}"
        return str(v).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |",
                      "| " + " | ".join(["---"] * len(df.columns)) + " |"]
                     + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)])


def evaluate(frames: dict[str, pd.DataFrame]):
    X.SCALE_TAG, M.SCALE_MODE, M.CENTER_C0 = None, "global", 0.0
    X.FAMILY_EXCLUDE = True
    spreads = donor_table(frames)
    spreads.to_csv(OUT / "donor_dataset_spreads.csv")
    folds, constants, availability, scoresets = [], [], [], {}
    for corpus, aux in frames.items():
        z = X.load_z(TAG, W, corpus).reset_index(drop=True)
        assert len(z) == len(aux)
        pd.testing.assert_frame_equal(z[ID_COLS], aux[ID_COLS], check_dtype=False)
        donor = spreads.loc[[c for c in spreads.index if X.donor(c, corpus)]]
        sigma = donor.median()
        dep = departures(aux)
        scaled = dep.divide(sigma).multiply(pd.Series(FEATURES))
        I = RS.index(z, TAG, W, corpus)
        usable = []
        for modality, feats in MODALITIES.items():
            finite = np.isfinite(scaled[feats].to_numpy()).all(axis=1)
            observed = np.isfinite(aux[feats].to_numpy()).all(axis=1)
            for f in feats:
                constants.append({"corpus": corpus, "feature": f, "direction": FEATURES[f],
                                  "sigma": sigma[f], "n_donor_datasets": int(donor[f].notna().sum()),
                                  "donor_datasets": ", ".join(donor.index[donor[f].notna()]),
                                  "n_donor_families": len({X.family(c) for c in donor.index[donor[f].notna()]})})
            available = bool(finite.any())
            availability.append({"corpus": corpus, "construct": X.CONDS[corpus]["primary"][0],
                                 "modality": modality, "total_units": aux.unit.nunique(),
                                 "observed_units": aux.loc[observed].unit.nunique(),
                                 "observed_calibration_windows": int((observed & (aux.role == "calib_fit")).sum()),
                                 "finite_units": aux.loc[finite].unit.nunique(),
                                 "finite_calibration_windows": int((finite & (aux.role == "calib_fit")).sum()),
                                 "finite_rest_windows": int((finite & (aux.role == "rest")).sum()),
                                 "finite_primary_task_windows": int((finite & (aux.role == "cond") &
                                                                     (aux.construct == X.CONDS[corpus]["primary"][0])).sum())})
            if not available:
                continue
            usable.append(modality)
            values = scaled[feats].to_numpy(float)
            scores = {"I": I}
            for j, feat in enumerate(feats):
                scores[feat + " signed"] = values[:, j]
                scores[feat + " unsigned"] = np.abs(values[:, j])
            alone = np.sum(values, axis=1) / np.sqrt(len(feats))
            fusion = (I * np.sqrt(3) + np.sum(values, axis=1)) / np.sqrt(3 + len(feats))
            scores[modality + " alone"], scores["I + " + modality] = alone, fusion
            row = evaluate_panel(corpus, aux, modality, scores)
            if not row.empty:
                folds.append(row)
            scoresets[(corpus, modality)] = scores
        if usable:
            all_feats = [f for m in usable for f in MODALITIES[m]]
            all_values = scaled[all_feats].to_numpy(float)
            all_scores = {"I": I}
            for m in usable:
                all_scores[m + " alone"] = scoresets[(corpus, m)][m + " alone"]
                all_scores["I + " + m] = scoresets[(corpus, m)]["I + " + m]
            all_scores["auxiliary alone"] = np.sum(all_values, axis=1) / np.sqrt(len(all_feats))
            all_scores["I + all available"] = (I * np.sqrt(3) + np.sum(all_values, axis=1)) / np.sqrt(3 + len(all_feats))
            row = evaluate_panel(corpus, aux, "all available", all_scores)
            if not row.empty:
                row["modalities"] = ", ".join(usable)
                row["n_auxiliary_features"] = len(all_feats)
                folds.append(row)
        score_windows = aux[ID_COLS].join(scaled.add_prefix("z_"))
        score_windows["I"] = I
        score_windows.to_parquet(OUT / "scores" / f"{corpus}.parquet", index=False)
        print(f"evaluated {corpus}: {', '.join(usable)}", flush=True)
    pd.DataFrame(constants).to_csv(OUT / "scale_constants.csv", index=False)
    avail = pd.DataFrame(availability)
    avail.to_csv(OUT / "availability.csv", index=False)
    fold = pd.concat(folds, ignore_index=True)
    fold.to_parquet(OUT / "fold_aucs.parquet", index=False)
    unit = fold.groupby(["corpus", "construct", "panel", "unit", "channel", "score"], as_index=False).agg(
        auc=("auc", "mean"), folds=("fold", "nunique"), rest_windows=("rest_windows", "sum"), task_windows=("task_windows", "sum"))
    unit.to_parquet(OUT / "unit_aucs.parquet", index=False)
    dataset = unit.groupby(["corpus", "construct", "panel", "score"], as_index=False).agg(
        auc=("auc", "mean"), units=("unit", "nunique"), rest_windows=("rest_windows", "sum"), task_windows=("task_windows", "sum"))
    baseline = dataset[dataset.score == "I"][["corpus", "panel", "auc"]].rename(columns={"auc": "index_auc"})
    dataset = dataset.merge(baseline, on=["corpus", "panel"], validate="many_to_one")
    dataset["delta_vs_I"] = dataset.auc - dataset.index_auc
    dataset.to_csv(OUT / "dataset_aucs.csv", index=False)
    summary = dataset.groupby(["construct", "panel", "score"], as_index=False).agg(
        auc=("auc", "mean"), matched_index_auc=("index_auc", "mean"),
        delta_vs_I=("delta_vs_I", "mean"), datasets=("corpus", "nunique"), units=("units", "sum"))
    summary.to_csv(OUT / "construct_aucs.csv", index=False)
    return avail, dataset, summary, fold


def write_results(avail, dataset, summary, fold):
    prefix = REPORT.read_text().split("\n## Progress\n", 1)[0]
    prefix = prefix.replace("Status: protocol recorded before inspecting any detection results. Extraction and evaluation are pending.",
                            "Status: complete. The protocol below was recorded before inspecting the new detection results.")
    REPORT.write_text(prefix + "\n## Progress\n\n")
    counts = []
    for corpus in X.CONDS:
        if X.headline(corpus):
            frame = pd.read_parquet(OUT / "features" / f"{corpus}.parquet")
            err = json.loads((OUT / "features" / f"{corpus}_errors.json").read_text())
            counts.append({"corpus": corpus, "windows": len(frame), "units": frame.unit.nunique(), "extraction_errors": len(err)})
    append_report("Extraction and evaluation completed for all 18 headline datasets. The fragmented pupil reader was corrected to close timestamp files immediately, and CLARE was re-extracted before final evaluation.\n")
    append_report(md_table(pd.DataFrame(counts)))
    append_report("\n## Signal availability\n")
    inv = pd.read_csv(OUT / "channel_inventory.csv")
    table = avail.pivot(index=["corpus", "construct", "total_units"], columns="modality", values="finite_units").reset_index()
    for m in MODALITIES:
        counts = dataset[(dataset.panel == m) & (dataset.score == "I")].set_index("corpus").units
        observed = avail[avail.modality == m].set_index("corpus").observed_units
        table[m] = (table.corpus.map(counts).fillna(0).astype(int).astype(str) + " / " + table[m].astype(str)
                    + " / " + table.corpus.map(observed).astype(str))
    append_report("Cells are evaluated units with both classes on the modality's joint mask, then units with any finite rest-scaled modality window, then units with any measured modality window passing the coverage gate. Total units are benchmark calibration units, not necessarily distinct people.\n")
    append_report(md_table(table))
    chan = inv[inv.selected].groupby(["corpus", "modality"]).channel.agg(lambda g: ", ".join(sorted(set(g))))
    append_report("\nSelected channels by dataset and modality:\n\n" + md_table(chan.reset_index()))
    rejected = inv[inv.reason != "eligible"].groupby(["corpus", "modality", "channel", "reason"], as_index=False).rec.nunique()
    append_report("\nExcluded channel candidates, with the number of benchmark recordings:\n\n" + md_table(rejected))
    append_report("\nCL-Drive pupil channels occur in only some recordings. ADABase and CLARE pupil units are unverified, so only log diameter departures are used. Respiration in Stress-Predict is an author-derived rate. The Simultaneous_CogPhysLoad Faros temperature channel is typed as device temperature and is excluded. EDA is absent in VitaStress and Simultaneous_CogPhysLoad.\n")
    append_report("VerBIO has some aligned auxiliary task windows but no aligned auxiliary calibration windows in these tables, so its departures are undefined. VitaStress has only unknown-unit temperature and derived respiration exports, which are excluded by the predeclared rule. AffectiveROAD respiration and SenseCobot temperature are unaligned.\n")
    append_report("\n## Population scales\n")
    scales = pd.read_csv(OUT / "scale_constants.csv")
    append_report("Every scale and donor list is saved in `scale_constants.csv`. The following table gives the range of donor dataset counts and distinct donor family counts for evaluable features.\n")
    good = scales[scales.sigma.notna()]
    t = good.groupby("feature", as_index=False).agg(min_datasets=("n_donor_datasets", "min"), max_datasets=("n_donor_datasets", "max"), min_families=("n_donor_families", "min"), max_families=("n_donor_families", "max"))
    append_report(md_table(t))
    append_report("\n## Results by construct\n")
    append_report("AUROC means weight datasets equally. Differences are against the cardiac index on exactly the same windows and units in that panel. Counts are shown for every score. Different panels have different coverage and their index means are not interchangeable.\n")
    append_report(md_table(summary))
    main_fusions = summary[(summary.score.isin(["I + " + m for m in MODALITIES])
                            & (summary.panel != "all available")) | (summary.score == "I + all available")]
    append_report("\nMatched fusion changes:\n")
    for r in main_fusions.itertuples():
        append_report(f"- {r.construct}, {r.score}: {r.matched_index_auc:.3f} to {r.auc:.3f}, change {r.delta_vs_I:+.3f}, with {r.datasets} datasets and {r.units} units.")
    append_report("\nSigned pupil level performs below chance for load on its matched subset, while absolute pupil departures perform better. These unsigned departures were predeclared as standalone scores and were not substituted into the signed fusion after seeing their results.\n")
    append_report("\n## Results by dataset\n")
    for panel, g in dataset.groupby("panel", sort=False):
        append_report(f"\n### {panel}\n")
        wide = g.pivot(index=["corpus", "construct", "units"], columns="score", values="auc").reset_index()
        append_report(md_table(wide))
    all_rows = fold[(fold.panel == "all available") & (fold.score == "I")]
    sets = all_rows[["corpus", "construct", "modalities", "n_auxiliary_features"]].drop_duplicates()
    append_report("\nThe all-available feature sets are fixed per dataset:\n\n" + md_table(sets))
    append_report("\n## Caveats\n")
    append_report("This is an exploratory extension of a formula previously selected using these datasets. Equal weights, directions, feature choices and quality thresholds were recorded before calculating these new AUROCs. There is no labelled training, weight fitting or sign selection in this analysis. There are no inferential tests or confidence intervals, so mean changes alone do not establish a transferable benefit.\n")
    append_report("EDA level is the benchmark's median signal level rather than a separately decomposed tonic component. Its phasic rate is the benchmark's fixed derivative-threshold onset count rather than a clinical SCR detector. Benchmark EDA includes unknown-unit exports and inferred polarity in some datasets. Rest scaling does not make their physical calibration comparable, which limits the interpretation of EDA fusion weights. Existing EDA columns do not record sample-level extraction provenance, so the raw-channel check only imposes conservative coverage and alignment gates.\n")
    append_report("The respiration estimator band passes at 0.1 to 0.7 Hz and rejects rates outside 4 to 40 breaths per minute. Its grid and peak detector can miss atypical or irregular breathing, and the AdVitam belt recordings retain possible acquisition rail plateaus. Belt amplitude and breath variability were not evaluated. Temperature changes may reflect ambient conditions, sensor placement and thermal lag. The level and slope are correlated terms and receive equal feature weights. Pupil size is affected by lighting, visual content and gaze quality, and no luminance adjustment is possible here.\n")
    append_report("Donor constants use only the headline datasets, whereas the existing cardiac rest scaling also uses eligible non-headline donor datasets. This difference is explicit and uses no evaluated-family data. Some auxiliary scales have few independent donor families. Cross-fitting folds overlap in their task windows and are averaged rather than treated as independent observations. Multiple sessions per person can contribute units, and the five AdVitam datasets receive separate weights in the headline means. Family exclusion controls donor leakage but does not remove within-family similarity from descriptive averaging.\n")
    append_report("Calibration borrowing in VerBIO and long baseline-to-task delays in ADABase can produce session drift. Unaligned signals and unknown-unit temperature exports were deliberately excluded. Common-window masks can select cleaner recordings or units and sharply reduce coverage. The all-available fusion uses different feature sets across datasets, so it describes a sensor-dependent rule rather than one universally observed multimodal index. Single-modality gains must be read against their matched cardiac baseline.\n")
    errors = pd.read_csv(OUT / "extraction_errors.csv")
    append_report(f"There were {len(errors)} channel extraction errors. Details are saved in `extraction_errors.csv`. All derived outputs are under `{OUT}`.\n")
    append_report("\n## Reproduction and validation\n")
    append_report("Run the analysis from the repository root:\n\n```bash\nOMP_NUM_THREADS=1 TMPDIR=runs/tmp python scripts/iter9_multimodal.py\n```\n\nAdd `--reuse` to reuse extracted checkpoints. Add `--refresh CLARE` or another dataset name to refresh selected checkpoints. The script uses one process, reads the signal stores and benchmark tables, and writes only the new report and derived output directory.\n")
    append_report("`validation.json` records the independent checks performed for this completed run. These checks covered shared window and unit counts, family exclusion, direct reconstruction of two donor rest scales, independent reconstruction of a fusion AUROC, valid AUROC bounds and report formatting. Synthetic checks also verified the 15 breaths per minute estimator, missing-gap rejection, log pupil unit invariance and identical features across repeated physical windows.\n")
    append_report("\n## Future Work paragraph\n")
    # Generated from the fixed panels, with explicit denominators rather than
    # choosing a favourable subset after looking at the results.
    lookup = summary.set_index(["construct", "panel", "score"])
    sentences = ["Future work could test training-free departures of additional physiological signals alongside the cardiac index."]
    for con, label in [("load", "cognitive load"), ("stress", "acute stress")]:
        key = (con, "all available", "I + all available")
        if key in lookup.index:
            r = lookup.loc[key]
            i = lookup.loc[(con, "all available", "I")]
            sentences.append(f"In this exploratory 60-second analysis, the fusion of all available signals changed the matched cardiac AUROC for {label} from {i.auc:.3f} to {r.auc:.3f} across {int(r.datasets)} datasets and {int(r.units)} calibration units.")
    eda_load = lookup.loc[("load", "EDA", "I + EDA")]
    eda_stress = lookup.loc[("stress", "EDA", "I + EDA")]
    sentences.append(f"The EDA extension changed load AUROC by {eda_load.delta_vs_I:+.3f} across {int(eda_load.datasets)} datasets and stress AUROC by {eda_stress.delta_vs_I:+.3f} across {int(eda_stress.datasets)} datasets on its own matched subsets.")
    sentences.append("Respiration, temperature, EDA and pupil measurements differed in coverage, calibration and response timing, and the added signals did not define one common sensor set.")
    sentences.append("These descriptive results support testing prespecified sensor combinations with more independent donor cohorts, verified clocks and units, and controls for lighting, thermal conditions and elapsed time.")
    append_report(" ".join(sentences))
    append_report("\nDONE.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reuse", action="store_true", help="reuse extracted per-corpus checkpoints")
    ap.add_argument("--refresh", nargs="*", default=[], help="re-extract these corpora even with --reuse")
    ap.add_argument("--tag", default=TAG, help="window tables (benchmark/<tag>/W60)")
    args = ap.parse_args()
    globals()["TAG"] = args.tag
    for folder in [OUT, OUT / "features", OUT / "scores"]:
        folder.mkdir(parents=True, exist_ok=True)
    frames, inventories, errors = {}, [], []
    corpora = [c for c in X.CONDS if X.headline(c)]
    assert len(corpora) == 18
    start = time.monotonic()
    for corpus in corpora:
        fp = OUT / "features" / f"{corpus}.parquet"
        ip = OUT / "features" / f"{corpus}_inventory.parquet"
        ep = OUT / "features" / f"{corpus}_errors.json"
        if args.reuse and corpus not in args.refresh and fp.exists() and ip.exists() and ep.exists():
            frame, inv, err = pd.read_parquet(fp), pd.read_parquet(ip), pd.DataFrame(json.loads(ep.read_text()))
        else:
            frame, inv, err = extract_corpus(corpus)
            frame.to_parquet(fp, index=False)
            inv.to_parquet(ip, index=False)
            ep.write_text(json.dumps(err.to_dict("records"), indent=2))
            append_report(f"- Extracted {corpus}: {len(frame)} windows, {frame.unit.nunique()} units and {len(err)} channel errors.")
        frames[corpus] = frame
        inventories.append(inv)
        if not err.empty:
            errors.append(err)
        print(f"extracted {corpus} ({time.monotonic() - start:.1f}s)", flush=True)
    pd.concat(inventories, ignore_index=True).to_csv(OUT / "channel_inventory.csv", index=False)
    err = pd.concat(errors, ignore_index=True) if errors else pd.DataFrame(columns=["corpus", "rec", "modality", "error", "detail"])
    err.to_csv(OUT / "extraction_errors.csv", index=False)
    results = evaluate(frames)
    write_results(*results)
    # summary for the manuscript (paper_numbers.a_exploratory copies reports/benchmark/iter9/*.json)
    summary = results[2]
    (REPORT.parent / "multimodal.json").write_text(json.dumps(
        {"tag": TAG, "window_seconds": W,
         "construct": summary.to_dict(orient="records"),
         "per_dataset": results[1].to_dict(orient="records")}, indent=1, default=float))
    (OUT / "run_metadata.json").write_text(json.dumps({"tag": TAG, "window_seconds": W, "corpora": corpora,
        "directions": FEATURES, "family_exclusion": True, "donor_pool": "18 headline datasets",
        "min_rest_windows": RS.MIN_REST, "threads": 1, "processes": 1,
        "elapsed_seconds": time.monotonic() - start}, indent=2))
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
