"""Export population rest constants without changing any research run outputs.

Run with the shared venv. The default export is provisional until corrected
research runs finish. Use --status final only with those corrected outputs.
Only held-out rest contributes spreads and the CDF. Eligible research datasets
contribute with no family excluded, using the research channel selection.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import lfilter
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
KEYS = ["unit", "channel", "fold"]
COMP = ["K", "D", "S"]
WINDOW_FEATURES = {"pp0_ks": "K", "rg4_dist": "D", "pp0_ks_signed": "S"}
DEPLOYMENT_TARGET = "__population_deployment__"
ONLINE_PROCEDURE = {
    "cleaning": "causal-11, in-bounds median over current and ten preceding connected positions",
    "grid": "integer t, last beat closing at-or-before t",
    "stale_seconds": 3,
    "gap_seconds": 5,
    "coverage": "0.7 of min(tau, 30) s, closed intervals clipped at trailing boundary",
    "smoothing": "separate components, causal EMA 20 s, reset after more than 5 undefined seconds",
    "calibration": "continuous recording from its start, medians over [rest_start, rest_end)",
}


def portable_provenance(provenance: dict, run_root: Path) -> dict:
    """Declare a root name and hash the relative source inventory without scanning data."""
    out = provenance.copy()
    previous_root = Path(out.pop("runs", out.get("run_root", str(run_root))))
    sources = []
    for source in out["sources"]:
        source = source.copy()
        path = Path(source["path"])
        if path.is_absolute():
            path = path.relative_to(previous_root)
        source["path"] = path.as_posix()
        sources.append(source)
    out["run_root"] = run_root.name
    out["sources"] = sources
    canonical = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
    out["source_list_sha256"] = hashlib.sha256(canonical).hexdigest()
    out["source_hash_method"] = "SHA-256 of canonical JSON source inventory, including relative paths, sizes and modification times"
    out["online_procedure"] = ONLINE_PROCEDURE.copy()
    return out


def first_channel(df: pd.DataFrame) -> pd.DataFrame:
    """Match xeval.raw and run_online: the first channel in the dataset table."""
    return df[df.channel == df.channel.iloc[0]].copy().reset_index(drop=True)


@contextmanager
def research_context(runs: Path):
    """Use paper settings and isolated caches, restoring research module state afterwards."""
    paths = sys.path.copy()
    sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
    import xeval as X
    import rest_scale as RS
    import run_online as RO
    M = X.M
    settings = [(X, "RUNS", runs / "benchmark"), (X, "SCALE_TAG", None),
                (X, "FAMILY_EXCLUDE", True), (M, "SCALE_MODE", "global"),
                (M, "CENTER_C0", 0.0), (M, "FIXED_SCALE", None),
                (M, "FIXED_CENTER", None), (RO, "RUNS", runs),
                (X, "_GLOBAL", {}), (X, "_CENTERS", {}), (RS, "_CACHE", {})]
    saved = [(module, key, getattr(module, key)) for module, key, _ in settings]
    try:
        if DEPLOYMENT_TARGET in X.CONDS or DEPLOYMENT_TARGET in X.FAMILY.values():
            raise ValueError("Deployment target must not name a research dataset or family")
        for module, key, value in settings:
            setattr(module, key, value)
        yield X, RS, RO
    finally:
        for module, key, value in saved:
            setattr(module, key, value)
        sys.path[:] = paths


def record_source(path: Path, sources: list[dict]) -> None:
    if any(source["path"] == str(path) for source in sources):
        return
    stat = path.stat()
    sources.append({"path": str(path), "bytes": stat.st_size,
                    "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})


def population_group(rest: pd.DataFrame, spreads: pd.DataFrame, sigma: pd.Series) -> dict:
    """Record both spread donors and finite index reference donors, which can differ."""
    rest = rest[np.isfinite(rest.I)].copy()
    if not np.isfinite(sigma[COMP]).all() or (sigma[COMP] <= 0).any():
        raise ValueError("Unestimable population spreads")
    return {"sigma": {k: float(sigma[k]) for k in COMP}, "cdf": weighted_cdf(rest),
            "datasets": sorted(rest.corpus.unique().tolist()),
            "n_datasets": int(rest.corpus.nunique()),
            "n_people": int(rest.groupby("corpus").participant.nunique().sum()),
            "n_rest_observations": len(rest),
            "spread_datasets": sorted(spreads.index.tolist()),
            "n_spread_datasets": {k: int(spreads[k].notna().sum()) for k in COMP},
            "dataset_spreads": {c: {k: float(row[k]) if np.isfinite(row[k]) else None for k in COMP}
                                for c, row in spreads.iterrows()}}


def export_windows(runs: Path, tag: str, window: int, sources: list[dict], X, RS) -> dict:
    """S2 all_corpora spreads and iter7_data.reference_windows in the deployment frame."""
    spreads = RS.donor_spreads(tag, window)[list(WINDOW_FEATURES)].rename(columns=WINDOW_FEATURES)
    sigma = spreads.median()
    scale = X.scale_const(tag, window, DEPLOYMENT_TARGET)
    parts = []
    for corpus in X.CONDS:
        path = runs / "benchmark" / tag / f"W{window}" / f"{corpus}.parquet"
        # Calibration-only datasets also enter the intermediate global scales.
        if path.exists():
            record_source(path, sources)
        z = X.load_z(tag, window, corpus, scale_mode="global", frame=DEPLOYMENT_TARGET)
        if z is None or not (z.role == "rest").any():
            continue
        components = [(z[f].to_numpy(float) if f in z else np.full(len(z), np.nan))
                      * scale.get(f, np.nan) / sigma[k] for f, k in WINDOW_FEATURES.items()]
        index = (components[0] + components[1] + components[2]) / np.sqrt(3)
        mask = (z.role == "rest").to_numpy() & np.isfinite(index)
        parts.append(pd.DataFrame({"corpus": corpus, "participant": z.participant.astype(str).to_numpy()[mask],
                                   "I": index[mask]}))
    result = population_group(pd.concat(parts, ignore_index=True), spreads, sigma)
    print(f"windows {window}: {result['n_datasets']} reference datasets, "
          f"{result['n_spread_datasets']} spread donors, {result['n_rest_observations']} resting observations", flush=True)
    return result


def verify_paper_constants(windows: dict, numbers_path: Path) -> None:
    """Fail before writing final paper3 constants if any S2 all_corpora value or donor count differs."""
    constants = json.loads(numbers_path.read_text())["constants"]
    for window, entry in windows.items():
        for feature, component in WINDOW_FEATURES.items():
            matches = [r for r in constants if r["W"] == int(window) and r["feature"] == feature
                       and r["kind"] == "rest spread"]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate paper constant W{window} {feature}")
            row = matches[0]
            if not np.isclose(entry["sigma"][component], row["all_corpora"], rtol=1e-12, atol=0):
                raise ValueError(f"Paper constant mismatch W{window} {component}: "
                                 f"{entry['sigma'][component]} != {row['all_corpora']}")
            if entry["n_spread_datasets"][component] != row["n_corpora"]:
                raise ValueError(f"Paper donor count mismatch W{window} {component}")


def export_online(runs: Path, root: str, tau: int, smooth: float, sources: list[dict], RO) -> dict:
    """Mirror run_online.rest_reference and verify its stored rest_index spreads without exclusion."""
    if smooth != 20:
        raise ValueError("Corrected stored online components use 20 s smoothing")
    directory = runs / root / f"tau{tau}"
    csv = directory / "_rest_spreads.csv"
    spreads = pd.read_csv(csv, index_col=0)[COMP]
    record_source(csv, sources)
    sigma = RO.frame_constants(tau, DEPLOYMENT_TARGET, root)[COMP]
    parts, computed = [], {}
    for path in sorted(directory.glob("*.parquet")):
        record_source(path, sources)
        frame = pd.read_parquet(path, columns=KEYS + ["corpus", "participant", "role"] + COMP)
        frame = first_channel(frame)
        centred = RO.centred(frame)
        rest = pd.DataFrame(centred, columns=COMP)
        mask = (frame.role == "rest").to_numpy()
        rest = rest[mask].assign(**{k: frame.loc[mask, k].to_numpy() for k in KEYS})
        donor = robust_spreads(rest)
        if donor.notna().any():
            computed[path.stem] = donor
        index = (centred / sigma.to_numpy(float)).sum(axis=1) / np.sqrt(3)
        mask &= np.isfinite(index)
        if mask.any():
            parts.append(pd.DataFrame({"corpus": path.stem,
                                       "participant": frame.participant.astype(str).to_numpy()[mask], "I": index[mask]}))
    fresh = pd.DataFrame(computed).T
    if set(fresh.index) != set(spreads.index) or not np.allclose(
            fresh.reindex(spreads.index)[COMP], spreads, rtol=1e-12, atol=0, equal_nan=True):
        raise ValueError(f"Stored online rest spreads differ from the research computation in {directory}")
    result = population_group(pd.concat(parts, ignore_index=True), spreads, sigma)
    result["smooth"] = smooth
    result["spread_verification"] = "Stored rest_index spreads equal a fresh research procedure computation"
    print(f"online {tau}: {result['n_datasets']} reference datasets, "
          f"{result['n_spread_datasets']} spread donors, {result['n_rest_observations']} resting observations", flush=True)
    return result


def centre(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract component calibration medians within unit, channel and fold."""
    med = df[df.role == "calib_fit"].groupby(KEYS)[COMP].median()
    idx = pd.MultiIndex.from_frame(df[KEYS])
    out = df.copy()
    out[COMP] = df[COMP].to_numpy(float) - med.reindex(idx).to_numpy(float)
    return out


def robust_spreads(rest: pd.DataFrame) -> pd.Series:
    """Median unit-fold spread, using at least four finite rest values per component."""
    grouped = rest.groupby(KEYS)[COMP]
    sd = (grouped.quantile(0.75) - grouped.quantile(0.25)) / 1.349
    return sd.where((grouped.count() >= 4) & (sd > 1e-9)).median()


def weighted_cdf(rest: pd.DataFrame) -> dict:
    """Quantile knots with equal dataset, person and within-person observation weight."""
    rest = rest[np.isfinite(rest.I)].copy()
    if rest.empty:
        raise ValueError("No finite held-out rest index values")
    n = rest.groupby(["corpus", "participant"]).I.transform("size").to_numpy(float)
    persons = rest.groupby("corpus").participant.transform("nunique").to_numpy(float)
    weight = 1 / (n * persons)
    order = np.argsort(rest.I.to_numpy(), kind="stable")
    x = rest.I.to_numpy()[order]
    cw = np.cumsum(weight[order])
    cw /= cw[-1]
    probabilities = np.linspace(0, 1, 1001)
    idx = np.searchsorted(cw, probabilities, side="left").clip(0, len(x) - 1)
    return {"x": x[idx].tolist(), "probability": probabilities.tolist(),
            "representation": "weighted quantile knots, linear CDF interpolation"}


def smooth_observations(sec: np.ndarray, values: np.ndarray, smooth: float) -> np.ndarray:
    """EMA retaining missing seconds, with resets after more than five NaNs."""
    out = np.full(len(values), np.nan)
    idx = np.flatnonzero(np.isfinite(values))
    if not len(idx):
        return out
    a = np.exp(-1 / smooth)
    cuts = np.flatnonzero(np.diff(sec[idx]) > 6) + 1
    for part in np.split(idx, cuts):
        # NaN ticks hold state, so filter finite observations only.
        out[part] = lfilter([1 - a], [1, -a], values[part], zi=[a * values[part[0]]])[0]
    return out


def online_indices(frame: pd.DataFrame, tau: int, smooth: float, presmoothed: bool = False) -> pd.DataFrame:
    """Apply warm-up and causal smoothing on each recording, preserving clock gaps. presmoothed: the stored rows
    already come from the corrected engine (true 1 Hz grid, gates and output smoothing applied), so the index is
    only summed."""
    if presmoothed:
        out = frame[frame.role == "rest"][["corpus", "participant"]].copy()
        out["I"] = frame.loc[out.index, COMP].to_numpy(float).sum(1) / np.sqrt(3)
        return out
    parts = []
    for _, g in frame.groupby(KEYS + ["rec"], sort=False):
        g = g.sort_values("sec").copy()
        sec = g.sec.to_numpy(int)
        run = np.r_[0, np.cumsum(np.diff(sec) > 5)]
        start = pd.Series(sec).groupby(run).transform("min").to_numpy()
        values = g[COMP].to_numpy(float).sum(1) / np.sqrt(3)
        # Components have already been divided by sigma by the caller.
        values[sec - start < tau] = np.nan
        if "coverage" in g:
            values[g.coverage.to_numpy(float) < 0.7] = np.nan
        g["I"] = smooth_observations(sec, values, smooth)
        parts.append(g[g.role == "rest"][["corpus", "participant", "I"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def export_group(directory: Path, kind: str, duration: int, smooth: float,
                 provenance: list[dict], presmoothed: bool = False) -> dict:
    frames, spreads = [], {}
    for path in sorted(directory.glob("*.parquet")):
        schema = set(pq.read_schema(path).names)
        raw = list(WINDOW_FEATURES) if kind == "windows" else COMP
        needed = KEYS + ["participant", "role"] + raw
        if not set(needed).issubset(schema):
            continue
        clock = ["rec", "sec", "t", "coverage"] if kind == "online" else ["t0"]
        df = pd.read_parquet(path, columns=needed + [c for c in clock if c in schema])
        df = first_channel(df).rename(columns=WINDOW_FEATURES if kind == "windows" else {})
        df["corpus"] = path.stem
        df = centre(df)
        rest = df[df.role == "rest"].copy()
        if rest.empty:
            continue
        spreads[path.stem] = robust_spreads(rest)
        frames.append(df if kind == "online" else rest)
        stat = path.stat()
        provenance.append({"path": str(path), "bytes": stat.st_size,
                           "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})
    if not frames:
        raise ValueError(f"No suitable research tables in {directory}")
    per_corpus = pd.DataFrame(spreads).T
    sigma = per_corpus.median().to_numpy(float)
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError(f"Unestimable population spreads in {directory}")
    rests = []
    for frame in frames:
        frame[COMP] = frame[COMP].to_numpy(float) / sigma
        if kind == "online":
            rests.append(online_indices(frame, duration, smooth, presmoothed))
        else:
            frame["I"] = frame[COMP].to_numpy(float).sum(1) / np.sqrt(3)
            rests.append(frame[["corpus", "participant", "I"]])
    pooled = pd.concat(rests, ignore_index=True).dropna(subset=["I"])
    result = {"sigma": dict(zip(COMP, sigma.tolist())), "cdf": weighted_cdf(pooled),
              "datasets": sorted(pooled.corpus.unique().tolist()),
              "n_datasets": int(pooled.corpus.nunique()),
              "n_people": int(pooled.groupby("corpus").participant.nunique().sum()),
              "n_rest_observations": len(pooled),
              "dataset_spreads": {c: {k: float(v) if np.isfinite(v) else None for k, v in row.items()}
                                  for c, row in per_corpus.iterrows()}}
    if kind == "online":
        result["smooth"] = smooth
    print(f"{kind} {duration}: {result['n_datasets']} datasets, {len(pooled)} resting observations", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO.with_name(REPO.name + "_runs"))
    parser.add_argument("--output", type=Path, default=REPO / "toolkit/src/cardiac_index/data/population.json")
    parser.add_argument("--status", choices=["provisional", "final"], default="provisional")
    parser.add_argument("--smooth", type=float, default=20)
    parser.add_argument("--tag", default="paper3", help="window tables under <runs>/benchmark/<tag>")
    parser.add_argument("--online-root", default="online",
                        help="online tables under <runs>/<root>; with --status final they are the corrected engine's "
                             "smoothed output (run_online.py --smooth equal to --smooth) and are used as stored")
    parser.add_argument("--paper-numbers", type=Path, default=REPO / "reports/paper/numbers.json",
                        help="verify final paper3 window spreads against this paper constants table")
    parser.add_argument("--refresh-provenance", action="store_true",
                        help="refresh an existing output's portable source inventory without recomputing its constants")
    args = parser.parse_args()
    args.runs = args.runs.expanduser().resolve()
    if args.smooth <= 0 or not np.isfinite(args.smooth):
        parser.error("--smooth must be positive and finite")
    if args.refresh_provenance:
        result = json.loads(args.output.read_text())
        result["provenance"] = portable_provenance(result["provenance"], args.runs)
        result["provenance_refreshed_utc"] = datetime.now(timezone.utc).isoformat()
        if result["status"] == "provisional":
            result["provenance"]["source_online_procedure"] = "legacy provisional components, prior to the current online specification"
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Refreshed provenance in {args.output}. Constants and status preserved.", flush=True)
        return
    sources: list[dict] = []
    result = {"schema_version": 1, "status": args.status,
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "provenance": {"exporter": "scripts/export_toolkit_constants.py", "runs": str(args.runs),
                             "spread": "windows: rest_scale.donor_spreads with SCALE_TAG=None and SCALE_MODE=global, all_corpora median; online: run_online.frame_constants with all donors, verified against rest_index IQR/1.349, n>=4",
                             "centering": "personal calibration-window or calibration-second median, before population scaling",
                             "weighting": "equal dataset, equal person within dataset, equal observation within person",
                             "channel": "research selection: first channel in each dataset table, all eligible unit-channel-fold groups on that channel",
                             "dataset_exclusion": "none, deployment to new users",
                             "window_tag": args.tag, "online_root": args.online_root,
                             "caveat": "Current tables may precede rest-vector boundaries, elapsed-time decay and true 1 Hz grid corrections. Online warm-up is inferred from stored rows. Export cannot repair old raw components." if args.status == "provisional" else "Exported from corrected research runs.",
                             "sources": sources}, "windows": {}, "online": {}}
    with research_context(args.runs) as (X, RS, RO):
        for window in (10, 15, 30, 60, 90, 120):
            result["windows"][str(window)] = export_windows(args.runs, args.tag, window, sources, X, RS)
        if args.status == "final" and args.tag == "paper3":
            verify_paper_constants(result["windows"], args.paper_numbers)
            result["provenance"]["window_verification"] = "All 18 window sigmas and component donor counts equal the paper constants all_corpora values within relative tolerance 1e-12"
        for tau in (10, 30, 60):
            if args.status == "final":
                entry = export_online(args.runs, args.online_root, tau, args.smooth, sources, RO)
            else:
                entry = export_group(args.runs / args.online_root / f"tau{tau}", "online", tau,
                                     args.smooth, sources)
            result["online"][str(tau)] = entry
    result["provenance"] = portable_provenance(result["provenance"], args.runs)
    result["provenance"]["online_procedure"]["smoothing"] = f"separate components, causal EMA {args.smooth:g} s, reset after more than 5 undefined seconds"
    result["provenance"]["source_online_procedure"] = "corrected engine, components smoothed before calibration centering" if args.status == "final" else "legacy provisional components with approximate warm-up and index smoothing"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output} ({args.status})", flush=True)


if __name__ == "__main__":
    main()
