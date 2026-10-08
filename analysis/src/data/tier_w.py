"""Tier W builder + feature library v1 (brief reports/m3/PHASE_C_TIER_W_BUILDER_BRIEF.md).

Label-free by construction (spec §7.1): consumes only label-free views;
labels.parquet is never opened; events are read only for lossy_blocks
(artefact_note) flags, never for windows. One CanonicalWindow (schema_version
2) row per (recording, window), window_grid="session_grid", phase="unknown",
preproc_config_id="bootstrap-0". Recording loaded ONCE per recording
(NVM-P001 lesson); multiprocessing by recording (spawn, <= 8 processes).

Judgements (pinned by tests; reports/m3/tier_w_builder_QUESTIONS.md):
- multi-channel kinds: first channel in sorted channel_id order emits the
  exact spec §4 names; further channels are qualified ".<channel_id>" after
  the kind prefix (e.g. "ibi.ecg.<cid>.rmssd_ms").
- per-channel observed_fraction is exposed in features as
  "quality.<channel_id>.observed_fraction" (schema has no per-channel slot).
- detector/detector_version are emitted as extra row dict columns keyed by
  feature name ("none" for statistical features).
- ACC handles BOTH Tier S layouts with identical math: (a) ONE multi-column
  channel whose slice is (n, k) with a (n,) mask (the normal tri-axial
  storage, e.g. WESAD chest_acc) -> per-sample Euclidean norm over the k
  columns; (b) k separate 1-D channels grouped by site -> norm over
  positions valid in EVERY axis. A 2-D slice is never raveled into one
  stream. Per-axis std "acc.<site>.axis<k>_std" for EVERY axis k (column
  index in (a); 0-based sorted channel_id order in (b)); NaN +
  "acc_mag_rate_mismatch:<site>" on rate disagreement; any under-observed
  axis nans the whole site group (AND gate).
- observed_fraction < min_fraction (1.0, bootstrap-0) -> that channel's
  features are all NaN + flag "observed_fraction_below_min:<channel_id>";
  the quality.*.observed_fraction feature stays numeric.
- n_valid_fraction = slice.valid_fraction (mask code 0 over observed time);
  irregular/rateless channels fall back to n_valid/n_sliced samples.
- units_status != "release_stated": features keep the spec base name plus a
  "_unitless" suffix and "units_unverified:<channel_id>" flag; never rescaled.
- std uses ddof=1; recording_clock_start_s = window start on the recording clock.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS

import dataclasses
import numpy as np
import pandas as pd

from src.data import cardiac, label_free_view, respiration, tier_s, tier_s_access
from src.data.schema import CanonicalWindow

PREPROC_CONFIG_ID = "bootstrap-4"  # bootstrap-3 + same-device ECG cross-lead HR gate, acc_units_unknown flag
# bootstrap-3 = bootstrap-2 + vendor HR/resp plausibility, vendor resp-rate handler
# bootstrap-2 = bootstrap-1 (review repairs D1/D2/D4/D5) + released_processed handlers + HR floor 40 bpm and quality clamp
MIN_CARDIAC_RATE_HZ = 25.0         # bootstrap-2: no beat detection below this rate
MIN_FRACTION = 1.0                 # bootstrap-0 windowing.min_fraction
WAVEFORM_MIN_VALID_FRACTION = 0.95  # cardiac/resp waveform windows need >= 95 % unmasked samples
OBSERVED_FRACTION_TOL = 1e-5       # timestamp jitter (<= 0.6 ms per minute) is not missing data
GRIDS = {"state": (60.0, 10.0), "fast": (10.0, 5.0), "slow": (300.0, 60.0)}  # spec §2 L52
SKIPPED_TIER_KINDS = frozenset({"feature_only", "unreadable"})
VENDOR = "vendor"
HEARTBEAT_EVERY = 10  # recordings between progress heartbeats
JSON_COLUMNS = ("features", "modalities_available", "modality_quality_flags",
                "sampling_rates", "n_valid_fraction", "quality_value",
                "alignment_status", "outcome_covariates", "detector",
                "detector_version", "qc_flags")  # nested -> JSON strings (schema to_row convention)


def _to_parquet_rows(rows):
    """Deterministic tabular form: dict/list columns as JSON strings so
    heterogeneous per-window channel sets survive a single parquet table."""
    return [{k: (json.dumps(v, sort_keys=True, separators=(",", ":"), default=str) if k in JSON_COLUMNS else v)
             for k, v in row.items()} for row in rows]


def _rate(record):
    r = record.rate_observed_hz if record.rate_observed_hz is not None else record.rate_documented_hz
    return int(r) if r is not None and float(r).is_integer() else r


def _ls_slope(t, y):
    """Least-squares slope (units/s) over valid samples; NaN < 2 pts / flat time."""
    return float(np.polyfit(t, y, 1)[0]) if t.size >= 2 and t[-1] != t[0] else float("nan")


def _dot(channel_id, first):
    """Q2 disambiguation (Sonnet acceptance REQUIRED-2): the FIRST channel in
    sorted channel_id order of a same-(kind, tier_kind) group emits the exact
    spec §4 names; further channels are qualified '.<channel_id>'."""
    return "" if first else f".{channel_id}"


def _suffix(record):
    return "" if record.units_status == "release_stated" else "_unitless"


def consumed_channels(rec):
    """Consumable unique channels (channel_state=="present", tier_kind outside
    SKIPPED_TIER_KINDS), sorted by channel_id; skips censused (AGENTS rule 7)."""
    seen, census = {}, {"channel_state_not_present": [], "tier_kind_skipped": [], "no_time_axis": []}
    for record in rec.channels:
        if record.channel_id in seen:
            continue
        if record.channel_state != "present":
            census["channel_state_not_present"].append(record.channel_id)
        elif record.tier_kind in SKIPPED_TIER_KINDS:
            census["tier_kind_skipped"].append(record.channel_id)
        else:
            seen[record.channel_id] = record
    return sorted(seen.values(), key=lambda r: r.channel_id), census


def _masked_waveform(record, sl):
    """Waveform values for processors that need a uniform grid (beat detection, breathing rate), honouring
    the Tier S sample masks (re-review StressID: railed/clipped samples were fed to the detectors).
    Returns (values, flags): values None when fewer than WAVEFORM_MIN_VALID_FRACTION of the samples are
    valid; otherwise masked samples are linearly interpolated from their valid neighbours and flagged."""
    y = np.asarray(sl.values, dtype=float).ravel()
    valid = np.asarray(sl.mask).ravel() == 0
    if y.size == 0 or valid.all():
        return y, []
    if valid.mean() < WAVEFORM_MIN_VALID_FRACTION:
        return None, [f"masked_fraction_above_max:{record.channel_id}"]
    idx = np.arange(y.size)
    y = y.copy()
    y[~valid] = np.interp(idx[~valid], idx[valid], y[valid])
    return y, [f"masked_samples_interpolated:{record.channel_id}"]


def _cardiac_features(record, sl, first):
    """raw_waveform ecg/ppg -> ibi.<kind>.* (spec §4); values passed verbatim
    to cardiac so the parity test's direct call matches (p001 precedent)."""
    process = cardiac.process_ecg_window if record.kind == "ecg" else cardiac.process_ppg_window
    p = f"ibi.{record.kind}{_dot(record.channel_id, first)}."
    rate = _rate(record)
    if rate is None or float(rate) < MIN_CARDIAC_RATE_HZ:  # e.g. SenseCobot E4 BVP released at 1 Hz
        names = [f"{p}{n}" for n in ("mean_hr_bpm", "rmssd_ms", "sdnn_ms", "log_rmssd", "n_beats")
                 + (("quality_score",) if record.kind == "ecg" else ())]
        feats = {n: float("nan") for n in names}
        det = {n: "none" for n in feats}
        return feats, det, dict(det), [f"cardiac_qc:{record.channel_id}:rate_below_{MIN_CARDIAC_RATE_HZ:g}hz"], None
    y, mflags = _masked_waveform(record, sl)
    if y is None:
        names = [f"{p}{n}" for n in ("mean_hr_bpm", "rmssd_ms", "sdnn_ms", "log_rmssd", "n_beats")
                 + (("quality_score",) if record.kind == "ecg" else ())]
        feats = {n: float("nan") for n in names}
        det = {n: "none" for n in feats}
        return feats, det, dict(det), mflags, None
    res = process(y, rate)
    log = float(np.log(res.rmssd_ms)) if np.isfinite(res.rmssd_ms) and res.rmssd_ms > 0 else float("nan")
    score = float(res.quality_score) if res.quality_score is not None else float("nan")
    feats = {f"{p}mean_hr_bpm": float(res.mean_hr_bpm), f"{p}rmssd_ms": float(res.rmssd_ms),
             f"{p}sdnn_ms": float(res.sdnn_ms), f"{p}log_rmssd": log,
             f"{p}n_beats": float(res.n_beats_after_correction)}
    if record.kind == "ecg":  # the PPG path has no quality index (cardiac.process_ppg_window); an always-NaN
        feats[f"{p}quality_score"] = score  # column misleads consumers (review MAUS)
    det = {n: res.detector for n in feats}
    ver = {n: res.detector_version for n in feats}
    flags = mflags + ([f"cardiac_qc:{record.channel_id}:{res.qc_flag}"] if res.qc_flag else [])
    return feats, det, ver, flags, (None if res.quality_score is None else float(res.quality_score))


def _ibi_to_ms(record, sl):
    """Vendor IBI stream -> (NN intervals in ms, contiguity of successive intervals, flag).
    Unit handling (dataset review D1/D2): 's' -> x1000; 'ms' as is; 'sample index (N Hz
    grid)' = beat positions -> interval = diff / N; anything else -> None (not converted)."""
    y = np.asarray(sl.values, float).ravel()
    m = np.asarray(sl.mask).ravel() == 0
    t = np.asarray(sl.t, float).ravel()
    y, t = y[m], t[m]
    u = str(record.units).strip().lower()
    if u.startswith("sample index"):
        import re
        hz = re.search(r"([0-9.]+)\s*hz", u)
        if not hz or y.size < 2:
            return None, None, "ibi_units_unparsed"
        nn = np.diff(y) / float(hz.group(1)) * 1000.0
        tt = t[1:]
    elif u in ("s", "sec", "seconds"):
        nn, tt = y * 1000.0, t
    elif u in ("ms", "msec", "milliseconds"):
        nn, tt = y, t
    else:
        return None, None, "ibi_units_unknown"
    # successive intervals are adjacent beats when the timestamp step equals the later interval
    contiguous = np.abs(np.diff(tt) * 1000.0 - nn[1:]) <= 0.25 * np.maximum(nn[1:], 1.0) if nn.size >= 2 \
        else np.zeros(0, bool)
    return nn, contiguous, None


def _resampled_ibi_features(record, sl, first):
    """ibi streams resampled to a fixed grid by the release (CogLoad Microsoft Band RR at 1 Hz):
    successive samples are not successive beats, so only mean HR is emitted (spec §4: no HRV from
    vendor 1-Hz streams)."""
    feats, det, ver, flags, q = _vendor_stream_features(record, sl, first)
    for n in feats:
        if n.split(".")[-1].startswith(("rmssd_ms", "sdnn_ms")):
            feats[n] = float("nan")
    flags = [f for f in flags if "hrv_insufficient_clean_intervals" not in f]
    flags.append(f"hrv_not_computed_resampled_ibi:{record.channel_id}")
    return feats, det, ver, flags, q


def _vendor_stream_features(record, sl, first):
    """derived_event ibi / derived_1hz hr -> ibi.<src>.* / hr.<src>.* (vendor;
    hr is a rate stream, never an HRV feature)."""
    suf, src = _suffix(record), record.source_modality
    dot = _dot(record.channel_id, first)
    flags = []
    if record.kind == "ibi":
        nn, contiguous, flag = _ibi_to_ms(record, sl)
        # vendor IBI is ALWAYS channel-qualified (bootstrap-2 fix, review v2 WDDFIS): the bare
        # "ibi.<src>." prefix belongs to the waveform detector (ibi.ppg.* from BVP), which would collide
        dot = f".{record.channel_id}"
        names = [f"ibi.{src}{dot}.mean_hr_bpm{suf}", f"ibi.{src}{dot}.rmssd_ms{suf}", f"ibi.{src}{dot}.sdnn_ms{suf}"]
        if nn is None:
            feats = {n: float("nan") for n in names}
            flags.append(f"{flag}:{record.channel_id}")
        else:
            valid = nn[(nn >= cardiac.NN_RANGE_MS[0]) & (nn <= cardiac.NN_RANGE_MS[1])]
            hrv = cardiac.clean_nn_hrv(nn, contiguous)
            feats = dict(zip(names, [float(60000.0 / valid.mean()) if valid.size else float("nan"),
                                     hrv["rmssd_ms"], hrv["sdnn_ms"]]))
            if not np.isfinite(hrv["rmssd_ms"]) and nn.size:
                flags.append(f"cardiac_qc:{record.channel_id}:hrv_insufficient_clean_intervals")
    else:
        y = sl.values[sl.mask == 0].astype(float).ravel()
        # vendor HR streams carry dropout zeros / sentinels (review v2 AffectiveROAD: BioHarness 0 bpm);
        # keep the cardiac plausibility range, never average a dropout into the mean
        ok = np.isfinite(y) & (y >= VENDOR_HR_RANGE_BPM[0]) & (y <= VENDOR_HR_RANGE_BPM[1])
        if y.size and not ok.all():
            flags.append(f"vendor_hr_out_of_range_excluded:{record.channel_id}")
        y = y[ok]
        feats = {f"hr.{src}{dot}.mean_bpm{suf}": float(np.mean(y)) if y.size else float("nan"),
                 f"hr.{src}{dot}.std_bpm{suf}": float(np.std(y, ddof=1)) if y.size >= 2 else float("nan")}
    det = {n: VENDOR for n in feats}
    return feats, det, {n: VENDOR for n in feats}, flags, None


_CONDUCTANCE_UNITS = ("µs", "us", "microsiemens", "μs")


def _eda_scale(record):
    """EDA channel -> (converter to µS or None, flag). Dataset review D4: resistance
    channels (kΩ/Ω) are converted to conductance; baseline-corrected resistance or
    unknown/raw units are NOT labelled µS."""
    u = str(record.units).strip().lower().split(" (")[0]
    rp = [str(x) for x in (record.release_processing or [])]
    if record.units_status != "release_stated":
        return None, None
    if u in _CONDUCTANCE_UNITS:
        return (lambda y: y), None
    if "baseline_corrected" in rp:
        return None, "eda_not_absolute_conductance"
    if u in ("kω", "kohm", "kΩ".lower()):
        return (lambda y: np.where(y > 0, 1000.0 / y, np.nan)), "eda_converted_from_kohm"
    if u in ("ω", "ohm", "Ω".lower()):
        return (lambda y: np.where(y > 0, 1.0e6 / y, np.nan)), "eda_converted_from_ohm"
    return None, "eda_units_not_conductance"


def _eda_features(record, sl, first):
    """eda (never bioimpedance) -> eda.<device_class>.*; no SCR features. Values are µS
    only when the channel is conductance (or convertible resistance); otherwise the
    names carry the "_unitless" suffix (dataset review D4)."""
    t, y = sl.t[sl.mask == 0], sl.values[sl.mask == 0].astype(float).ravel()
    conv, flag = _eda_scale(record)
    if conv is not None:
        y = conv(y)
        keep = np.isfinite(y)
        t, y = t[keep], y[keep]
    p = f"eda.{record.device_class}{_dot(record.channel_id, first)}."
    suf = "" if conv is not None else "_unitless"
    feats = {f"{p}scl_mean_us{suf}": float(np.nanmean(y)) if y.size else float("nan"),
             f"{p}scl_std_us{suf}": float(np.nanstd(y, ddof=1)) if y.size >= 2 else float("nan"),
             f"{p}scl_slope_us_per_s{suf}": _ls_slope(t, y),
             f"{p}min_us{suf}": float(np.nanmin(y)) if y.size else float("nan"),
             f"{p}max_us{suf}": float(np.nanmax(y)) if y.size else float("nan")}
    det = {n: "none" for n in feats}
    flags = [f"{flag}:{record.channel_id}"] if flag else []
    return feats, det, {n: "none" for n in feats}, flags, None


def _resp_features(record, sl, first):
    p = f"resp{_dot(record.channel_id, first)}."
    suf = _suffix(record)
    y, mflags = _masked_waveform(record, sl)
    if y is None:
        feats = {f"{p}rate_bpm{suf}": float("nan"), f"{p}valid_fraction{suf}": float("nan")}
        det = {n: "none" for n in feats}
        return feats, det, dict(det), mflags, None
    stats = respiration.process_resp_window(y, float(_rate(record)))
    feats = {f"{p}rate_bpm{suf}": float(stats.breathing_rate_bpm),
             f"{p}valid_fraction{suf}": float(stats.valid_signal_fraction)}
    det = {n: "none" for n in feats}
    flags = mflags + ([f"resp_qc:{record.channel_id}:{stats.qc_flag}"] if stats.qc_flag else [])
    return feats, det, {n: "none" for n in feats}, flags, None


def _vendor_resp_rate_features(record, sl, first):
    """Vendor breathing-rate stream (resp derived_1hz, e.g. BioHarness bh_br, breaths/min) ->
    resp.<channel_id>.vendor_{mean,std}_rate_bpm (always channel-qualified: resp.rate_bpm belongs to the
    waveform estimator). Samples outside VENDOR_RESP_RANGE_BPM (dropout zeros) are excluded
    (review v2 AffectiveROAD)."""
    y = sl.values[sl.mask == 0].astype(float).ravel()
    ok = np.isfinite(y) & (y >= VENDOR_RESP_RANGE_BPM[0]) & (y <= VENDOR_RESP_RANGE_BPM[1])
    flags = [f"vendor_resp_out_of_range_excluded:{record.channel_id}"] if y.size and not ok.all() else []
    y = y[ok]
    p, suf = f"resp.{record.channel_id}.", _suffix(record)
    feats = {f"{p}vendor_mean_rate_bpm{suf}": float(np.mean(y)) if y.size else float("nan"),
             f"{p}vendor_std_rate_bpm{suf}": float(np.std(y, ddof=1)) if y.size >= 2 else float("nan")}
    return feats, {n: VENDOR for n in feats}, {n: VENDOR for n in feats}, flags, None


def _skt_features(record, sl, first):
    t, y = sl.t[sl.mask == 0], sl.values[sl.mask == 0].astype(float).ravel()
    p = f"skt{_dot(record.channel_id, first)}."
    suf = _suffix(record)
    feats = {f"{p}mean{suf}": float(np.nanmean(y)) if y.size else float("nan"),
             f"{p}slope_per_s{suf}": _ls_slope(t, y)}
    det = {n: "none" for n in feats}
    return feats, det, {n: "none" for n in feats}, [], None


def _axes2d(sl):
    """Slice values as (n, k): (n,) -> (n, 1); an (n, k) multi-column slice
    (the normal Tier S tri-axial layout, e.g. WESAD chest_acc) is kept as-is
    -- a 2-D array is NEVER raveled into one stream (Sonnet acceptance
    2026-09-22, REQUIRED-1)."""
    values = np.asarray(sl.values)
    return values[:, None] if values.ndim == 1 else values


def _valid1d(sl):
    """Per-sample validity of a slice: a (n,) mask -> mask == 0; a (n, k)
    per-axis mask (Tier W build #3, PPG-DaLiA wrist_acc) -> valid where EVERY
    axis is valid, so the magnitude only uses fully observed samples."""
    mask = np.asarray(sl.mask)
    return np.all(mask == 0, axis=1) if mask.ndim == 2 else (mask == 0)


def _acc_features(group, qualifier=""):
    """group: [(record, slice)] of one site, sorted by channel_id. Handles
    BOTH Tier S acc layouts (module docstring): ONE multi-column channel with
    an (n, k) slice and a (n,) mask, or k separate 1-D channels. Magnitude is
    the per-sample Euclidean norm over the k axes at positions valid in EVERY
    axis; per-axis std is emitted for EVERY axis k (column index for a
    multi-column channel; sorted channel_id order for 1-D channels)."""
    suf, site = _suffix(group[0][0]), group[0][0].site
    p = f"acc.{site}{qualifier}."  # first device group of a site -> bare spec §4 names (Q2); others qualified
    if len({_rate(r) for r, _ in group}) > 1:
        feats = {f"{p}mag_mean{suf}": float("nan"), f"{p}mag_std{suf}": float("nan")}
        flags = [f"acc_mag_rate_mismatch:{site}"]
    elif len({len(np.asarray(s.values)) for _, s in group}) > 1:
        # same rate but different sample counts inside the window (UNIVERSE e4/muse acc: the
        # release axes and the release magnitude do not cover identical spans in 46/132
        # recordings; Tier W build #4) -> no per-sample norm; per-axis std still emitted below
        feats = {f"{p}mag_mean{suf}": float("nan"), f"{p}mag_std{suf}": float("nan")}
        flags = [f"acc_axes_length_mismatch:{site}"]
    else:
        axes = [_axes2d(s).astype(float) for _, s in group]
        valid = np.logical_and.reduce([_valid1d(s) for _, s in group])
        cols = np.column_stack([a[valid, j] for a in axes for j in range(a.shape[1])])
        mag = np.sqrt(np.sum(cols ** 2, axis=1))
        feats = {f"{p}mag_mean{suf}": float(np.mean(mag)) if len(mag) >= 2 else float("nan"),
                 f"{p}mag_std{suf}": float(np.std(mag, ddof=1)) if len(mag) >= 2 else float("nan")}
        flags = []
    k = 0
    for _, s in group:
        a, mask = _axes2d(s).astype(float), np.asarray(s.mask)
        for j in range(a.shape[1]):
            good = (mask[:, j] == 0) if mask.ndim == 2 else (mask == 0)  # per-axis mask when the store carries one
            n_valid = int(np.count_nonzero(good))
            feats[f"{p}axis{k}_std{suf}"] = float(np.nanstd(a[good, j], ddof=1)) if n_valid >= 2 else float("nan")
            k += 1
    det = {n: "none" for n in feats}
    return feats, det, {n: "none" for n in feats}, flags, None


VENDOR_HR_RANGE_BPM = (40.0, 220.0)  # same floor as cardiac.process_*_window (ASCERTAIN review)
VENDOR_RESP_RANGE_BPM = (3.0, 60.0)
PPG_VENDOR_HR_TOLERANCE_BPM = 15.0  # PPG detector vs the same device's released HR stream
ECG_CROSS_LEAD_TOLERANCE_BPM = 15.0  # ECG leads of one device see one heart (bootstrap-4)


_HANDLERS = {
    ("ecg", "raw_waveform"): _cardiac_features, ("ppg", "raw_waveform"): _cardiac_features,
    ("ibi", "derived_event"): _vendor_stream_features, ("hr", "derived_1hz"): _vendor_stream_features,
    ("eda", "raw_waveform"): _eda_features, ("eda", "released_processed"): _eda_features,
    ("eda", "derived_1hz"): _eda_features,  # vendor 1-Hz SCL streams (CogLoad band_gsr; review D9)
    # bootstrap-2: released_processed (author-exported/filtered) waveforms and streams
    ("ecg", "released_processed"): _cardiac_features, ("ppg", "released_processed"): _cardiac_features,
    ("hr", "released_processed"): _vendor_stream_features, ("resp", "released_processed"): _resp_features,
    ("ibi", "derived_1hz"): _resampled_ibi_features,
    ("resp", "derived_1hz"): _vendor_resp_rate_features,  # bootstrap-3
    ("resp", "raw_waveform"): _resp_features,
    ("skt", "raw_waveform"): _skt_features, ("skt", "released_processed"): _skt_features,
}


def _entry(record, sl, min_fraction, feats=None, det=None, ver=None, flags=None, quality=None):
    """Per-channel window entry dict; quality = cardiac quality_score else None."""
    n_valid = int(np.count_nonzero(sl.mask == 0))
    nvf = float(sl.valid_fraction) if sl.valid_fraction is not None \
        else (float(n_valid / len(sl.values)) if len(sl.values) else 0.0)
    feats, det, ver, flags = dict(feats or {}), dict(det or {}), dict(ver or {}), list(flags or [])
    if sl.observed_fraction < min_fraction - OBSERVED_FRACTION_TOL:
        feats = {k: float("nan") for k in feats}
        flags.append(f"observed_fraction_below_min:{record.channel_id}")
    qkey = f"quality.{record.channel_id}.observed_fraction"
    feats[qkey] = float(sl.observed_fraction)
    det[qkey], ver[qkey] = "none", "none"
    if record.units_status != "release_stated":
        flags.append(f"units_unverified:{record.channel_id}")
    if record.kind == "acc" and record.units_status == "unknown":  # raw counts of unknown scale vs assumed g:
        # one channel_id can carry both regimes (re-review UNIVERSE: lab Muse ~64 counts/g, wild g,
        # one acc.scalp column); the row flag lets consumers split them (bootstrap-4)
        flags.append(f"acc_units_unknown:{record.channel_id}")
    return {"channel_id": record.channel_id, "kind": record.kind,
            "device_class": record.device_class, "site": record.site,
            "rate_hz": _rate(record), "alignment_status": record.alignment_status,
            "observed_fraction": float(sl.observed_fraction), "n_valid_fraction": nvf,
            "quality_value": float(quality if quality is not None else nvf),
            "qc_flags": flags, "features": feats, "detector": det, "detector_version": ver}


def _squeeze_single_column(sl):
    """Tier S stores written from column vectors carry (n, 1) values/masks
    (Tier W build #3: PPG-DaLiA wrist_eda/wrist_skt/wrist_bvp/chest_resp);
    the single-stream feature handlers index (n,). Squeeze that one case;
    genuine (n, k > 1) layouts (tri-axial acc) are left untouched."""
    v, m = np.asarray(sl.values), np.asarray(sl.mask)
    if v.ndim == 2 and v.shape[1] == 1:
        v = v[:, 0]
    if m.ndim == 2 and m.shape[1] == 1:
        m = m[:, 0]
    if v is sl.values and m is sl.mask:
        return sl
    return dataclasses.replace(sl, values=v, mask=m)


def _is_released_magnitude(record) -> bool:
    """1-D ACC channel that the release supplies as a magnitude / activity index rather than an axis
    (census 2026-09-25: UNIVERSE e4_acc_mag, muse_acc_mag; AffectiveROAD bh_activity (g VMU);
    Simultaneous_CogPhysLoad activity_sot)."""
    cid = str(record.channel_id).lower()
    return cid.endswith("mag") or "magnitude" in cid or "activity" in cid or "vmu" in cid


def features_for_window(rec, start_s, end_s, min_fraction=MIN_FRACTION):
    """Per-window entries for every consumed channel (sorted channel order) +
    skip census; each channel sliced exactly once."""
    consumed, census = consumed_channels(rec)
    slices = {}
    for c in list(consumed):
        try:
            slices[c.channel_id] = _squeeze_single_column(
                tier_s_access.slice_channel(rec, c.channel_id, start_s, end_s, states=("present",)))
        except tier_s_access.NoTimeAxis:  # e.g. AffectiveROAD e4l_acc: rate_status unknown + synthesized_uniform
            census["no_time_axis"].append(c.channel_id)  # censused per window (AGENTS rule 7), never a recording failure
            consumed.remove(c)
    entries, groups = [], {}
    for record in consumed:
        if record.kind == "acc":  # never mix devices or streams in a magnitude:
            # a multi-column channel is a complete k-axis stream on its own (VitaStress carries three
            # independent wrist ACC streams on one device; review v2); 1-D axis channels are grouped
            # per (site, device, rate)
            vals = np.asarray(slices[record.channel_id].values)
            # a released magnitude (e4_acc_mag, muse_acc_mag) is never an axis: its own group, whose 1-axis
            # "magnitude" is the value itself (review UNIVERSE: sqrt(x2+y2+z2+mag2) inflated by ~sqrt 2)
            own = (vals.ndim == 2 and vals.shape[1] > 1) or _is_released_magnitude(record)
            key = (record.site, record.device, record.channel_id) if own \
                else (record.site, record.device, _rate(record))
            groups.setdefault(key, []).append(record)
    first_of_site = {}
    # bare spec names go to the first xyz group of a site; a released-magnitude group is always qualified
    for (site, *_), members in sorted(groups.items(), key=lambda kv: (all(_is_released_magnitude(r) for r in kv[1]),
                                                                     min(r.channel_id for r in kv[1]))):
        first_of_site.setdefault(site, min(r.channel_id for r in members))
    for (site, *_), members in groups.items():
        order = sorted(members, key=lambda r: r.channel_id)  # first sorted -> bare acc names
        q = "" if order[0].channel_id == first_of_site[site] else f".{order[0].channel_id}"
        feats, det, ver, flags, quality = _acc_features([(r, slices[r.channel_id]) for r in order], q)
        if min(slices[r.channel_id].observed_fraction for r in order) < min_fraction - OBSERVED_FRACTION_TOL:
            feats = {k: float("nan") for k in feats}
        entries += [_entry(r, slices[r.channel_id], min_fraction, feats, det, ver, flags, quality) for r in order]
    for record in consumed:
        if record.kind == "acc":
            continue
        handler = _HANDLERS.get((record.kind, record.tier_kind))
        if handler is None:
            entries.append(_entry(record, slices[record.channel_id], min_fraction))
            continue
        group_ids = [c.channel_id for c in consumed  # consumed sorted -> [0] = first (Q2); grouped by kind
                     if c.kind == record.kind]            # only (bootstrap-2: two tier_kinds of one kind collided)
        feats, det, ver, flags, quality = handler(record, slices[record.channel_id],
                                                  record.channel_id == group_ids[0])
        entries.append(_entry(record, slices[record.channel_id], min_fraction, feats, det, ver, flags, quality))
    records = {r.channel_id: r for r in consumed}
    _cross_check_ppg_vs_vendor_hr(entries, records)
    _cross_check_ecg_leads(entries, records)
    return entries, census


def _cross_check_ecg_leads(entries, records):
    """ECG leads recorded by one device see one heart: their detector mean HR must agree within
    ECG_CROSS_LEAD_TOLERANCE_BPM. Two leads that disagree -> both leads' HR/HRV features NaN (which lead
    missed or added beats is not decidable here); with three or more, leads farther than the tolerance
    from the leads' median are NaN'd. quality_score is kept; flag ecg_leads_disagree:<channel_id>
    (re-review ASCERTAIN: 536/5,346 paired windows differ > 20 bpm, one lead < 50, the other > 70)."""
    by_device = {}
    for e in entries:
        r = records.get(e["channel_id"])
        if r is None or r.kind != "ecg":
            continue
        hr = [v for k, v in e["features"].items() if k.startswith("ibi.ecg") and k.endswith("mean_hr_bpm")]
        if hr and np.isfinite(hr[0]):
            by_device.setdefault(r.device, []).append((e, float(hr[0])))
    for leads in by_device.values():
        if len(leads) < 2:
            continue
        hrs = np.array([h for _, h in leads])
        if hrs.max() - hrs.min() <= ECG_CROSS_LEAD_TOLERANCE_BPM:
            continue
        bad = leads if len(leads) == 2 else \
            [(e, h) for e, h in leads if abs(h - float(np.median(hrs))) > ECG_CROSS_LEAD_TOLERANCE_BPM]
        for e, _ in bad:
            for k in e["features"]:
                if k.startswith("ibi.ecg") and not k.endswith("quality_score"):
                    e["features"][k] = float("nan")
            e["qc_flags"].append(f"ecg_leads_disagree:{e['channel_id']}")


def _cross_check_ppg_vs_vendor_hr(entries, records):
    """Where a wrist device also releases its own HR stream (E4 HR.csv, derived from the same BVP),
    the waveform detector's PPG HR must agree within PPG_VENDOR_HR_TOLERANCE_BPM; otherwise the
    detector missed/added beats and every ibi.ppg.* feature of that channel is set NaN and flagged
    (review WearableExamStress: detector median -20 bpm vs vendor, 51 % of windows off > 20 bpm)."""
    vendor = {}
    for e in entries:
        r = records.get(e["channel_id"])
        if r is None or r.kind != "hr":
            continue
        vals = [v for k, v in e["features"].items() if k.startswith("hr.") and ".mean_bpm" in k and np.isfinite(v)]
        if vals:
            vendor.setdefault(r.device, vals[0])
    if not vendor:
        return
    for e in entries:
        r = records.get(e["channel_id"])
        if r is None or r.kind != "ppg" or r.device not in vendor:
            continue
        hr = [v for k, v in e["features"].items() if k.startswith("ibi.ppg") and k.split(".")[-1].startswith("mean_hr_bpm")]
        if hr and np.isfinite(hr[0]) and abs(hr[0] - vendor[r.device]) > PPG_VENDOR_HR_TOLERANCE_BPM:
            for k in e["features"]:
                if k.startswith("ibi.ppg"):
                    e["features"][k] = float("nan")
            e["qc_flags"].append(f"ppg_hr_disagrees_vendor_hr:{r.channel_id}")


# --- Part 2: recording window loop, rows, orchestration ----------------------

BUILDER_COLUMNS = sorted({  # Sentinel-declared input columns (spec §7.1 allowlist subset)
    "channel_id", "segment_id", "kind", "source_modality", "device", "device_class",
    "site", "site_status", "tier_kind", "release_processing", "rate_documented_hz",
    "rate_observed_hz", "rate_observed_method", "rate_status", "units", "units_status",
    "dtype", "n_samples", "t0_recording_clock_s", "t1_recording_clock_s",
    "t0_device_clock_s", "clock_id", "alignment_status", "channel_state",
    "timestamps_source", "mask_codes_present", "role", "native_tier_status",
    "clock_origin", "devices", "rate_table", "decode_steps", "session_structure",
    "adapter_sha", "raw_files", "kind", "offset_s", "notes",
})


def load_recording(rec_dir) -> tier_s.Recording:
    """View-safe loader (p001 precedent): labels.parquet never opened; the
    view's recording.json strips raw_files[].path, so sha256-only entries are
    validated and accepted; events arrive as SimpleNamespace (lossy_blocks
    reads kind/offset_s/notes only)."""
    root = Path(rec_dir)
    meta_json = json.loads((root / "recording.json").read_text(encoding="utf-8"))
    raw_files = [e for e in meta_json.pop("raw_files", []) if e is not None]
    meta = tier_s.RecordingMeta(**meta_json)
    for entry in raw_files:
        sha = str(entry.get("sha256") or "")
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha.lower()):
            raise ValueError("view raw_files entries must carry 64-hex sha256")
    meta.raw_files = raw_files
    rows = pd.read_parquet(root / "channels.parquet").to_dict("records")
    for row in rows:
        row["release_processing"] = list(row["release_processing"])
        row["mask_codes_present"] = [int(c) for c in row["mask_codes_present"]]
    channels = [tier_s.ChannelRecord(**row) for row in rows]
    arrays, masks, ts = {}, {}, {}
    for record in channels:
        k = (record.channel_id, record.segment_id)
        arrays[k] = np.load(root / f"{k[0]}.{k[1]}.npy", allow_pickle=False)
        masks[k] = np.load(root / f"{k[0]}.{k[1]}.mask.npy", allow_pickle=False)
        t = root / f"{k[0]}.{k[1]}.t.npy"
        if t.exists():
            ts[k] = np.load(t, allow_pickle=False)
    events = [NS(**r) for r in pd.read_parquet(root / "events.parquet").to_dict("records")]
    return tier_s.Recording(meta, channels, arrays, masks, ts, events, labels=[])


def channel_set_id(channel_ids):
    return hashlib.sha256("\x00".join(sorted(channel_ids)).encode("utf-8")).hexdigest()[:16]


def _rec_key(rec):
    return (rec.corpus, rec.participant_id, rec.session_id, rec.recording_id)


def _rec_dict(rec):
    return {"corpus": rec.corpus, "participant_id": rec.participant_id,
            "session_id": rec.session_id, "recording_id": rec.recording_id}


def _build_row(ref, span, w_i, entries, set_id, in_lossy, preproc_config_id):
    features, detector, detector_version, qc_flags = {}, {}, {}, []
    for e in entries:
        clash = [k for k in features.keys() & e["features"].keys()  # identical group dicts (acc axes) are fine
                 if not (features[k] == e["features"][k] or (features[k] != features[k] and e["features"][k] != e["features"][k]))]
        if clash:  # two channels emitting one feature name would silently overwrite each other
            raise ValueError(f"feature name collision between channels: {sorted(clash)[:5]}")
        features.update(e["features"]); detector.update(e["detector"])
        detector_version.update(e["detector_version"]); qc_flags += e["qc_flags"]
    if in_lossy:
        qc_flags.append("in_lossy_block")
    row = asdict(CanonicalWindow(
        dataset_id=ref.corpus, participant_id=ref.participant_id,
        session_id=ref.session_id, recording_id=ref.recording_id,
        window_index=w_i, window_start_s=float(span.start_s), window_end_s=float(span.end_s),
        condition_original=None, phase="unknown",
        modalities_available=sorted({e["kind"] for e in entries}),
        sampling_rates={e["channel_id"]: e["rate_hz"] for e in entries},
        features=features, qc_flags=qc_flags,
        preproc_config_id=preproc_config_id, window_grid="session_grid",
        n_valid_fraction={e["channel_id"]: e["n_valid_fraction"] for e in entries},
        quality_value={e["channel_id"]: e["quality_value"] for e in entries},
        recording_clock_start_s=float(span.start_s), channel_set_id=set_id,
        alignment_status={e["channel_id"]: e["alignment_status"] for e in entries}))
    row["detector"] = detector
    row["detector_version"] = detector_version
    return row


def _process_recording(ref, grid, preproc_config_id, min_fraction):
    """Load the recording ONCE and emit its rows (NVM-P001 lesson: no
    per-window whole-recording reloads)."""
    rec = load_recording(ref.path)
    consumed, census = consumed_channels(rec)
    spans, report = tier_s_access.session_grid_windows_label_free(rec, *GRIDS[grid], min_fraction)
    in_lossy = report["in_lossy_block"]
    rows, no_axis = [], set()
    for w_i, span in enumerate(spans):
        entries, w_census = features_for_window(rec, span.start_s, span.end_s, min_fraction)
        no_axis.update(w_census["no_time_axis"])
        rows.append((span, w_i, entries))
    consumed = [c for c in consumed if c.channel_id not in no_axis]  # the channel set that was actually consumed
    census["no_time_axis"] = sorted(no_axis)
    set_id = channel_set_id([c.channel_id for c in consumed])
    rows = [_build_row(ref, span, w_i, entries, set_id, bool(in_lossy[w_i]), preproc_config_id)
            for span, w_i, entries in rows]
    census["kinds"] = sorted({c.kind for c in consumed})
    return rows, census


def _worker(task):
    """Top-level for spawn: per-recording try/except -> error record, never a
    pool kill; the parent persists rows and errors."""
    ref, grid, preproc_config_id, min_fraction = task
    try:
        rows, census = _process_recording(ref, grid, preproc_config_id, min_fraction)
        return {"recording": _rec_dict(ref), "rows": rows, "census": census}
    except Exception as exc:
        return {"recording": _rec_dict(ref), "error": f"{type(exc).__name__}: {exc}"}


def _heartbeat(path, done, total, errors, t0, processes):
    payload = {"done": done, "total": total, "n_errors": errors,
               "elapsed_s": round(time.perf_counter() - t0, 1), "processes": processes}
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_windows(view_root, corpus, grid, preproc_config, out_root, processes,
                  resume=True, participant_limit: int | None = None,
                  view_manifest_hash: str | None = None):
    """Build Tier W rows for one corpus from its label-free view. Sentinel
    check first (column allowlist + corpus-scoped view hash); per-recording
    try/except to errors.jsonl; resume by recording via rows.jsonl; heartbeat;
    deterministic sorted windows.parquet. Returns a stats dict (the script
    turns it into MANIFEST.json)."""
    pid = preproc_config if isinstance(preproc_config, str) else preproc_config["preproc_config_id"]
    window_s, step_s = GRIDS[grid]
    view = Path(view_root)
    vh = view_manifest_hash or label_free_view.view_manifest_hash(view, [corpus])
    label_free_view.check_label_free_input({"columns": BUILDER_COLUMNS, "view_manifest_hash": vh}, vh)
    refs = [r for r in tier_s_access.iter_recordings(view) if r.corpus == corpus]
    if participant_limit is not None:
        seen, limited = set(), []
        for r in refs:
            if r.participant_id in seen:
                continue
            if len(seen) >= participant_limit:
                continue
            seen.add(r.participant_id)
            limited.append(r)
        refs = limited
    out_dir = Path(out_root) / corpus / grid
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path, errors_path = out_dir / "rows.jsonl", out_dir / "errors.jsonl"
    done = set()
    if resume and rows_path.exists():
        done = {tuple(json.loads(line)[k] for k in ("dataset_id", "participant_id", "session_id", "recording_id"))
                for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [r for r in refs if _rec_key(r) not in done]
    t0, n_failed = time.perf_counter(), 0
    coverage, skipped = {}, {"channel_state_not_present": 0, "tier_kind_skipped": 0, "no_time_axis": 0}
    if processes <= 1 or len(todo) <= 1:
        results = (_worker((r, grid, pid, MIN_FRACTION)) for r in todo)
    else:
        pool = multiprocessing.get_context("spawn").Pool(min(processes, 8))
        results = pool.imap(_worker, [(r, grid, pid, MIN_FRACTION) for r in todo], chunksize=1)
    n_done = 0
    for result in results:
        n_done += 1
        if "error" in result:
            n_failed += 1
            with open(errors_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(result) + "\n")
        else:
            with open(rows_path, "a", encoding="utf-8") as fh:
                for row in result["rows"]:
                    fh.write(json.dumps(row, default=str) + "\n")
            for key, values in result["census"].items():
                if key == "kinds":
                    for kind in values:
                        coverage[kind] = coverage.get(kind, 0) + 1
                else:
                    skipped[key] += len(values)
        if n_done % HEARTBEAT_EVERY == 0:
            _heartbeat(out_dir / "progress.json", n_done, len(todo), n_failed, t0, processes)
    if processes > 1 and len(todo) > 1:
        pool.close(); pool.join()
    _heartbeat(out_dir / "progress.json", n_done, len(todo), n_failed, t0, processes)
    rows = []
    truncated = 0
    if rows_path.exists():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                truncated += 1
    key = lambda r: (r["dataset_id"], r["participant_id"], r["session_id"], r["recording_id"], r["window_index"])
    pd.DataFrame(_to_parquet_rows(sorted(rows, key=key))).to_parquet(out_dir / "windows.parquet", index=False)
    return {"corpus": corpus, "grid": grid, "window_s": float(window_s), "step_s": float(step_s),
            "min_fraction": float(MIN_FRACTION), "preproc_config_id": pid,
            "view_manifest_hash": vh, "n_recordings": len(refs),
            "n_recordings_new": len(todo), "n_recordings_resumed": len(refs) - len(todo),
            "n_windows": len(rows), "n_failed_recordings": n_failed,
            "n_truncated_rows": truncated, "skipped_channels": skipped,
            "coverage": coverage,
            "wall_clock_seconds": round(time.perf_counter() - t0, 1), "processes": processes}
