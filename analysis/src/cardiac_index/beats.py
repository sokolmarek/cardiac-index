"""Beat-time extraction from Tier S cardiac waveforms (ECG R-peaks, PPG/BVP systolic peaks).

One detector path per modality, applied identically to every corpus, so every index and every comparator
downstream consumes the same beat series:

- ECG: decimate to <= 500 Hz (integer factor, anti-aliased), `nk.ecg_clean(method="neurokit")`, polarity check,
  `nk.ecg_peaks(method="neurokit")`.
- PPG/BVP: `nk.ppg_clean(method="elgendi")`, `nk.ppg_peaks(method="elgendi")`.

Only `present` segments are used; masked samples (mask != 0) and time gaps split a segment into runs, and beats
never bridge two runs (`run_id`). Long runs are processed in overlapping blocks. Peak times are refined to
sub-sample resolution by parabolic interpolation on the cleaned signal (matters for 64 Hz wrist BVP).
No artefact correction here: the beat series is stored as detected; interval cleaning is part of the index
(`intervals.clean_intervals`) so that the index and every comparator see the same rule.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import neurokit2 as nk
import numpy as np
from scipy import signal as sps

from src.data import tier_s, tier_s_access as A

BEATS_VERSION = "beats_v2"
BLOCK_S = 300.0
OVERLAP_S = 5.0
MIN_RUN_S = 20.0


@dataclass
class BeatSeries:
    t: np.ndarray          # beat times, recording clock (s)
    run_id: np.ndarray     # contiguous-run index; intervals are formed only within a run
    runs: list             # [(t0, t1)] of each run (s)
    fs_detect: float       # rate the detector ran at


def _runs(t: np.ndarray, valid: np.ndarray, fs: float) -> list[tuple[int, int]]:
    """Index ranges [i0, i1) of contiguous valid samples without time gaps > 2 sample periods."""
    ok = valid.copy()
    gap = np.zeros(len(t), dtype=bool)
    if len(t) > 1:
        gap[1:] = np.diff(t) > max(2.0 / fs, GAP_TOL_S)
    out, start = [], None
    for i in range(len(t)):
        if start is not None and (not ok[i] or gap[i]):
            out.append((start, i))
            start = None
        if ok[i] and start is None:
            start = i
    if start is not None:
        out.append((start, len(t)))
    return [(a, b) for a, b in out if (b - a) / fs >= MIN_RUN_S]


def _parabolic(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    idx = idx[(idx > 0) & (idx < len(x) - 1)]
    y0, y1, y2 = x[idx - 1], x[idx], x[idx + 1]
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0)
    return idx + np.clip(d, -0.5, 0.5)


def _detect_block(x: np.ndarray, fs: float, modality: str) -> np.ndarray:
    """Fractional peak indices in one block (cleaned-signal parabolic refinement)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if modality == "ecg":
            clean = nk.ecg_clean(x, sampling_rate=fs, method="neurokit")
            try:
                clean, _ = nk.ecg_invert(clean, sampling_rate=fs, force=False)
            except Exception:
                pass
            _, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit")
            peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
        else:
            clean = nk.ppg_clean(x, sampling_rate=fs, method="elgendi")
            _, info = nk.ppg_peaks(clean, sampling_rate=fs, method="elgendi")
            peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    return _parabolic(np.asarray(clean, dtype=float), peaks)


def _decimation(fs: float, modality: str) -> int:
    if modality != "ecg" or fs <= 520:
        return 1
    q = int(fs // 250)
    while q > 1 and fs / q < 250:
        q -= 1
    return max(q, 1)


def detect_run(x: np.ndarray, t: np.ndarray, fs: float, modality: str) -> tuple[np.ndarray, float]:
    """Beat times (recording clock) for one contiguous run."""
    q = _decimation(fs, modality)
    if q > 1:
        x = sps.decimate(np.asarray(x, dtype=float), q, ftype="fir", zero_phase=True)
        t = t[::q][: len(x)]
    fs_d = fs / q
    n = len(x)
    block, ov = int(BLOCK_S * fs_d), int(OVERLAP_S * fs_d)
    found = []
    start = 0
    while start < n:
        stop = min(n, start + block + ov)
        seg = np.asarray(x[start:stop], dtype=float)
        if len(seg) >= 5 * fs_d and np.isfinite(seg).all() and np.std(seg) > 0:
            try:
                p = _detect_block(seg, fs_d, modality)
            except Exception:
                p = np.empty(0)
            lo = 0 if start == 0 else ov / 2          # keep beats in the block's own half of each overlap
            hi = (stop - start) if stop == n else (block + ov / 2)
            p = p[(p >= lo) & (p < hi)]
            found.append(p + start)
        if stop == n:
            break
        start += block
    if not found:
        return np.empty(0), fs_d
    idx = np.unique(np.round(np.concatenate(found), 3))
    idx = idx[(idx >= 0) & (idx <= n - 1)]
    # fractional index -> time by linear interpolation on the (possibly non-uniform) axis
    times = np.interp(idx, np.arange(len(t)), t)
    # de-duplicate beats closer than 250 ms (overlap seams)
    if len(times) > 1:
        keep = np.concatenate([[True], np.diff(times) > 0.25])
        times = times[keep]
    return times, fs_d


GAP_TOL_S = 0.25   # sample-clock gaps up to this are bridged (packet loss); a beat lost in one is removed as an
                   # interval outlier by `intervals.from_beats`, never interpolated


def _unblock(axis: np.ndarray) -> np.ndarray:
    """Packet-stamped axes (every sample of a packet carries the packet time: BioHarness 3 ECG, ~63 samples per
    stamp) are spread linearly between successive packet stamps; other axes are returned unchanged."""
    d = np.diff(axis)
    if len(d) < 10 or np.mean(d == 0) < 0.5:
        return axis
    starts = np.flatnonzero(np.r_[True, d != 0])
    return np.interp(np.arange(len(axis)), starts, axis[starts])


def extract(rec: tier_s.Recording, channel_id: str, modality: str) -> BeatSeries:
    """All `present` segments of the channel, joined in clock order, split into runs at masked samples and at
    time gaps > max(2 sample periods, GAP_TOL_S)."""
    segs = sorted((r for r in rec.channels if r.channel_id == channel_id and r.channel_state == "present"),
                  key=lambda r: r.t0_recording_clock_s)
    xs, ts, vs, rates = [], [], [], []
    for r in segs:
        fs = A._channel_rate(r)
        axis = _unblock(np.asarray(A.channel_time_axis(rec, channel_id, r.segment_id), float))
        if fs is None or not np.isfinite(fs) or fs <= 0:
            d = np.diff(axis)
            d = d[d > 0]
            if not len(d):
                continue
            fs = 1.0 / float(np.median(d))
        x = np.asarray(rec.arrays[(channel_id, r.segment_id)], dtype=float)
        m = np.asarray(rec.masks[(channel_id, r.segment_id)])
        if x.ndim > 1:
            x = x[:, 0]
            m = m[:, 0] if m.ndim > 1 else m
        xs.append(x), ts.append(np.asarray(axis, float)), vs.append((m == 0) & np.isfinite(x)), rates.append(fs)
    if not xs:
        return BeatSeries(np.empty(0), np.empty(0, np.int32), [], float("nan"))
    fs = float(np.median(rates))
    x, t, valid = np.concatenate(xs), np.concatenate(ts), np.concatenate(vs)
    order = np.argsort(t, kind="stable")
    x, t, valid = x[order], t[order], valid[order]
    all_t, all_run, runs = [], [], []
    fs_d = float("nan")
    for a, b in _runs(t, valid, fs):
        bt, fs_d = detect_run(x[a:b], t[a:b], fs, modality)
        rid = len(runs)
        runs.append((float(t[a]), float(t[b - 1])))
        all_t.append(bt)
        all_run.append(np.full(len(bt), rid, dtype=np.int32))
    if not all_t:
        return BeatSeries(np.empty(0), np.empty(0, np.int32), runs, fs_d)
    return BeatSeries(np.concatenate(all_t), np.concatenate(all_run), runs, fs_d)
