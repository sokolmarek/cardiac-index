"""Tier S access layer (brief reports/m3/PHASE_C_TIER_S_ACCESS_BRIEF.md).

Read-only, deterministic access to the store written by src/data/tier_s.py:
enumerate recordings, per-channel recording-clock axes, clock-respecting
slicing, lossy blocks, event-table windows. No resampling/filtering/label
logic/adapter knowledge; labels.parquet is never opened (brief Rules).

Time-axis legality (spec §1 L35; brief deliverable 1): ``.t.npy`` present ->
returned as stored; else a uniform grid ``t0 + i / rate`` (i in 0..n_samples-1,
rate = rate_observed_hz, falling back to rate_documented_hz when the observed
grid misses the writer's t1 by more than one sample period) is synthesized
ONLY when rate_status == "documented=observed", or rate_status == "unknown"
with a documented rate and timestamps_source == "synthesized_uniform".
NoTimeAxis for "none_ordinal" and for any channel whose L35 rule (rate_status
in {irregular, documented!=observed, export_grid} or timestamps_source ==
"release") requires a ``.t.npy`` that is missing -- never guessed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from src.data import tier_s
from src.data import windowing

# L35 (`tier_s` `t_required`): .t.npy mandatory for these rate_statuses.
_T_REQUIRED_RATE_STATUSES = frozenset(
    {"irregular", "documented\u2260observed", "export_grid"})


class NoTimeAxis(Exception):
    """none_ordinal, missing L35-mandated .t.npy, or no legal synthesis."""
class TimeAxisMismatch(Exception):
    """Synthesized grid deviates > 1 sample period from segment bounds."""


@dataclass(frozen=True)
class RecordingRef:
    """`<store>/<corpus>/signals/<p>/<s>/<r>/` (spec §1 L23); ids opaque."""

    corpus: str
    participant_id: str
    session_id: str
    recording_id: str
    path: Path


def iter_recordings(store_root: str | Path) -> Iterator[RecordingRef]:
    """One per `<store_root>/<corpus>/signals/**/recording.json`, sorted by
    (corpus, path) -> deterministic; ids from the last three components."""
    store = Path(store_root)
    for corpus_dir in sorted(p for p in store.iterdir() if p.is_dir()):
        for rec_json in sorted(corpus_dir.glob("signals/**/recording.json")):
            parts = rec_json.relative_to(corpus_dir).parts
            yield RecordingRef(
                corpus=corpus_dir.name,
                participant_id=parts[-4],
                session_id=parts[-3],
                recording_id=parts[-2],
                path=rec_json.parent,
            )


def _channel_record(rec: tier_s.Recording, channel_id: str,
                    segment_id: str) -> tier_s.ChannelRecord:
    for record in rec.channels:
        if record.channel_id == channel_id and record.segment_id == segment_id:
            return record
    raise KeyError(f"no channel segment ({channel_id!r}, {segment_id!r})")


def _l35_requires_timestamps(record: tier_s.ChannelRecord) -> bool:
    return (record.rate_status in _T_REQUIRED_RATE_STATUSES
            or record.timestamps_source == "release")


def channel_time_axis(rec: tier_s.Recording, channel_id: str,
                      segment_id: str) -> np.ndarray:
    """Per-sample recording-clock axis (float64 s) for one segment: stored
    ``.t.npy`` as-is, else a uniform grid under the module-docstring legality
    rule. NoTimeAxis for none_ordinal, missing L35-mandated ``.t.npy``, or no
    legal synthesis; TimeAxisMismatch when the grid's last sample is farther
    than 1/rate (+ float64 slack) from t1_recording_clock_s (empty segment
    skips the check; judgement, pinned by test).
    """
    record = _channel_record(rec, channel_id, segment_id)
    if record.timestamps_source == "none_ordinal":
        raise NoTimeAxis(f"{channel_id}/{segment_id}: none_ordinal has no time "
                         "axis (v1.0.5 L35)")
    stored = rec.timestamps.get((channel_id, segment_id))
    if stored is not None:
        stored = np.asarray(stored, dtype=np.float64)
        if stored.shape[0] != record.n_samples:  # acceptance R2: never let a shifted axis pass silently
            raise TimeAxisMismatch(f"{channel_id}/{segment_id}: .t.npy has {stored.shape[0]} "
                                   f"entries but n_samples is {record.n_samples}")
        return stored
    if _l35_requires_timestamps(record):
        raise NoTimeAxis(f"{channel_id}/{segment_id}: L35 requires a .t.npy "
                         f"(rate_status '{record.rate_status}', timestamps_source "
                         f"'{record.timestamps_source}') but it is missing; refusing to guess")
    doc = record.rate_documented_hz  # parquet round-trips None as NaN: both mean "not documented"
    has_doc = doc is not None and not (isinstance(doc, float) and np.isnan(doc))
    legal = (record.rate_status == "documented=observed") or (
        record.rate_status == "unknown" and has_doc
        and record.timestamps_source == "synthesized_uniform")
    if not legal:
        raise NoTimeAxis(f"{channel_id}/{segment_id}: no legal time axis "
                         f"(rate_status '{record.rate_status}', timestamps_source "
                         f"'{record.timestamps_source}')")
    # Candidate rates in order: observed, then documented (Tier W build #3,
    # Dryad_5hqbzkh6f: adapters write t1 = t0 + (n-1)/rate_documented while
    # rate_observed carries the measured value; under "documented=observed" both
    # rates are declared equivalent, so a grid on either that lands within one
    # sample period of the writer's t1 is legal -- the bounds stay authoritative).
    rates = []
    for r in (record.rate_observed_hz, doc if has_doc else None):
        if r is not None and not (isinstance(r, float) and np.isnan(r)) and r > 0 \
                and r not in rates:
            rates.append(float(r))
    if not rates:
        raise NoTimeAxis(f"{channel_id}/{segment_id}: uniform grid needs a "
                         f"positive rate (observed/doc {record.rate_observed_hz}/"
                         f"{record.rate_documented_hz})")
    mismatches = []
    for rate in rates:
        axis = (record.t0_recording_clock_s
                + np.arange(record.n_samples, dtype=np.float64) / rate)
        if not record.n_samples:
            return axis
        last = axis[-1]
        tolerance = (1.0 + 1e-9) / rate
        if np.isfinite(last) and abs(last - record.t1_recording_clock_s) <= tolerance:
            return axis
        mismatches.append(f"rate {rate!r} -> last sample {last!r}")
    raise TimeAxisMismatch(f"{channel_id}/{segment_id}: synthesized grid "
                           f"{'; '.join(mismatches)}; t1 {record.t1_recording_clock_s!r}; "
                           "writer's segment bounds are authoritative")
    return axis


@dataclass(frozen=True)
class ChannelSlice:
    """Sliced channel over half-open [start_s, end_s), clock-ordered;
    segment_ids per sample (judgement, pinned by test)."""

    values: np.ndarray
    mask: np.ndarray
    t: np.ndarray
    segment_ids: np.ndarray
    n_valid: int
    observed_fraction: float
    valid_fraction: float | None


def _channel_segments(rec: tier_s.Recording, channel_id: str) -> list[tier_s.ChannelRecord]:
    rows = [r for r in rec.channels if r.channel_id == channel_id]
    if not rows:
        raise KeyError(f"no channel '{channel_id}' in recording")
    return sorted(rows, key=lambda r: (r.t0_recording_clock_s, r.t1_recording_clock_s))


def _channel_rate(record: tier_s.ChannelRecord) -> float | None:
    # parquet round-trips None as NaN; NaN != NaN would make two identical rateless
    # (irregular) segments "disagree" in the L29 read guard (WDDFIS e4_ibi, Tier W
    # build #4), so a NaN rate is normalised to None here.
    for r in (record.rate_observed_hz, record.rate_documented_hz):
        if r is not None and not (isinstance(r, float) and np.isnan(r)):
            return r
    return None


def _cached_time_axis(rec: tier_s.Recording, channel_id: str,
                      record: tier_s.ChannelRecord) -> tuple[np.ndarray, bool]:
    """channel_time_axis memoised on the Recording (keyed by the segment's
    bounds and rates, so an edited ChannelRecord misses), plus whether the
    axis is non-decreasing. Tier W final3 build: rebuilding a full-length
    uniform grid per window made DMDT_EXP3 ~15x slower than needed. Arrays are
    read-only; slicing copies."""
    cache = rec.__dict__.setdefault("_time_axis_cache", {})
    key = (channel_id, record.segment_id, record.n_samples, record.t0_recording_clock_s,
           record.t1_recording_clock_s, record.rate_observed_hz, record.rate_documented_hz,
           record.rate_status, record.timestamps_source, id(rec.timestamps.get((channel_id, record.segment_id))))
    key = repr(key)  # NaN rates (parquet None) must still hit
    hit = cache.get(key)
    if hit is None:
        axis = channel_time_axis(rec, channel_id, record.segment_id)
        axis = np.array(axis, dtype=np.float64, copy=True)
        axis.setflags(write=False)
        ordered = bool(axis.size < 2 or np.all(axis[1:] >= axis[:-1]))  # NaN anywhere -> False
        hit = cache[key] = (axis, ordered)
    return hit


def slice_channel(rec: tier_s.Recording, channel_id: str, start_s: float,
                  end_s: float, states: tuple[str, ...] | None = None) -> ChannelSlice:
    """Native samples with `start_s <= t < end_s` (half-open, judgement,
    pinned by test), concatenated across segments in clock order; unobserved
    time never filled, nothing resampled. NoTimeAxis for channels without a
    legal axis; ValueError when end_s <= start_s. observed_fraction = clipped
    segment bounds / span; valid_fraction = n_valid / (observed duration x
    channel rate), None for irregular/rateless, else 0.0 or the ratio.
    ``states`` restricts the segments used (None = every segment)."""
    if end_s <= start_s:
        raise ValueError(f"slice span must have end_s > start_s: [{start_s}, {end_s})")
    segments = _channel_segments(rec, channel_id)
    if states is not None:  # e.g. ("present",): a present_invalid segment of an otherwise present channel is
        # unobserved time, never data (review UNIVERSE: 498 windows emitted SCL 0 from invalid EDA)
        kept = [r for r in segments if r.channel_state in states]
        segments = kept or segments[:1]
        if not kept:  # nothing in an allowed state: an empty slice with the channel's dtype
            return ChannelSlice(np.empty(0, dtype=np.asarray(rec.arrays[(channel_id, segments[0].segment_id)]).dtype),
                                np.empty(0, np.uint8), np.empty(0, np.float64), np.empty(0, dtype="<U0"),
                                0, 0.0, 0.0)
    values, masks, times, seg_ids = [], [], [], []
    observed_s = 0.0
    for record in segments:
        axis, ordered = _cached_time_axis(rec, channel_id, record)
        if ordered:  # non-decreasing axis: the half-open selection is one contiguous run
            keep = slice(int(np.searchsorted(axis, start_s, "left")), int(np.searchsorted(axis, end_s, "left")))
            n_keep = max(0, keep.stop - keep.start)
        else:
            keep = (axis >= start_s) & (axis < end_s)
            n_keep = int(keep.sum())
        if n_keep:
            values.append(rec.arrays[(channel_id, record.segment_id)][keep])
            masks.append(rec.masks[(channel_id, record.segment_id)][keep])
            times.append(axis[keep])
            seg_ids.append(np.repeat(record.segment_id, n_keep))
        # segment covers [t0, t1 + 1/rate): t1 is the last sample's time (review DREAMER: windows ending
        # at the recording end had observed_fraction 1 - 1/(fs*60) < 1.0 and lost every feature)
        observed_s += max(0.0, min(end_s, _segment_end(record)) - max(start_s, record.t0_recording_clock_s))
    if not values:
        dtype = np.asarray(rec.arrays[(channel_id, segments[0].segment_id)]).dtype
        values = np.empty(0, dtype=dtype)
        masks, times = np.empty(0, np.uint8), np.empty(0, dtype=np.float64)
        seg_ids = np.empty(0, dtype="<U0")
    else:
        values, masks = np.concatenate(values), np.concatenate(masks)
        times, seg_ids = np.concatenate(times), np.concatenate(seg_ids)
    # Per-SAMPLE validity: a (n, k) per-axis mask (PPG-DaLiA wrist_acc; Tier W build
    # #3) counts a sample valid only when every axis is code 0 -- never n x k entries,
    # which pushed valid_fraction to k.
    valid_rows = np.all(masks == 0, axis=1) if masks.ndim == 2 else (masks == 0)
    n_valid = int(np.count_nonzero(valid_rows))
    rates = {(_channel_rate(r), r.rate_status, getattr(r, "rate_observed_method", None)) for r in segments}
    if len(rates) > 1:  # acceptance R1 + Sonnet REQUIRED-1 (2026-09-21): the read guard checks the same
        # (rate, status, method) triple as tier_s.assert_channel_rate_uniform enforces at write time (L29)
        raise ValueError(f"{channel_id}: segments disagree on rate/rate_status/method {sorted(map(str, rates))}; "
                         "spec L29 defines one observed rate per channel")
    rate = _channel_rate(segments[0])
    if rate is None or rate <= 0 or segments[0].rate_status == "irregular":
        valid_fraction = None
    else:
        # Expected sample count = max(samples present, observed duration x rate). The
        # duration alone under-counts by one sample period per segment (t1 is the LAST
        # sample's time), so many short release segments (ASCERTAIN ECG: 59-sample
        # segments) or a 1/median_dt rate with ~1e-10 float error gave fractions of
        # 1.003 / 1.0000000002 and CanonicalWindow's [0, 1] check refused whole corpora
        # (Tier W state build 2026-09-22). Missing samples inside the observed span
        # still lower the fraction; extra density is an L29 rate matter, not dropout.
        expected = max(float(len(values)), observed_s * rate)
        valid_fraction = n_valid / expected if expected > 0 else 0.0
    return ChannelSlice(values, masks, times, seg_ids, n_valid, min(1.0, observed_s / (end_s - start_s)),
                        valid_fraction)


def recording_channels(rec: tier_s.Recording, *, roles=None, kinds=None,
                       tier_kinds=None, exclude_none_ordinal=True) -> list[tier_s.ChannelRecord]:
    """Segment rows of rec.channels filtered by role/kind/tier_kind (each a
    collection of allowed values; None = no constraint); none_ordinal excluded
    by default. De-duplicated by channel_id, first occurrence kept."""
    out, seen = [], set()
    for record in rec.channels:
        if exclude_none_ordinal and record.timestamps_source == "none_ordinal":
            continue
        if roles is not None and record.role not in roles:
            continue
        if kinds is not None and record.kind not in kinds:
            continue
        if tier_kinds is not None and record.tier_kind not in tier_kinds:
            continue
        if record.channel_id not in seen:
            seen.add(record.channel_id)
            out.append(record)
    return out


# CLAS artefact_note loss-census pattern (brief deliverable 1); Phase C will
# promote it to a structured field.
LOSS_CENSUS_PREFIX = "loss census:"


def lossy_blocks(rec: tier_s.Recording) -> list[tuple[float, float]]:
    """(onset_s, offset_s) of artefact_note events whose notes start with the
    loss-census pattern (CLAS layout), sorted by onset; instant notes (offset
    None/NaN after the parquet round-trip) skipped; [] when none."""
    blocks = [(e.onset_s, e.offset_s) for e in rec.events
              if e.kind == "artefact_note" and e.offset_s is not None
              and e.offset_s == e.offset_s
              and str(e.notes or "").startswith(LOSS_CENSUS_PREFIX)]
    return sorted(blocks, key=lambda b: b[0])


def _intersects(span: tuple[float, float], blocks) -> bool:
    return any(span[0] < b1 and b0 < span[1] for b0, b1 in blocks)


def windows_from_events(rec: tier_s.Recording, window_s: float, step_s=None,
                        min_fraction: float = 1.0, finest_rate_hz: float | None = None,
                        ) -> tuple[list[windowing.WindowSpan], dict]:
    """Thin wrapper over windowing.phase_aligned_windows_from_events on
    rec.events; the spans are returned unchanged. The report additionally
    carries 'in_lossy_block' (bools aligned with the spans; half-open
    intersection) and 'lossy_blocks'."""
    spans, report = windowing.phase_aligned_windows_from_events(
        rec.events, window_s, step_s, min_fraction, finest_rate_hz)
    blocks = lossy_blocks(rec)
    report["in_lossy_block"] = [_intersects((s.start_s, s.end_s), blocks) for s in spans]
    report["lossy_blocks"] = blocks
    lo, hi = signal_support(rec)
    # events may extend past the recorded signal (nominal protocol/label spans; review v2): flag windows
    # that are not fully inside the observed channel extent — consumers must drop or truncate them
    report["outside_signal_support"] = [not (lo is not None and s.start_s >= lo and s.end_s <= hi) for s in spans]
    report["signal_support"] = (lo, hi)
    return spans, report


def signal_support(rec: tier_s.Recording) -> tuple[float | None, float | None]:
    """[min t0, max t1] over the recording's `present` channel segments on the recording clock
    ((None, None) for an event-only recording)."""
    rows = [c for c in rec.channels if c.channel_state == "present"]
    if not rows:
        return None, None
    return (min(float(c.t0_recording_clock_s) for c in rows), max(float(c.t1_recording_clock_s) for c in rows))


GRID_END_SLACK_S = 1e-3


def _segment_end(c) -> float:
    """End of the interval a segment covers: t1 (last sample time) + 1/rate for a
    positive finite rate; t1 as-is for irregular/event channels."""
    r = c.rate_observed_hz if c.rate_observed_hz is not None else c.rate_documented_hz
    try:
        r = float(r)
    except (TypeError, ValueError):
        r = float("nan")
    t1 = float(c.t1_recording_clock_s)
    return t1 + 1.0 / r if np.isfinite(r) and r > 0 and int(c.n_samples) > 0 else t1


def session_grid_windows_label_free(rec: tier_s.Recording, window_s: float,
                                    step_s: float | None = None,
                                    min_fraction: float = 1.0,
                                    finest_rate_hz: float | None = None,
                                    ) -> tuple[list[windowing.WindowSpan], dict]:
    """LABEL-FREE session grid (brief amendment, NVM-P001 Sonnet review R1):
    exactly one run per recording spanning [0.0, rec_end] with
    ``rec_end = max(segment end)`` over all channels (segment end = t1 + one sample
    period for sampled channels: t1 is the LAST SAMPLE's time, so a 60-s recording ends
    at 60 - 1/fs — review v2 BioVidEmoDB2, 606 one-minute recordings lost), labels [None],
    passed to ``windowing.session_grid_windows``; never reads events for run or
    label construction (QC flags come from artefact_note events only, as in
    ``windows_from_events``). The report carries ``rec_end``, ``n_windows``, ``lossy_blocks``
    and ``in_lossy_block`` flags (half-open, as windows_from_events);
    ``finest_rate_hz`` is reported but does no rounding (the fixed grid needs
    none). rec_end is 0.0 when the recording has no channels (judgement)."""
    # + slack of 1 ms: release timestamps a microsecond short of the nominal grid (BioVidEmoDB2: 72 one-minute
    # recordings spanning 59.998046 s) must still yield their 60-s window
    rec_end = max((_segment_end(c) for c in rec.channels), default=-GRID_END_SLACK_S) + GRID_END_SLACK_S
    spans = windowing.session_grid_windows([0.0], [rec_end], [None],
                                           window_s, step_s, min_fraction)
    blocks = lossy_blocks(rec)
    report = {"window_s": float(window_s),
              "step_s": float(window_s if step_s is None else step_s),
              "min_fraction": float(min_fraction),
              "finest_rate_hz": finest_rate_hz,
              "rec_end": float(rec_end),
              "n_windows": len(spans),
              "in_lossy_block": [_intersects((s.start_s, s.end_s), blocks) for s in spans],
              "lossy_blocks": blocks}
    return spans, report