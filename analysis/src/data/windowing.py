"""Pure window-span planners shared by physiological dataset adapters.

The planners operate only on elapsed seconds and labels.  Signal slicing and
quality control remain the responsibility of the adapter, which keeps this
module deterministic and straightforward to test.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class WindowSpan:
    """One planned window and its provenance within a condition run.

    ``phase_b`` stays null for session-grid rows (spec section 2: naturalistic
    events join at model time by overlap with ``onset_uncertainty_s``);
    the events-table path sets it from the bounding event.
    """

    label: Any
    run_index: int
    start_s: float
    end_s: float
    relative_time_from_phase_onset_s: float
    phase_b: Any = None


def _validated_runs(
    run_starts_s: Sequence[float],
    run_ends_s: Sequence[float],
    run_labels: Sequence[Any],
    window_s: float,
    step_s: float | None,
    min_fraction: float,
) -> tuple[list[tuple[float, float, Any]], float]:
    if not (len(run_starts_s) == len(run_ends_s) == len(run_labels)):
        raise ValueError("run starts, ends, and labels must have equal lengths")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    step = window_s if step_s is None else step_s
    if step <= 0:
        raise ValueError("step_s must be positive")
    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must be in (0, 1]")

    runs: list[tuple[float, float, Any]] = []
    previous_end: float | None = None
    for start, end, label in zip(run_starts_s, run_ends_s, run_labels):
        start_f, end_f = float(start), float(end)
        if end_f < start_f:
            raise ValueError("each run end must be at or after its start")
        if previous_end is not None and start_f < previous_end:
            raise ValueError("condition runs must be ordered and non-overlapping")
        runs.append((start_f, end_f, label))
        previous_end = end_f
    return runs, float(step)


def phase_aligned_windows(
    run_starts_s: Sequence[float],
    run_ends_s: Sequence[float],
    run_labels: Sequence[Any],
    window_s: float,
    step_s: float | None = None,
    min_fraction: float = 1.0,
) -> list[WindowSpan]:
    """Tile every condition run from its own onset without crossing a run.

    With the default ``min_fraction=1.0``, only full-length windows are
    returned.  A smaller fraction permits one or more trailing partial
    windows when the remaining duration meets that fraction of ``window_s``.
    """

    runs, step = _validated_runs(
        run_starts_s, run_ends_s, run_labels, window_s, step_s, min_fraction
    )
    spans: list[WindowSpan] = []
    required = float(window_s) * min_fraction
    for run_index, (run_start, run_end, label) in enumerate(runs):
        start = run_start
        while start < run_end:
            available = run_end - start
            if available + 1e-12 < required:
                break
            end = min(start + float(window_s), run_end)
            spans.append(
                WindowSpan(
                    label=label,
                    run_index=run_index,
                    start_s=start,
                    end_s=end,
                    relative_time_from_phase_onset_s=start - run_start,
                )
            )
            start += step
    return spans


def session_grid_windows(
    run_starts_s: Sequence[float],
    run_ends_s: Sequence[float],
    run_labels: Sequence[Any],
    window_s: float,
    step_s: float | None = None,
    min_fraction: float = 1.0,
    *,
    session_start_s: float = 0.0,
    session_end_s: float | None = None,
) -> list[WindowSpan]:
    """Tile a fixed session grid and label each span by its midpoint.

    This reproduces the M1 adapter convention: the grid begins at session
    time zero and may cross condition boundaries.  ``run_index=-1`` and a
    ``None`` label mark a midpoint outside all supplied runs.
    """

    runs, step = _validated_runs(
        run_starts_s, run_ends_s, run_labels, window_s, step_s, min_fraction
    )
    if session_end_s is None:
        session_end_s = max((end for _, end, _ in runs), default=session_start_s)
    session_start = float(session_start_s)
    session_end = float(session_end_s)
    if session_end < session_start:
        raise ValueError("session_end_s must be at or after session_start_s")

    spans: list[WindowSpan] = []
    required = float(window_s) * min_fraction
    start = session_start
    while start < session_end:
        available = session_end - start
        if available + 1e-12 < required:
            break
        end = min(start + float(window_s), session_end)
        midpoint = start + (end - start) / 2.0
        run_index = -1
        label = None
        relative = 0.0
        for index, (run_start, run_end, run_label) in enumerate(runs):
            if run_start <= midpoint < run_end:
                run_index = index
                label = run_label
                relative = start - run_start
                break
        spans.append(WindowSpan(label, run_index, start, end, relative))
        start += step
    return spans


def condition_run_report(
    run_starts_s: Sequence[float],
    run_ends_s: Sequence[float],
    run_labels: Sequence[Any],
    window_s: float,
) -> dict[str, Any]:
    """Summarize raw condition runs before window QC or exclusion.

    The per-run records retain repeated labels and therefore make discarded
    short runs and unused tails auditable. ``by_label`` is a compact aggregate
    intended for adapter-level provenance reports.
    """
    runs, _ = _validated_runs(
        run_starts_s, run_ends_s, run_labels, window_s, window_s, 1.0
    )
    by_label: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {
            "n_runs": 0,
            "total_duration_s": 0.0,
            "unused_tail_s": 0.0,
            "n_short_runs": 0,
            "short_run_seconds": 0.0,
        }
    )
    records: list[dict[str, Any]] = []
    for run_index, (start, end, label) in enumerate(runs):
        duration = end - start
        n_full = int((duration + 1e-12) // float(window_s))
        tail = max(0.0, duration - n_full * float(window_s))
        short = duration + 1e-12 < float(window_s)
        key = str(label)
        aggregate = by_label[key]
        aggregate["n_runs"] += 1
        aggregate["total_duration_s"] += duration
        aggregate["unused_tail_s"] += duration if short else tail
        if short:
            aggregate["n_short_runs"] += 1
            aggregate["short_run_seconds"] += duration
        records.append(
            {
                "run_index": run_index,
                "label": label,
                "start_s": start,
                "end_s": end,
                "duration_s": duration,
                "unused_tail_s": duration if short else tail,
                "shorter_than_window": short,
            }
        )
    return {"window_s": float(window_s), "by_label": dict(by_label), "runs": records}


def round_origin_to_rate(origin_s: float, finest_rate_hz: float) -> float:
    """Round a window origin to the reference clock's finest observed rate
    before caching, closing the E005 order-dependence (spec section 2)."""
    if finest_rate_hz <= 0:
        raise ValueError("finest_rate_hz must be positive")
    return round(float(origin_s) * float(finest_rate_hz)) / float(finest_rate_hz)


def finest_observed_rate_hz(rates_hz: Iterable[float]) -> float:
    """The finest (highest) finite positive observed rate on the reference clock."""
    finite = [float(r) for r in rates_hz if r is not None and r == r and float(r) > 0]
    if not finite:
        raise ValueError("no finite positive rate provided")
    return max(finite)


def transition_locked_keep_mask(
    onset_uncertainty_s: Sequence[float | None],
    leak_risk: Sequence[str],
    step_s: float,
) -> list[bool]:
    """Spec section 1 (events bullet 3): an event is excluded from
    transition-locked cells when leak_risk != "none" or onset_uncertainty_s >
    step; NaN/None (NOT STATED) counts as exceeding every window step.
    ``u == step`` is kept (the rule is strictly greater)."""
    if len(onset_uncertainty_s) != len(leak_risk):
        raise ValueError("onset_uncertainty_s and leak_risk must have equal lengths")
    keep: list[bool] = []
    for u, risk in zip(onset_uncertainty_s, leak_risk):
        keep.append(
            risk == "none" and u is not None and u == u and float(u) <= float(step_s)
        )
    return keep


def phase_aligned_windows_from_events(
    events: Sequence[Any],
    window_s: float,
    step_s: float | None = None,
    min_fraction: float = 1.0,
    finest_rate_hz: float | None = None,
) -> tuple[list[WindowSpan], dict]:
    """Events-table path of ``phase_aligned_windows`` (tier_s.EventRecord in).

    Each kept span event (offset_s not None) is tiled from its onset with the
    same accumulation numerics as ``phase_aligned_windows``; when
    ``finest_rate_hz`` is given, origins are rounded to the reference clock's
    finest observed rate first (spec section 2). Events failing the
    transition-locked rule (section 1, events bullet 3) produce no windows;
    their count and reasons are reported per corpus. Span ``label`` carries
    the source event record and ``phase_b`` the event's own phase label.
    Returns ``(spans, report)``.
    """
    step = float(window_s if step_s is None else step_s)
    starts: list[float] = []
    ends: list[float] = []
    labels: list[Any] = []
    exclusions: list[dict[str, str]] = []
    n_span = 0
    for event in sorted(events, key=lambda e: float(e.onset_s)):
        if event.offset_s is None:
            continue  # instant events (markers, self-reports) tile nothing
        n_span += 1
        risk = event.leak_risk
        u = event.onset_uncertainty_s
        if risk != "none":
            reason = f"leak_risk:{risk}"
        elif u is None or u != u:
            reason = "onset_uncertainty_not_stated"
        elif float(u) > step:
            reason = "onset_uncertainty_exceeds_step"
        else:
            reason = None
        if reason is None:
            origin = float(event.onset_s)
            if finest_rate_hz is not None:
                origin = round_origin_to_rate(origin, finest_rate_hz)
            if origin >= float(event.offset_s):
                reason = "empty_after_rounding"
            else:
                starts.append(origin)
                ends.append(float(event.offset_s))
                labels.append(event)
        if reason is not None:
            exclusions.append({"event_id": event.event_id, "reason": reason})
    spans = phase_aligned_windows(starts, ends, labels, window_s, step, min_fraction)
    spans = [
        WindowSpan(s.label, s.run_index, s.start_s, s.end_s,
                   s.relative_time_from_phase_onset_s, phase_b=s.label.phase_b)
        for s in spans
    ]
    report = {
        "window_s": float(window_s),
        "step_s": step,
        "min_fraction": float(min_fraction),
        "finest_rate_hz": finest_rate_hz,
        "n_events": len(events),
        "n_span_events": n_span,
        "n_excluded_events": len(exclusions),
        "exclusions": exclusions,
        "n_windows": len(spans),
    }
    return spans, report
