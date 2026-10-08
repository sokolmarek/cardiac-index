"""windowing schema-v2: events-table path, origin rounding, transition-locked
exclusion (spec section 1 events bullet 3; section 2 rounding; phase_b null
for session-grid rows)."""

import pytest

from src.data.tier_s import EventRecord
from src.data.windowing import (
    finest_observed_rate_hz,
    phase_aligned_windows_from_events,
    round_origin_to_rate,
    session_grid_windows,
    transition_locked_keep_mask,
)

NAN = float("nan")


def _event(eid, onset, offset, u=0.0, leak="none", phase="challenge"):
    return EventRecord(
        event_id=eid, onset_s=onset, offset_s=offset, kind="protocol_element",
        label_a=eid, phase_b=phase, challenge_type=None, source="marker",
        onset_uncertainty_s=u, onset_uncertainty_source="hardware_marker",
        element_index=1, repetition_index=1, anchor_eligible=False, leak_risk=leak)


def test_round_origin_to_rate():
    assert round_origin_to_rate(1.23456, 100.0) == pytest.approx(1.23)
    assert round_origin_to_rate(0.0, 700.0) == 0.0
    with pytest.raises(ValueError):
        round_origin_to_rate(1.0, 0.0)


def test_finest_observed_rate_hz():
    assert finest_observed_rate_hz([4.0, 700.0, 64.0, None, NAN]) == 700.0
    with pytest.raises(ValueError):
        finest_observed_rate_hz([None, NAN])


def test_transition_locked_keep_mask():
    assert transition_locked_keep_mask(
        [0.0, NAN, 3.0, 2.0, 1.0, None],
        ["none", "none", "none", "none", "tag_derived", "none"],
        step_s=2.0,
    ) == [True, False, False, True, False, False]  # u == step kept; NaN/None excluded
    with pytest.raises(ValueError):
        transition_locked_keep_mask([0.0], ["none", "none"], 2.0)


def test_events_path_excludes_and_reports():
    events = [
        _event("kept", 0.0, 120.0),
        _event("leak", 130.0, 190.0, leak="tag_derived"),
        _event("nan_u", 200.0, 260.0, u=NAN),
        _event("big_u", 270.0, 330.0, u=61.0),  # 61 > step 60 => excluded
    ]
    spans, report = phase_aligned_windows_from_events(events, 60.0, step_s=60.0)
    assert [s.label.event_id for s in spans] == ["kept", "kept"]
    assert [(s.start_s, s.end_s, s.phase_b) for s in spans] == [
        (0.0, 60.0, "challenge"), (60.0, 120.0, "challenge")]
    assert report["n_excluded_events"] == 3 and report["n_windows"] == 2
    reasons = {e["event_id"]: e["reason"] for e in report["exclusions"]}
    assert reasons == {
        "leak": "leak_risk:tag_derived",
        "nan_u": "onset_uncertainty_not_stated",
        "big_u": "onset_uncertainty_exceeds_step",
    }


def test_events_path_rounds_origins():
    spans, report = phase_aligned_windows_from_events(
        [_event("a", 0.0004, 120.0)], 60.0, finest_rate_hz=1000.0)
    assert spans[0].start_s == 0.0
    assert spans[0].relative_time_from_phase_onset_s == pytest.approx(0.0)
    assert report["finest_rate_hz"] == 1000.0


def test_events_path_instant_events_tile_nothing():
    spans, report = phase_aligned_windows_from_events([_event("m", 5.0, None)], 60.0)
    assert spans == [] and report["n_span_events"] == 0 and report["n_excluded_events"] == 0


def test_session_grid_phase_b_is_null():
    spans = session_grid_windows([0.0], [120.0], ["x"], 60.0, session_end_s=120.0)
    assert spans and all(s.phase_b is None for s in spans)
