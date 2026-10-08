import pytest

from src.data.windowing import condition_run_report, phase_aligned_windows, session_grid_windows


def test_phase_aligned_windows_restart_at_each_run_onset():
    spans = phase_aligned_windows(
        [0.0, 48.0], [48.0, 108.0], ["short", "long"], window_s=60.0
    )
    assert [(s.label, s.start_s, s.end_s) for s in spans] == [("long", 48.0, 108.0)]
    assert spans[0].run_index == 1
    assert spans[0].relative_time_from_phase_onset_s == 0.0


def test_phase_aligned_twenty_second_windows_fit_short_run():
    spans = phase_aligned_windows([10.0], [58.0], ["phase"], window_s=20.0)
    assert [(s.start_s, s.end_s, s.relative_time_from_phase_onset_s) for s in spans] == [
        (10.0, 30.0, 0.0),
        (30.0, 50.0, 20.0),
    ]


def test_phase_aligned_thirty_second_window_on_48_second_run():
    spans = phase_aligned_windows([7.0], [55.0], ["phase"], window_s=30.0)
    assert [(s.start_s, s.end_s) for s in spans] == [(7.0, 37.0)]


def test_phase_aligned_never_crosses_boundaries_and_can_return_partial_tail():
    spans = phase_aligned_windows(
        [0.0, 45.0], [45.0, 100.0], ["a", "b"], window_s=30.0, min_fraction=0.5
    )
    assert all(s.end_s <= [45.0, 100.0][s.run_index] for s in spans)
    assert [(s.label, s.start_s, s.end_s) for s in spans] == [
        ("a", 0.0, 30.0),
        ("a", 30.0, 45.0),
        ("b", 45.0, 75.0),
        ("b", 75.0, 100.0),
    ]


def test_session_grid_reproduces_fixed_grid_and_can_cross_boundary():
    spans = session_grid_windows(
        [0.0, 48.0], [48.0, 108.0], ["a", "b"], window_s=60.0, session_end_s=108.0
    )
    assert [(s.label, s.run_index, s.start_s, s.end_s) for s in spans] == [
        ("a", 0, 0.0, 60.0)
    ]
    assert spans[0].relative_time_from_phase_onset_s == 0.0


def test_condition_run_report_counts_short_runs_and_unused_tails():
    report = condition_run_report(
        [0.0, 48.0, 108.0], [48.0, 108.0, 243.0], ["a", "b", "b"], 60.0
    )
    assert report["by_label"]["a"] == {
        "n_runs": 1,
        "total_duration_s": 48.0,
        "unused_tail_s": 48.0,
        "n_short_runs": 1,
        "short_run_seconds": 48.0,
    }
    assert report["by_label"]["b"]["n_runs"] == 2
    assert report["by_label"]["b"]["total_duration_s"] == 195.0
    assert report["by_label"]["b"]["unused_tail_s"] == 15.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"run_starts_s": [0], "run_ends_s": [], "run_labels": ["x"], "window_s": 1},
        {"run_starts_s": [0], "run_ends_s": [1], "run_labels": ["x"], "window_s": 0},
        {"run_starts_s": [0], "run_ends_s": [1], "run_labels": ["x"], "window_s": 1, "min_fraction": 0},
    ],
)
def test_window_planners_reject_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        phase_aligned_windows(**kwargs)
