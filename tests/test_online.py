import numpy as np
import pytest
from cardiac_index import Intervals, fit_reference, beat_index
from cardiac_index.online import causal_smooth, _beat_components, GRID


@pytest.mark.parametrize("tau", [10, 30, 60])
@pytest.mark.parametrize("smooth", [0, 20])
def test_future_beats_never_change_past(beats, reference, tau, smooth):
    original = Intervals.from_beats(beats, start=0, end=600)
    past = beats[beats <= 350]
    future = past[-1] + np.cumsum(0.42 + 0.03 * np.sin(np.arange(500)))
    changed = Intervals.from_beats(np.r_[past, future[future <= 600]], start=0, end=600)
    a = beat_index(original, reference, tau=tau, smooth=smooth)
    b = beat_index(changed, reference, tau=tau, smooth=smooth)
    # Entire component state, gates, score and EMA must remain unchanged.
    cols = ["K", "D", "S", "I", "score", "coverage"]
    np.testing.assert_allclose(a.loc[a.t <= 350, cols], b.loc[b.t <= 350, cols], equal_nan=True, atol=0)


def test_true_grid_missing_seconds_and_warmup(beats, reference):
    kept = beats[(beats < 250) | (beats > 275)]
    iv = Intervals.from_beats(kept, start=0, end=600)
    out = beat_index(iv, reference, tau=30)
    np.testing.assert_array_equal(out.t, np.arange(601))
    assert out.loc[out.t < 30, "I"].isna().all()
    assert out.loc[out.t.between(253, 275), "I"].isna().all()
    first = kept[kept > 275][0]
    assert out.loc[(out.t >= first) & (out.t < first + 30), "I"].isna().all()
    assert out.loc[out.t.between(320, 340), "I"].notna().all()


def test_grid_uses_last_beat_at_or_before_second(intervals, reference):
    raw, _ = _beat_components(intervals, reference, 30)
    out = beat_index(intervals, reference, smooth=0)
    at = np.searchsorted(intervals.t, out.t, side="right") - 1
    good = out.K.notna().to_numpy()
    np.testing.assert_array_equal(out.loc[good, ["K", "D", "S"]], raw[at[good]])


def test_elapsed_time_decay_including_invalid_beats(reference):
    rr = np.array([0.8, 0.9, 2.7, 0.7, 0.8])
    valid = np.array([True, True, False, True, True])
    iv = Intervals(np.cumsum(rr), rr, valid, np.zeros(5, int), causal_valid=valid)
    raw, _ = _beat_components(iv, reference, 10)
    u = reference.model.rescale(rr)
    # Explicit weights use the actual age of each valid beat, including elapsed invalid RR.
    for k in range(len(rr)):
        idx = np.flatnonzero(valid[:k + 1])
        weight = np.exp(-(iv.t[k] - iv.t[idx]) / 10)
        f = ((u[idx, None] <= GRID) * weight[:, None]).sum(0) / weight.sum()
        neff = weight.sum() ** 2 / (weight ** 2).sum()
        dev = f - GRID
        assert raw[k, 0] == pytest.approx(np.sqrt(neff) * np.max(np.abs(dev)))
        assert raw[k, 2] == pytest.approx(np.sqrt(neff) * (dev.max() - (-dev).max()))


def test_quality_gate(intervals, reference):
    valid = intervals.causal_valid.copy()
    valid[(intervals.t > 250) & (intervals.t < 290)] = False
    iv = Intervals(intervals.t, intervals.rr, intervals.valid, intervals.run, 0, 600, valid)
    out = beat_index(iv, reference)
    assert out.loc[out.t.between(275, 290), "I"].isna().all()


def test_ema_holds_nans_and_resets():
    x = np.array([2.0, 4.0, np.nan, 6.0, *([np.nan] * 6), 10.0])
    out = causal_smooth(x, 20)
    a = 1 - np.exp(-1 / 20)
    assert out[1] == pytest.approx(2 + a * 2)
    assert np.isnan(out[2])
    assert out[3] == pytest.approx(out[1] + a * (6 - out[1]))
    assert out[-1] == 10
    np.testing.assert_array_equal(causal_smooth(x, 0), x)


def test_insufficient_calibration_does_not_use_rest_endpoint(intervals):
    ref = fit_reference(intervals, (0, 60))
    with pytest.raises(ValueError, match="at least 30 defined seconds"):
        beat_index(intervals, ref, tau=60)


def test_raw_index_uses_its_own_calibration(intervals, reference):
    smoothed = beat_index(intervals, reference, smooth=20)
    raw = beat_index(intervals, reference, smooth=0)
    np.testing.assert_array_equal(smoothed.I_raw, raw.I)
    assert (30, 20) in reference.online_medians and (30, 0) in reference.online_medians


def test_scored_recording_does_not_change_calibration(intervals):
    ref = fit_reference(intervals, (60, 240))
    whole = beat_index(intervals, ref)
    later = intervals.subset(300, 600)
    other = beat_index(later, ref)
    assert other.I.notna().any()
    # Calibration uses the stored original context, regardless of evaluation clock.
    from cardiac_index.online import calibration_medians
    med = calibration_medians(ref, 30, 20).copy()
    fresh = fit_reference(intervals, (60, 240))
    beat_index(later, fresh)
    np.testing.assert_array_equal(med, fresh.online_medians[(30, 20)])


def test_run_ids_do_not_reset_connected_online_filters(intervals, reference):
    runs = intervals.run.copy()
    runs[200:] += 1
    relabelled = Intervals(intervals.t, intervals.rr, intervals.valid, runs, 0, 600)
    a = beat_index(intervals, reference)
    b = beat_index(relabelled, reference)
    np.testing.assert_array_equal(a[["K", "D", "S", "I", "coverage"]], b[["K", "D", "S", "I", "coverage"]])


def test_causal_cleaner_restarts_at_short_disconnection():
    # Previous slow beats must not affect a new fast connected stretch,
    # even when detector run labels are unchanged and the gap is below 5 s.
    rr = np.r_[np.ones(12), np.full(8, 0.5)]
    t = np.cumsum(rr)
    t[12:] += 0.01
    iv = Intervals(t, rr, np.ones(len(rr), bool), np.zeros(len(rr), int))
    assert iv.causal_valid.all()


def test_rr_input_retains_long_invalid_interval(reference):
    rr = np.r_[np.full(60, 0.8), 40.0, np.full(100, 0.8)]
    iv = Intervals.from_rr(rr, excluded=np.zeros(len(rr), bool))
    assert len(iv.rr) == len(rr) and iv.rr[60] == 40
    out = beat_index(iv, reference, tau=10)
    closing = iv.t[60]
    assert out.loc[(out.t >= closing) & (out.t < closing + 10), "I"].isna().all()
