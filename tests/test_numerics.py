import numpy as np
import pytest
from cardiac_index import Intervals, fit_reference, window_index
from cardiac_index.core import misfit, window_reference
from cardiac_index.geometry import distance, embedding
from cardiac_index.intervals import vectors


@pytest.mark.parametrize("u", [[0.1, 0.2, 0.8, 0.9], [0.1, 0.1, 0.1], [0.9], [0.03, 0.17, 0.37, 0.6]])
def test_ecdf_formula(u):
    u = np.asarray(u)
    points = np.unique(u)
    right = np.array([(u <= p).mean() for p in points])
    left = np.array([(u < p).mean() for p in points])
    plus, minus = max(right - points), max(points - left)
    k, s = misfit(u)
    assert k == pytest.approx(np.sqrt(len(u)) * max(plus, minus))
    assert s == pytest.approx(np.sqrt(len(u)) * (plus - minus))


def test_distance_identical_and_affine():
    rng = np.random.default_rng(0)
    p = embedding(rng.normal(size=(30, 4)))
    q = embedding(rng.normal(size=(30, 4)) + 0.3)
    assert distance(p, p) < 1e-10
    a = rng.normal(size=(5, 5)) + 3 * np.eye(5)
    assert distance(a @ p @ a.T, a @ q @ a.T) == pytest.approx(distance(p, q), abs=1e-9)


def test_interval_units_invariance(intervals):
    ref = fit_reference(intervals, (0, 180))
    shifted = Intervals(intervals.t * 1000 + 30, intervals.rr * 1000, intervals.valid,
                        intervals.run, intervals.start * 1000 + 30, intervals.end * 1000 + 30)
    x = vectors(intervals, ref.center, ref.scale)
    y = vectors(shifted, ref.center * 1000, ref.scale * 1000)
    np.testing.assert_allclose(x, y, atol=1e-12)
    assert distance(embedding(x[:100]), embedding(x[300:400])) == pytest.approx(
        distance(embedding(y[:100]), embedding(y[300:400])), abs=1e-10)


def test_no_interval_or_vector_bridges_runs():
    t = np.r_[np.arange(0, 10, 0.8), np.arange(20, 30, 0.8)]
    iv = Intervals.from_beats(t)
    assert np.all(iv.rr < 1)
    v = vectors(iv, 0.8, 0.01)
    start = np.flatnonzero(np.r_[True, np.diff(iv.run) != 0])
    for i in start:
        assert np.isnan(v[i:i + 3]).all()


def test_calibration_cannot_reach_before_rest(intervals):
    ref = fit_reference(intervals, (60, 240))
    cal = ref.calibration
    assert np.all(cal.t - cal.rr >= 60)
    assert np.isnan(vectors(cal, ref.center, ref.scale)[:3]).all()
    altered = Intervals.from_beats(np.r_[np.arange(0, 59, 0.5),
                                         intervals.t[intervals.t >= 59]], start=0, end=600)
    # Use identical closing/opening intervals inside rest despite different earlier beats.
    other = fit_reference(altered, (60, 240))
    np.testing.assert_allclose(ref.online_spd, other.online_spd, atol=1e-10)
    p, med = window_reference(ref, 30)
    q, other_med = window_reference(other, 30)
    np.testing.assert_allclose(p, q, atol=1e-10)
    np.testing.assert_allclose(med, other_med, atol=1e-10)


def test_evaluation_vectors_reach_back(intervals, reference):
    s = 300
    idx = intervals.select(s, s + 10)
    v = vectors(intervals, reference.center, reference.scale)
    assert np.isfinite(v[idx[0]]).all()
    assert intervals.t[idx[0] - 3] - intervals.rr[idx[0] - 3] < s


@pytest.mark.parametrize("window", [10, 15, 30, 60, 90, 120])
def test_supported_windows(intervals, reference, window):
    result = window_index(intervals, reference, window=window)
    assert result.I.notna().all()
    assert result.score.between(0, 100).all()


def test_ms_rr_reader(beats):
    iv = Intervals.from_rr(np.diff(beats) * 1000, units="ms")
    np.testing.assert_allclose(iv.t, beats[1:], atol=1e-10)


def test_bad_rest_and_constant_intervals():
    iv = Intervals.from_beats(np.arange(200))
    with pytest.raises(ValueError, match="at least 60"):
        fit_reference(iv, (0, 30))
    with pytest.raises(ValueError, match="variation"):
        fit_reference(iv, (0, 180))


def test_excluded_rest_cannot_be_rehabilitated(intervals):
    excluded = intervals.t < 180
    iv = Intervals(intervals.t, intervals.rr, intervals.valid, intervals.run, 0, 600,
                   excluded=excluded)
    assert not iv.valid[excluded].any()
    assert not iv.causal_valid[excluded].any()
    sub = iv.subset(0, 180)
    assert sub.excluded.all()
    with pytest.raises(ValueError, match="valid intervals"):
        fit_reference(iv, (0, 180))


def test_partial_exclusions_survive_rest_cleaning(intervals):
    excluded = np.zeros(len(intervals.t), bool)
    excluded[40:44] = True
    iv = Intervals(intervals.t, intervals.rr, intervals.valid, intervals.run, 0, 600,
                   excluded=excluded)
    ref = fit_reference(iv, (0, 180))
    assert ref.calibration.excluded.sum() == 4
    assert not ref.calibration.valid[ref.calibration.excluded].any()
    assert not ref.calibration.causal_valid[ref.calibration.excluded].any()
    assert not ref.online_context.causal_valid[ref.online_context.excluded].any()


def test_windows_are_retrospective_offline_outputs(beats, reference):
    common = beats[beats <= 320]
    common = np.r_[common, common[-1] + np.cumsum(np.full(5, 1.1))]
    cut = common[-1] + 0.01
    outputs = []
    for continuation in (0.8, 1.1):
        times = np.r_[common, common[-1] + np.cumsum(np.full(80, continuation))]
        iv = Intervals.from_beats(times)
        table = window_index(iv, reference, window=30, step=cut - 30)
        outputs.append(float(table.loc[np.isclose(table.t0, cut - 30), "I"].iloc[0]))
    assert abs(outputs[0] - outputs[1]) > 0.1
