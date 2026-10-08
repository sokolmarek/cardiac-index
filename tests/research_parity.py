"""Numerical parity against the research implementation in analysis/.

Set CARDIAC_INDEX_RESEARCH_REPO to use a copy of analysis/ elsewhere.
The package itself never imports research modules. A rest beginning at the
recording start has no pre-rest history, so K, S and D should match directly.
For a later rest, the package removes legacy reach-back from the first few
calibration embeddings. Changing their Karcher mean can change D in every
evaluation window, not just the first calibration windows.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from cardiac_index import Intervals, beat_index, window_index, fit_reference
from cardiac_index.core import window_reference
from cardiac_index.geometry import distance


def research_modules():
    root = Path(os.environ.get("CARDIAC_INDEX_RESEARCH_REPO", Path(__file__).parents[1] / "analysis"))
    if not (root / "src/cardiac_index/stream.py").exists():
        pytest.skip("analysis/ is not available")
    sys.path.insert(0, str(root))
    try:
        return tuple(importlib.import_module(f"src.cardiac_index.{name}")
                     for name in ("intervals", "pointprocess", "stream", "riemann"))
    except ImportError as exc:
        pytest.skip(f"Research dependencies are not importable: {exc}")
    finally:
        sys.path.remove(str(root))


@pytest.mark.parametrize("window", [10, 15, 30, 60, 90, 120])
def test_research_window_parity(intervals, reference, window):
    ri, pp, stream, geom = research_modules()
    riv = ri.Intervals(intervals.t, intervals.rr, intervals.valid, intervals.run)
    model = pp.fit(ri.window(riv, 0, 180), p=0)
    assert model.theta[0] == pytest.approx(reference.model.mu, abs=2e-7)
    assert model.lam == pytest.approx(reference.model.lam, rel=2e-6)
    u = np.full(len(riv.t), np.nan)
    u[riv.valid] = pp.rescale(model, riv)[0]
    b = pd.DataFrame({"t": riv.t, "rr": riv.rr, "valid": riv.valid, "run": riv.run,
                      "seg": stream._seg_ids(riv), "u0": u, "u8": u})
    rs = stream.RecStream(b, reference.center, reference.scale)
    min_n = 4 if window < 20 else 8
    ps = [stream._spd(rs.X[4][rs.sel(s, s + window)], min_n)
          for s in np.arange(0, 180 - window + 1e-9, window / 4)]
    legacy_ref = geom.karcher_mean([p for p in ps if p is not None])
    toolkit_ref, _ = window_reference(reference, window)
    assert distance(legacy_ref, toolkit_ref) < 1e-7
    toolkit = window_index(intervals, reference, window=window)
    actual = []
    for row in toolkit.itertuples():
        f = stream._window_feats(rs, rs.sel(row.t0, row.t1), window, {4: legacy_ref}, min_n)
        actual.append([f.get("pp0_ks", np.nan), f.get("rg4_dist", np.nan), f.get("pp0_ks_signed", np.nan)])
    np.testing.assert_allclose(toolkit[["K", "D", "S"]].to_numpy(), actual, rtol=1e-5, atol=2e-6, equal_nan=True)


def test_later_rest_corrected_embedding_parity(intervals):
    ri, pp, stream, geom = research_modules()
    ref = fit_reference(intervals, (60, 240))
    cal = ref.calibration
    riv = ri.Intervals(cal.t, cal.rr, cal.valid, cal.run)
    x = stream._vectors(np.where(cal.valid, (cal.rr - ref.center) / ref.scale, np.nan),
                        stream._seg_ids(riv), 4)
    # Restrict to rest before constructing vectors, implementing correction 1.
    ps = [stream._spd(x[cal.select(s, s + 30)], 8) for s in np.arange(60, 210 + 1e-9, 7.5)]
    corrected = geom.karcher_mean([p for p in ps if p is not None])
    toolkit, _ = window_reference(ref, 30)
    assert distance(corrected, toolkit) < 1e-7


def test_corrected_research_online_filter_parity(intervals, reference):
    ri, pp, stream, geom = research_modules()
    root = Path(os.environ.get("CARDIAC_INDEX_RESEARCH_REPO", Path(__file__).parents[1] / "analysis"))
    sys.path.insert(0, str(root))
    try:
        online = importlib.import_module("src.cardiac_index.online")
    finally:
        sys.path.remove(str(root))
    if not hasattr(online, "_ew_tv"):
        pytest.skip("Research online engine has not received elapsed-time correction")
    from cardiac_index.online import _beat_components
    valid = intervals.causal_valid
    iv = ri.Intervals(intervals.t, intervals.rr, valid, intervals.run)
    u = reference.model.rescale(intervals.rr)
    legacy = online.online_run(iv.t, iv.rr, valid, stream._seg_ids(iv), u, u,
                               reference.center, reference.scale, reference.online_spd, 30)
    actual, _ = _beat_components(intervals, reference, 30)
    np.testing.assert_allclose(actual, np.column_stack([legacy[c] for c in ("K", "D", "S")]),
                               atol=2e-8, rtol=2e-8, equal_nan=True)


def online_module():
    research_modules()
    return importlib.import_module("src.cardiac_index.online")


def drifting_intervals(long_invalid=False):
    """Review's drifting rest, preceded by recording context and followed by a task."""
    times = [0.0]
    long_added = False
    while times[-1] < 600:
        t = times[-1]
        rr = 0.65 + 0.5 * min(t / 180, 1) + 0.035 * np.sin(1.5 * t)
        if t >= 300:
            rr -= 0.12
        if long_invalid and t >= 330 and not long_added:
            rr = 40.0
            long_added = True
        times.append(t + rr)
    times = np.asarray(times)
    # An explicit single run retains the long invalid interval as an input row.
    return Intervals.from_beats(times, np.zeros(len(times), int), start=0, end=float(times[-1]))


@pytest.mark.parametrize("smooth", [0, 20])
@pytest.mark.parametrize("tau", [10, 30, 60])
@pytest.mark.parametrize("long_invalid", [False, True])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning:src.cardiac_index.online")
def test_end_to_end_drifting_later_rest_online_parity(monkeypatch, smooth, tau, long_invalid):
    online = online_module()
    ri, pp, stream, geom = research_modules()
    from cardiac_index.scoring import population_entry, score_index
    iv = drifting_intervals(long_invalid)
    ref = fit_reference(iv, (60, 240))
    riv = ri.Intervals(iv.t, iv.rr, iv.valid, iv.run)
    b = pd.DataFrame({"rec": "recording", "t": iv.t, "rr": iv.rr, "valid": iv.valid,
                      "seg": stream._seg_ids(riv), "u0": ref.model.rescale(iv.rr), "u8": np.nan,
                      "center": ref.center, "scale": ref.scale})
    spans = pd.DataFrame([
        ("recording", "other", 0, "recording", "recording", iv.start, iv.end),
        ("calib_fit", "rest", 0, "calib_fit", "recording", *ref.rest)],
        columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
    monkeypatch.setattr(online, "calib_pref", lambda *args: ref.online_spd)
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = online.online_unit(b, spans, tau, smooth=smooth)
    actual = beat_index(iv, ref, tau, smooth)
    np.testing.assert_array_equal(actual.t, expected.t)
    cols = ["K", "D", "S"]
    np.testing.assert_allclose(actual[cols], expected[cols], atol=1e-9, rtol=0, equal_nan=True)
    np.testing.assert_allclose(actual.coverage, expected.coverage, atol=1e-12, rtol=0)
    med = expected.loc[(expected.t >= 60) & (expected.t < 240), cols].median().to_numpy()
    np.testing.assert_allclose(ref.online_medians[(tau, smooth)], med, atol=1e-9, rtol=0)
    entry = population_entry("online", tau)
    sigma = np.array([entry["sigma"][c] for c in cols])
    index = ((expected[cols].to_numpy() - med) / sigma).sum(1) / np.sqrt(3)
    np.testing.assert_allclose(actual.I, index, atol=1e-9, rtol=0, equal_nan=True)
    np.testing.assert_allclose(actual.score, score_index(index, entry), atol=1e-9, rtol=0, equal_nan=True)
    if long_invalid:
        closing = iv.t[iv.rr > 5][0]
        assert actual.loc[(actual.t >= closing) & (actual.t < closing + tau), "I"].isna().all()


def test_research_cleaner_matches_connected_stretches_and_tolerance():
    online = online_module()
    from cardiac_index.intervals import causal_clean, connected_stretches
    rr = np.r_[np.ones(12), [0.2, 2.3], np.full(12, 0.5)]
    t = np.cumsum(rr)
    t[14:] += 0.01
    t[20:] += 5e-7
    expected, stretches = online.causal_valid(t, rr)
    np.testing.assert_array_equal(causal_clean(t, rr), expected)
    np.testing.assert_array_equal(connected_stretches(t, rr), stretches)
