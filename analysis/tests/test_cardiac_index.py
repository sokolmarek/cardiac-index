"""Unit tests for the cardiac index estimators (synthetic data only; no store access)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cardiac_index import hrv_baselines, intervals as I, pointprocess as PP, riemann as R


def _series(n, mean=0.8, sd=0.04, ar=0.6, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sd * np.sqrt(1 - ar ** 2), n)
    x = np.zeros(n)
    for k in range(1, n):
        x[k] = ar * x[k - 1] + e[k]
    t = np.cumsum(mean + x)
    return I.from_beats(np.r_[0.0, t], np.zeros(n + 1, int))


def test_interval_cleaning_rejects_missed_beat_and_never_bridges_runs():
    t = np.r_[np.arange(0, 20, 0.8), 20.8 + np.arange(0, 10, 0.8)]   # 19.2 -> 20.8: one missed beat, 1.6 s interval
    run = np.zeros(len(t), int)
    iv = I.from_beats(t, run)
    assert (~iv.valid).sum() == 1 and np.isclose(iv.rr[~iv.valid][0], 1.6)
    iv2 = I.from_beats(t, np.r_[np.zeros(10, int), np.ones(len(t) - 10, int)])
    assert len(iv2.rr) == len(t) - 2      # the interval across the run boundary is not formed


def test_pp_fit_null_is_uniform_and_signs_follow_the_state():
    base = _series(600, seed=1)
    for p in (0, 8):
        m = PP.fit(base, p)
        assert m is not None and m.lam > 0
        same = PP.misfit(*PP.rescale(m, _series(60, seed=2)))
        faster = PP.misfit(*PP.rescale(m, _series(60, mean=0.7, seed=3)))
        slower = PP.misfit(*PP.rescale(m, _series(60, mean=0.9, seed=4)))
        assert faster["z_loc"] > 3 and faster["ks_signed"] > 1
        assert slower["z_loc"] < -3 and slower["ks_signed"] < -1
        assert faster["ks"] > same["ks"] and slower["ks"] > same["ks"]
    m8 = PP.fit(base, 8)
    ks_null = [PP.misfit(*PP.rescale(m8, _series(80, seed=s)))["ks"] for s in range(10, 40)]
    assert 0.5 < np.median(ks_null) < 1.2      # Kolmogorov null median ~0.83


def test_residual_geometry_identity_reference():
    base = _series(600, seed=5)
    m = PP.fit(base, 8)
    null = PP.residual_geometry(*PP.rescale(m, _series(60, seed=6), with_seg=True)[::2])
    reg = PP.residual_geometry(*PP.rescale(m, _series(60, sd=0.015, seed=7), with_seg=True)[::2])
    fast = PP.residual_geometry(*PP.rescale(m, _series(60, mean=0.72, seed=8), with_seg=True)[::2])
    assert reg["rdist"] > null["rdist"] and reg["rlogdet"] < null["rlogdet"]
    assert fast["rlevel"] > 3 > null["rlevel"]


def test_airm_distance_properties():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    P = R.spd(X)
    assert R.compare(P, P)["dist"] == pytest.approx(0.0, abs=1e-6)
    Q = R.spd(X * 2.0)
    d_pq, d_qp = R.compare(P, Q)["dist"], R.compare(Q, P)["dist"]
    assert d_pq == pytest.approx(d_qp, rel=1e-6)                  # symmetric
    A = rng.normal(size=(5, 5)) + 5 * np.eye(5)                    # affine invariance: d(APA', AQA') = d(P, Q)
    assert R.compare(A @ P @ A.T, A @ Q @ A.T)["dist"] == pytest.approx(d_pq, rel=1e-5)
    M = R.karcher_mean([P, Q])
    assert R.compare(M, P)["dist"] == pytest.approx(R.compare(M, Q)["dist"], rel=1e-4)   # geodesic midpoint


def test_riemann_level_sign():
    base = _series(400, seed=9)
    c, s = float(np.mean(base.rr)), float(np.std(base.rr))
    Ps = [R.spd(R.embed(I.window(base, t0, t0 + 30), 4, c, s)) for t0 in np.arange(0, 290, 10)]
    ref = R.karcher_mean([P for P in Ps if P is not None])
    fast = R.compare(ref, R.spd(R.embed(_series(40, mean=0.7, seed=10), 4, c, s)))
    slow = R.compare(ref, R.spd(R.embed(_series(40, mean=0.9, seed=11), 4, c, s)))
    assert fast["level"] > 0 > slow["level"]


def test_hrv_comparators_on_known_series():
    t = np.cumsum(np.tile([0.8, 0.9], 30))
    h = hrv_baselines.hrv(I.from_beats(np.r_[0, t], np.zeros(61, int)))
    assert h["hr"] == pytest.approx(60 / 0.85, rel=1e-3)
    assert h["rmssd"] == pytest.approx(100.0, rel=1e-3)


def test_beat_detection_on_simulated_ecg():
    nk = pytest.importorskip("neurokit2")
    from src.cardiac_index import beats
    ecg = nk.ecg_simulate(duration=120, sampling_rate=500, heart_rate=72, noise=0.02, random_state=1)
    t = np.arange(len(ecg)) / 500.0
    bt, _ = beats.detect_run(ecg, t, 500.0, "ecg")
    hr = 60.0 / np.median(np.diff(bt))
    assert hr == pytest.approx(72, abs=2)


def _beats_table(seed, n=900, mean=0.8, shift_at=None, shift=0.0):
    """Synthetic beat table in the stream format with a resting model fitted on the first 300 beats."""
    import pandas as pd
    from src.cardiac_index import stream as S
    iv = _series(n, mean=mean, seed=seed)
    if shift_at is not None:
        rr = iv.rr.copy()
        rr[shift_at:] += shift
        iv = I.from_beats(np.r_[0.0, np.cumsum(rr)], np.zeros(n + 1, int))
    fit_iv = I.Intervals(iv.t[:300], iv.rr[:300], iv.valid[:300], iv.run[:300])
    seg = S._seg_ids(iv)
    row = {"rec": "r", "t": iv.t, "rr": iv.rr, "valid": iv.valid, "run": iv.run, "seg": seg}
    for p in S.PS:
        row[f"u{p}"], row[f"nll{p}"] = S._rescale_all(PP.fit(fit_iv, p), iv, seg)
    rr0 = fit_iv.rr[fit_iv.valid]
    b = pd.DataFrame(row).assign(center=float(np.mean(rr0)), scale=float(np.std(rr0)))
    t_fit = float(iv.t[299])
    spans = pd.DataFrame([("calib_fit", "rest", 0, "calib_fit", "r", 0.0, t_fit),
                          ("cond", "stress", 1, "task", "r", t_fit + 60, float(iv.t[-1]))],
                         columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
    return b, spans


def test_stream_windows_any_length_and_sign():
    from src.cardiac_index import stream as S
    b, spans = _beats_table(1, shift_at=400, shift=-0.1)        # faster beats after beat 400
    for W in (5, 30):
        rows = S.window_rows(b, spans, W)
        cal = [r for r in rows if r["role"] == "calib_fit"]
        task = [r for r in rows if r["role"] == "cond"]
        assert cal and task
        assert np.nanmedian([r.get("pp8_rlevel", np.nan) for r in task]) > np.nanmedian([r.get("pp8_rlevel", np.nan) for r in cal])
        assert np.median([r["hrv_hr"] for r in task]) > np.median([r["hrv_hr"] for r in cal])


def test_ordinal_patterns_use_six_codes():
    from src.cardiac_index import stream as S
    rng = np.random.default_rng(0)
    rr = 0.8 + 0.05 * rng.normal(size=500)
    ids = S._ordinal(rr, np.zeros(500, int), np.ones(500, bool))
    assert set(ids[ids >= 0]) <= set(S.OP_CODES) and len(S.OP_CODES) == 6


def test_online_index_tracks_a_level_shift():
    from src.cardiac_index import online as O
    b, spans = _beats_table(2, shift_at=450, shift=-0.1)
    t_shift = float(b.t.iloc[450])
    for smooth in (0.0, 20.0):
        o = O.online_unit(b, spans, tau=30, smooth=smooth)
        pre = o[(o.t > 60) & (o.t < t_shift - 20)]
        post = o[o.t > t_shift + 120]
        assert post.L.median() > pre.L.median() + 2
        assert post.S.median() > pre.S.median() + 2
        assert post.hr.median() > pre.hr.median()


def test_online_filter_matches_loop_and_is_causal():
    from src.cardiac_index import online as O
    rng = np.random.default_rng(5)
    dt = rng.uniform(0.4, 1.2, 4000)
    x = rng.normal(size=(4000, 3))
    dlog = -dt / 10.0
    y = O._ew_tv(x, dlog)
    ref, st = np.empty_like(x), np.zeros(3)
    for k in range(len(dt)):
        st = np.exp(dlog[k]) * st + x[k]
        ref[k] = st
    assert np.allclose(y, ref, rtol=1e-9, atol=1e-9)
    # identical past, different future: the past outputs must not change
    t0 = np.cumsum(np.r_[0.8 + 0.02 * np.sin(np.arange(100)), np.full(200, 0.5)])
    t1 = np.cumsum(np.r_[0.8 + 0.02 * np.sin(np.arange(100)), np.full(200, 1.2)])
    outs = []
    for t in (t0, t1):
        rr = np.r_[0.8, np.diff(t)]
        n = len(t)
        outs.append(O.online_run(t, rr, np.ones(n, bool), np.zeros(n, int), np.full(n, 0.2), np.full(n, 0.2),
                                 0.8, 0.02, np.eye(5), 30.0))
    for k in ("K", "S", "D", "hr", "rmssd", "sdnn"):
        assert np.allclose(outs[0][k][:100], outs[1][k][:100], equal_nan=True), k


def test_online_grid_marks_missing_seconds_and_warm_up():
    import pandas as pd
    from src.cardiac_index import online as O
    b, spans = _beats_table(4)
    gap_at = 600
    b = b.copy()
    b.loc[gap_at:, "t"] += 40.0                                   # a 40-s hole without beats
    o = O.online_unit(b, spans, tau=30, smooth=0.0)
    assert (np.diff(o.sec.to_numpy()) == 1).all()                  # every second is a row
    t_gap0 = float(b.t.iloc[gap_at - 1])
    hole = o[(o.t > t_gap0 + O.STALE_S + 1) & (o.t < t_gap0 + 40)]
    assert len(hole) > 30 and hole.K.isna().all()
    restart = float(b.t.iloc[gap_at] - b.rr.iloc[gap_at])
    warm = o[(o.t > restart + 2) & (o.t < restart + 29)]
    assert warm.K.isna().all()                                      # warm-up after the restart
    later = o[(o.t > restart + 35) & (o.t < restart + 80)]
    assert later.K.notna().mean() > 0.9


def test_online_recurrence_survives_a_huge_single_step():
    from src.cardiac_index import online as O
    for x in (np.ones(3), np.ones((3, 2))):
        y = O._ew_tv(x, np.array([-0.1, -800.0, -0.1]))
        ref = np.array([1.0, 1.0, 1.0 + np.exp(-0.1)])
        assert np.allclose(y if x.ndim == 1 else y[:, 0], ref)
    y2 = O._ew_tv(np.ones(3), 2.0 * np.array([-0.1, -400.0, -0.1]))          # squared-weight path
    assert np.isfinite(y2).all()


def _toy_beats(rr, t=None, rec="r"):
    rr = np.asarray(rr, float)
    t = np.cumsum(rr) + 0.2 if t is None else np.asarray(t, float)
    n = len(rr)
    return pd.DataFrame({"rec": rec, "t": t, "rr": rr, "valid": True, "seg": 0, "u0": 0.5, "u8": 0.5,
                         "center": 1.0, "scale": 0.05})


def test_online_coverage_is_clipped_at_the_displayed_second():
    from src.cardiac_index import online as O
    t = 10.2 + np.arange(50.0)
    keep = ~np.isin(np.round(t, 1), [50.2, 51.2])
    b = _toy_beats(np.ones(50), t)
    rr = b.rr.to_numpy()
    rr[np.isin(np.round(t, 1), [42.2, 43.2, 44.2])] = 3.0           # out of bounds: invalid, not counted
    b = b.assign(rr=rr)[keep]
    g = O.online_rec(b, (9.0, 60.0), 1.0, 0.05, None, 10.0)
    cov = dict(zip(g["t"], g["coverage"]))
    assert abs(cov[50.0] - 0.6) < 0.05 and abs(cov[51.0] - 0.5) < 0.05     # intervals [41.2,42.2]..: clipped
    assert not g["valid"][np.isin(g["t"], [50.0, 51.0])].any()


def test_online_grid_spans_the_recording_and_labelled_time():
    from src.cardiac_index import online as O
    b = _toy_beats(np.ones(50), 10.2 + np.arange(50.0))
    spans = pd.DataFrame([("calib_fit", "rest", 0, "calib_fit", "r", 0.0, 100.0)],
                         columns=["role", "construct", "level", "name", "rec", "t0", "t1"])
    o = O.online_unit(b, spans, tau=10)
    assert o.t.min() == 0 and o.t.max() == 100 and len(o) == 101
    assert o[o.t > 63].K.isna().all() and o[o.t < 20].K.isna().all()
    # a recording with a labelled span but no beats is present as undefined seconds
    spans2 = pd.concat([spans, pd.DataFrame([("cond", "load", 1, "task", "r2", 0.0, 30.0)], columns=spans.columns)])
    o2 = O.online_unit(b, spans2, tau=10)
    assert (o2.rec == "r2").sum() == 31 and o2[o2.rec == "r2"].K.isna().all()


def test_online_long_invalid_interval_restarts_the_run():
    from src.cardiac_index import online as O
    rr = np.ones(100)
    rr[50] = 40.0
    b = _toy_beats(rr)
    g = O.online_rec(b, (0.0, float(b.t.iloc[-1])), 1.0, 0.05, None, 10.0)
    t_after = float(b.t.iloc[50])                                   # the long interval closes here
    assert set(np.unique(g["run"][g["run"] >= 0])) == {0, 1}
    on = g["t"][g["valid"] & (g["t"] > t_after - 1)]
    assert on.min() >= t_after + 10                                 # a full warm-up after the restart


def test_online_cleaning_and_outputs_are_causal():
    from src.cardiac_index import online as O
    rng = np.random.default_rng(11)
    base = 0.8 + 0.03 * rng.normal(size=400)
    fut_a, fut_b = np.full(100, 0.5), np.full(100, 1.4)
    outs = []
    for fut in (fut_a, fut_b):
        rr = np.r_[base, fut]
        b = _toy_beats(rr)
        outs.append(O.online_rec(b, (0.0, float(b.t.iloc[-1])), 0.8, 0.03, None, 30.0, smooth=20.0))
    cut = float(np.cumsum(base)[-1] + 0.2)
    m = outs[0]["t"] <= cut                                          # both grids start at 0
    assert m.sum() > 300 and np.array_equal(outs[0]["t"][m], outs[1]["t"][:m.sum()])
    for q in ("K", "S", "hr", "rmssd", "sdnn", "coverage"):
        assert np.allclose(outs[0][q][m], outs[1][q][:m.sum()], equal_nan=True), q
    cv, _ = O.causal_valid(np.cumsum(np.r_[base, fut_a]), np.r_[base, fut_a])
    cv2, _ = O.causal_valid(np.cumsum(np.r_[base, fut_b]), np.r_[base, fut_b])
    assert (cv[:400] == cv2[:400]).all()


def test_online_reference_uses_calibration_intervals_only():
    from src.cardiac_index import online as O
    b, spans = _beats_table(6)
    spans = spans.copy()
    t_start = float(b.t.iloc[100])
    spans.loc[spans.role == "calib_fit", "t0"] = t_start
    P0 = O.calib_pref(b, spans, float(b.center.iloc[0]), float(b.scale.iloc[0]))
    b2 = b.copy()
    b2.loc[95:100, "rr"] += 0.1                                    # intervals before or at the calibration start
    P1 = O.calib_pref(b2, spans, float(b.center.iloc[0]), float(b.scale.iloc[0]))
    assert np.allclose(P0, P1)


def test_cusum_null_rarely_alarms_and_detects_shift():
    from src.cardiac_index import sequential as SQ
    rng = np.random.default_rng(3)
    z0 = rng.normal(size=5000)
    assert SQ.alarm_counts(SQ.log_evalues(z0), np.array([10.0]))[0] <= 3     # ARL >> 5000 beats per alternative
    z1 = np.r_[rng.normal(size=100), rng.normal(1.0, 1.0, 400)]
    k = SQ.first_alarm(SQ.log_evalues(z1), np.array([10.0]))[0]
    assert 100 <= k < 160


def test_geom2_burg_and_tangent():
    from src.cardiac_index import geom2 as G, riemann as R, stream as S
    rng = np.random.default_rng(0)
    x = np.zeros(4000)
    for i in range(1, len(x)):
        x[i] = 0.6 * x[i - 1] + rng.standard_normal()
    P0, ks = G.burg([x[:2000], x[2000:]], 3)
    assert abs(-ks[0] - 0.6) < 0.05 and np.all(np.abs(ks[1:]) < 0.08)   # Burg sign: k_1 = -phi for AR(1)
    assert abs(P0 - np.var(x)) / np.var(x) < 0.05
    X = S._vectors(x[:400], np.zeros(400, int), 4)
    A, B_ = S._spd(X[:200], 8), S._spd(X[200:], 8)
    t = G.tvec(B_, R.sqrtm_inv(A))
    assert abs(np.linalg.norm(t) - R.compare(A, B_)["dist"]) < 1e-9


def test_adaptive_filter_whitens_drift_and_gate_holds_shift():
    from src.cardiac_index import adaptive as AD
    rng = np.random.default_rng(1)
    n = 6000
    t = np.cumsum(np.full(n, 0.8))
    q = 2e-3
    mu = np.cumsum(rng.normal(0, np.sqrt(q * 0.8), n))           # drifting resting level
    z = mu + rng.standard_normal(n)
    zeta = AD.filter_residuals(z, t, q, 0.1, gate=None)
    assert abs(np.std(zeta[500:]) - 1) < 0.08 and abs(np.mean(zeta[500:])) < 0.1
    assert np.std(z[500:] - z[500:].mean()) > 1.3                 # the frozen residuals are not N(0, 1)
    step = np.r_[rng.standard_normal(3000), rng.standard_normal(600) + 1.0]
    ts = np.cumsum(np.full(len(step), 0.8))
    free = AD.filter_residuals(step, ts, q, 0.1, gate=None)[3100:]
    held = AD.filter_residuals(step, ts, q, 0.1)[3100:]
    assert np.mean(held) > 0.6 and abs(np.mean(free)) < 0.2     # the gate stops the response being absorbed


def test_window_reference_uses_calibration_intervals_only():
    from src.cardiac_index import stream as S
    b, spans = _beats_table(7)
    spans = spans.copy()
    spans.loc[spans.role == "calib_fit", "t0"] = float(b.t.iloc[100])
    rows0 = S.window_rows(b, spans, 30)
    b2 = b.copy()
    b2.loc[95:100, "rr"] += 0.1                                    # intervals that open before the calibration start
    rows1 = S.window_rows(b2, spans, 30)
    cal0 = [r["rg4_dist"] for r in rows0 if r["role"] == "calib_fit"]
    cal1 = [r["rg4_dist"] for r in rows1 if r["role"] == "calib_fit"]
    task0 = [r["rg4_dist"] for r in rows0 if r["role"] == "cond"]
    task1 = [r["rg4_dist"] for r in rows1 if r["role"] == "cond"]
    assert len(cal0) > 5 and np.allclose(cal0, cal1) and np.allclose(task0, task1)
