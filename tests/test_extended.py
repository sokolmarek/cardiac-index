import importlib.util
import os
from pathlib import Path
import numpy as np
import pytest
from cardiac_index import Intervals, extended_index, fit_reference
from cardiac_index.extended import _clip, combine


def prototype():
    """The frozen research formula used in the external evaluation."""
    root = Path(os.environ.get("CARDIAC_INDEX_RESEARCH_REPO", Path(__file__).parents[1] / "analysis"))
    path = root / "scripts/iter18_prototype.py"
    if not path.exists():
        pytest.skip("analysis/ is not available")
    spec = importlib.util.spec_from_file_location("iter18_prototype", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gapped(beats):
    """A missing stretch and two ectopic-like beats break the patterns."""
    t = np.asarray(beats, float)
    t = t[(t < 330) | (t > 338)].copy()
    for s in (100, 400):
        t[np.searchsorted(t, s)] -= 0.3
    return Intervals.from_beats(t, start=0, end=600)


@pytest.mark.parametrize("window", [30, 60])
@pytest.mark.parametrize("make", [lambda b: Intervals.from_beats(b, start=0, end=600), gapped])
def test_parity_with_the_evaluated_formula(beats, window, make):
    J, iv = prototype(), make(beats)
    ref = fit_reference(iv, rest=(0, 180))
    cal = ref.calibration
    starts = [s for s in np.arange(0, 180 - window + 1e-9, window / 4)
              if cal.rr[cal.select(s, s + window)][cal.valid[cal.select(s, s + window)]].sum() / window >= 0.7]
    used = np.unique(np.concatenate([cal.select(s, s + window) for s in starts]))
    fit = J.reference([_clip(cal, cal.select(s, s + window)) for s in starts], [_clip(cal, used)])
    out = extended_index(iv, ref, window)
    own = (out.t0 < 180).to_numpy()
    assert out.loc[own, "I+"].isna().all() and own.any()
    out = out[~own]
    expected = [J.score(w.I, _clip(iv, iv.select(w.t0, w.t1)), fit) for w in out.itertuples()]
    np.testing.assert_allclose(out["I+"], [e[0] for e in expected], atol=1e-12, rtol=0, equal_nan=True)
    scored = out["I+"].notna().to_numpy()
    assert scored.sum() > 5
    np.testing.assert_array_equal(out.patterns[scored], np.array([e[1] for e in expected])[scored])


def test_no_change_gives_zero_and_extreme_exertion_is_attenuated():
    assert combine(0, 0, 0, 0, 0) == 0
    calm = np.arcsinh(10 / np.sqrt(3)) + 2
    assert combine(10, 20, 0, -0.1, 0) == pytest.approx(calm, abs=0.05)
    assert combine(10, 60, 0, 0, 0) < 2.1


def test_only_evaluated_windows_and_sparse_windows_stay_undefined(intervals, reference):
    with pytest.raises(ValueError, match="30 and 60"):
        extended_index(intervals, reference, 15)
    keep = (intervals.t < 300) | (intervals.t > 360)
    iv = Intervals(intervals.t[keep], intervals.rr[keep], intervals.valid[keep], intervals.run[keep], 0, 600)
    out = extended_index(iv, reference, 30)
    gap = (out.t0 >= 300) & (out.t1 <= 360)
    assert gap.any() and out.loc[gap, "I+"].isna().all()
