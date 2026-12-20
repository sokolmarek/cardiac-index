"""Synthetic checks of the revised paper's formula selection procedure."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def screen():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import revision_nested

        yield revision_nested


def test_archived_candidates_are_unique_and_registered(screen):
    assert len(screen.CANDIDATES) == len(set(screen.CANDIDATES)) == 66
    assert screen.INDEX in screen.CANDIDATES
    assert set(screen.CANDIDATES) <= set(screen.E.CANDS)


def test_scales_exclude_both_families_and_their_siblings(screen):
    table = pd.DataFrame(
        {"scale": [1., 3., 10., 20., 100., 200.]},
        index=["MAUS", "ADABASE", "CLARE", "CL-Drive", "DMDT_EXP1", "DMDT_EXP2"],
    )
    inner = screen.X.family("CLARE")
    outer = screen.X.family("DMDT_EXP3")
    assert screen.donor_median(table, inner, outer)["scale"] == 2.
    assert screen.donor_median(table, inner, None)["scale"] == 51.5


def test_joint_windows_ties_and_equal_unit_weight(screen):
    # Unit A has a perfect fold and one tied fold. Unit B has a reversed fold.
    # B's last task score is missing in one column, so neither score can use it.
    d = pd.DataFrame({
        "unit": ["A", "A", "A", "A", "B", "B", "B"],
        "fold": [0, 0, 1, 1, 0, 0, 0],
        "y": [0, 1, 0, 1, 0, 1, 1],
        "corpus": "demo",
        "channel": "ecg",
    })
    scores = {"first": [0, 1, 2, 2, 1, 0, 2], "second": [0, 1, 2, 2, 1, 0, np.nan]}
    observed = screen.auc(d, scores)
    np.testing.assert_allclose(observed[["first", "second"]], [0.375, 0.375])
