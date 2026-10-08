import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from cardiac_index import analyze, make_report
from cardiac_index.scoring import bands, population, score_from_probability, score_index


def test_score_and_bands():
    np.testing.assert_allclose(score_from_probability([1, 0.1, 0.01, 0.001, 1e-9]), [0, 100 / 3, 200 / 3, 100, 100])
    np.testing.assert_allclose(score_from_probability([1, 0.1, 0.01], "percentile"), [0, 90, 99])
    assert list(bands([0, 100 / 3, 200 / 3, 100, np.nan])) == ["Low", "Medium", "High", "High", ""]
    assert list(bands([89, 90, 99], "percentile")) == ["Low", "Medium", "High"]
    assert np.isnan(score_from_probability(np.nan))


def test_upper_tail_includes_ties():
    entry = {"cdf": {"x": [0, 1, 1, 2], "probability": [0, 0.3, 0.7, 1]}}
    assert score_index(np.array([1]), entry)[0] == pytest.approx(score_from_probability(0.7))
    assert score_index(np.array([1]), entry, "percentile")[0] == pytest.approx(30)


@pytest.mark.parametrize("scale", ["surprise", "percentile"])
def test_tied_minimum_middle_maximum_and_interpolation(scale):
    entry = {"cdf": {"x": [0, 0, 1, 1, 2, 2], "probability": [0, 0.5, 0.5, 0.75, 0.75, 1]}}
    values = np.array([-1e-8, 0, 1e-8, 0.5, 1 - 1e-8, 1, 1 + 1e-8, 1.5, 2 - 1e-8, 2, 2 + 1e-8])
    probability = [1, 1, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0]
    np.testing.assert_allclose(score_index(values, entry, scale), score_from_probability(probability, scale), atol=1e-10)
    # Interpolate through continuous mass between distinct tied knots.
    entry = {"cdf": {"x": [0, 0, 1, 1], "probability": [0, 0.2, 0.6, 1]}}
    np.testing.assert_allclose(score_index(np.array([0.5]), entry, scale), score_from_probability([0.6], scale))


def test_exact_probability_band_equivalence():
    p = np.array([1, 0.1, 0.01, 0.001])
    surprise = bands(score_from_probability(p))
    percentile = bands(score_from_probability(p, "percentile"), "percentile")
    np.testing.assert_array_equal(surprise, ["Low", "Medium", "High", "High"])
    np.testing.assert_array_equal(surprise, percentile)


def test_population_constants():
    p = population()
    assert p["status"] in ("provisional", "final")
    assert set(p["windows"]) == {"10", "15", "30", "60", "90", "120"}
    assert set(p["online"]) == {"10", "30", "60"}
    for entry in list(p["windows"].values()) + list(p["online"].values()):
        assert all(entry["sigma"][c] > 0 for c in ("K", "D", "S"))
        assert len(entry["cdf"]["x"]) == 1001
        assert np.all(np.diff(entry["cdf"]["x"]) >= 0)
        assert entry["n_datasets"] > 10


def test_cli_on_synthetic(tmp_path, beats):
    source = tmp_path / "beats.csv"
    pd.DataFrame({"t": beats * 1000}).to_csv(source, index=False)
    out = tmp_path / "out"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    proc = subprocess.run([sys.executable, "-m", "cardiac_index", "analyze", str(source), "--input-kind", "beats",
                           "--units", "ms", "--rest", "0:180", "--window", "30", "--tau", "30",
                           "--output", "numbers", "--outdir", str(out)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    seconds = pd.read_csv(out / "seconds.csv")
    assert np.all(np.diff(seconds.t) == 1)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_valid_windows"] > 20
    assert json.loads((out / "windows.json").read_text())


def test_report_and_block_summary(tmp_path, intervals):
    blocks = pd.DataFrame({"start": [0, 300], "end": [300, 600], "label": ["Rest", "Task <test>"]})
    result = analyze(intervals, annotations=blocks)
    path = make_report(result, tmp_path)
    text = path.read_text()
    assert text.count("data:image/png;base64,") == 6
    assert "Task &lt;test&gt;" in text
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert (tmp_path / "overview.pdf").exists()
    task = result.summary["blocks"][1]
    assert sum(task["seconds_in_band"].values()) + task["unscored_seconds"] == 300


def test_standalone_import_has_no_research_dependencies():
    source = Path(__file__).parents[1] / "src/cardiac_index"
    for path in source.glob("*.py"):
        assert "from src" not in path.read_text()
        assert "import src" not in path.read_text()
