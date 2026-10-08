"""Verify the population weighting of the exporter in analysis/scripts."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def exporter():
    path = Path(__file__).parents[1] / "analysis/scripts/export_toolkit_constants.py"
    if not path.exists():
        pytest.skip("analysis/ is not available")
    spec = importlib.util.spec_from_file_location("export_toolkit_constants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_weighted_cdf_equal_dataset_and_person_weight(exporter):
    # A has one person with 100 low windows. B has one person per level,
    # with 200 medium windows and one high window. Dataset and person weights
    # make the CDF masses 1/2, 1/4, 1/4 despite unequal observation counts.
    frame = pd.DataFrame({"corpus": ["A"] * 100 + ["B"] * 201,
                          "participant": ["a"] * 100 + ["b"] * 200 + ["c"],
                          "I": [0] * 100 + [1] * 200 + [2]})
    q = exporter.weighted_cdf(frame)
    assert q["x"][490] == 0
    assert q["x"][510] == 1
    assert q["x"][740] == 1
    assert q["x"][760] == 2


def test_exporter_smoothing_matches_package(exporter):
    from cardiac_index.online import causal_smooth
    values = np.array([1, 2, np.nan, 4, *([np.nan] * 6), 9, 10], float)
    np.testing.assert_allclose(exporter.smooth_observations(np.arange(len(values)), values, 20),
                               causal_smooth(values, 20), equal_nan=True)


def test_review_three_mass_ties(exporter):
    from cardiac_index.scoring import score_index, score_from_probability
    frame = pd.DataFrame({"corpus": ["A"] * 100 + ["B"] * 201,
                          "participant": ["a"] * 100 + ["b"] * 200 + ["c"],
                          "I": [0] * 100 + [1] * 200 + [2]})
    entry = {"cdf": exporter.weighted_cdf(frame)}
    # Quantile compression has at most 0.001 probability resolution at masses.
    for scale in ("surprise", "percentile"):
        expected = score_from_probability([1, 1, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0], scale)
        actual = score_index(np.array([-1e-8, 0, 1e-8, 1 - 1e-8, 1, 1 + 1e-8, 2 - 1e-8, 2, 2 + 1e-8]), entry, scale)
        np.testing.assert_allclose(actual, expected, atol=0.15, rtol=0)


def test_portable_provenance_inventory_hash(exporter, tmp_path):
    import hashlib
    import json
    sources = [{"path": str(tmp_path / "benchmark/paper3/W30/A.parquet"), "bytes": 123, "mtime_utc": "2026-10-01"}]
    provenance = exporter.portable_provenance({"runs": str(tmp_path), "sources": sources}, tmp_path)
    assert provenance["run_root"] == tmp_path.name
    assert provenance["sources"][0]["path"] == "benchmark/paper3/W30/A.parquet"
    canonical = json.dumps(provenance["sources"], sort_keys=True, separators=(",", ":")).encode()
    assert provenance["source_list_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert provenance["online_procedure"]["stale_seconds"] == 3
    assert "[rest_start, rest_end)" in provenance["online_procedure"]["calibration"]


def test_small_provisional_export_from_fixture(exporter, tmp_path):
    import hashlib
    import json
    import os
    import subprocess
    import sys
    runs = tmp_path / "runs"
    sec = np.arange(200)
    components = np.column_stack([1 + np.sin(sec / 7), 2 + np.cos(sec / 11), np.sin(sec / 13)])
    for kind, durations in (("windows", (10, 15, 30, 60, 90, 120)), ("online", (10, 30, 60))):
        for duration in durations:
            directory = runs / (f"benchmark/paper3/W{duration}" if kind == "windows" else f"online/tau{duration}")
            directory.mkdir(parents=True)
            for corpus in ("ADABASE", "CASE"):
                frame = pd.DataFrame({"corpus": corpus, "unit": "u", "channel": "ecg", "fold": 0, "participant": "p",
                                      "rec": "r", "role": np.where(sec < 100, "calib_fit", "rest"),
                                      "sec": sec, "t": sec, "t0": sec, "coverage": 1.0})
                for i, c in enumerate(("K", "D", "S") if kind == "online" else tuple(exporter.WINDOW_FEATURES)):
                    frame[c] = components[:, i]
                frame.to_parquet(directory / f"{corpus}.parquet", index=False)
    output = tmp_path / "population.json"
    path = Path(__file__).parents[1] / "analysis/scripts/export_toolkit_constants.py"
    proc = subprocess.run([sys.executable, str(path), "--runs", str(runs), "--output", str(output),
                           "--status", "provisional", "--tag", "paper3", "--online-root", "online"],
                          capture_output=True, text=True, env=os.environ.copy())
    assert proc.returncode == 0, proc.stderr
    result = json.loads(output.read_text())
    assert result["status"] == "provisional"
    assert result["provenance"]["run_root"] == "runs"
    assert len(result["provenance"]["sources"]) == 18
    assert str(tmp_path) not in output.read_text()
    inventory = json.dumps(result["provenance"]["sources"], sort_keys=True, separators=(",", ":")).encode()
    assert result["provenance"]["source_list_sha256"] == hashlib.sha256(inventory).hexdigest()
    constants = result["windows"], result["online"], result["status"], result["generated_utc"]
    proc = subprocess.run([sys.executable, str(path), "--runs", str(runs), "--output", str(output),
                           "--refresh-provenance"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    refreshed = json.loads(output.read_text())
    assert (refreshed["windows"], refreshed["online"], refreshed["status"], refreshed["generated_utc"]) == constants


def test_presmoothed_export_does_not_smooth_index_again(exporter):
    frame = pd.DataFrame({"role": ["calib_fit", "rest", "rest"], "corpus": "A", "participant": "p",
                          "K": [0, 1, 2], "D": [0, 2, 4], "S": [0, 3, 6]})
    result = exporter.online_indices(frame, 30, 20, presmoothed=True)
    np.testing.assert_allclose(result.I, [6 / np.sqrt(3), 12 / np.sqrt(3)])


def test_bundled_window_spreads_equal_paper_all_corpora(exporter):
    from cardiac_index.scoring import population
    numbers = Path(__file__).parents[1] / "analysis/reports/paper/numbers.json"
    if not numbers.exists():
        pytest.skip("Run analysis/scripts/paper_numbers.py first")
    exporter.verify_paper_constants(population()["windows"], numbers)


def test_research_channel_selection_is_per_dataset(exporter):
    frame = pd.DataFrame({"unit": ["a", "a", "b", "b"], "channel": ["ecg", "ppg", "ppg", "ecg"]})
    selected = exporter.first_channel(frame)
    assert selected.channel.tolist() == ["ecg", "ecg"]
    assert selected.unit.tolist() == ["a", "b"]


def test_window_spread_donors_need_not_have_every_component(exporter, tmp_path, monkeypatch):
    # CASE has K and S but no D. Its valid spreads still belong in S2, while
    # its undefined three-component index cannot enter the score reference.
    directory = tmp_path / "benchmark/paper3/W90"
    directory.mkdir(parents=True)
    values = np.array([0, 1, 2, 3, 0, 2, 4, 6], float)
    for corpus, factor in (("ADABASE", 1), ("CLAS", 2), ("CASE", 10)):
        frame = pd.DataFrame({"corpus": corpus, "participant": "p", "unit": "u", "channel": "ecg", "fold": 0,
                              "role": ["calib_fit"] * 4 + ["rest"] * 4,
                              "pp0_ks": factor * values, "pp0_ks_signed": factor * values})
        if corpus != "CASE":
            frame["rg4_dist"] = factor * values
        frame.to_parquet(directory / f"{corpus}.parquet", index=False)
    with exporter.research_context(tmp_path) as (X, RS, _):
        monkeypatch.setattr(X, "CONDS", {c: {} for c in ("ADABASE", "CLAS", "CASE")})
        result = exporter.export_windows(tmp_path, "paper3", 90, [], X, RS)
    assert result["n_spread_datasets"] == {"K": 3, "D": 2, "S": 3}
    assert result["datasets"] == ["ADABASE", "CLAS"]
    assert result["dataset_spreads"]["CASE"]["D"] is None
    assert result["sigma"]["K"] == pytest.approx(2 * 3 / 1.349)
    assert result["sigma"]["D"] == pytest.approx(1.5 * 3 / 1.349)
