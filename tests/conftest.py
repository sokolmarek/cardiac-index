from pathlib import Path
import importlib.util
import pytest
from cardiac_index import Intervals, fit_reference


@pytest.fixture(scope="session")
def beats():
    path = Path(__file__).parents[1] / "examples/synthetic_demo.py"
    spec = importlib.util.spec_from_file_location("synthetic_demo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.synthetic_beats()


@pytest.fixture
def intervals(beats):
    return Intervals.from_beats(beats, start=0, end=600)


@pytest.fixture
def reference(intervals):
    return fit_reference(intervals, rest=(0, 180))
