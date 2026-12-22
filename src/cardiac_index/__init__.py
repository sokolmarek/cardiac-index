"""Public API for the rest-referenced cardiac index."""
from .beats import BeatSeries, detect_beats
from .intervals import Intervals
from .core import Reference, RenewalModel, fit_reference, window_index
from .online import beat_index
from .extended import extended_index
from .api import AnalysisResult, analyze
from .report import make_report

__version__ = "0.1.0"
__all__ = ["BeatSeries", "detect_beats", "Intervals", "Reference", "RenewalModel", "fit_reference",
           "window_index", "beat_index", "extended_index", "AnalysisResult", "analyze", "make_report"]
