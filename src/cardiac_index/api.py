"""End-to-end analysis and per-block summaries."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .beats import BeatSeries, detect_beats
from .intervals import Intervals
from .core import Reference, fit_reference, window_index
from .online import beat_index
from .io import read_input, read_annotations
from .scoring import population


@dataclass
class AnalysisResult:
    """Numerical tables, fitted reference, annotations and a JSON-ready summary."""
    intervals: Intervals
    reference: Reference
    windows: pd.DataFrame
    seconds: pd.DataFrame
    annotations: pd.DataFrame
    summary: dict[str, Any]


def _block_summary(seconds: pd.DataFrame, start: float, end: float, label: str) -> dict[str, Any]:
    g = seconds[(seconds.t >= start) & (seconds.t < end)]
    high = g.band.to_numpy() == "High"
    count = 0
    first = None
    for i, flag in enumerate(high):
        count = count + 1 if flag else 0
        if count == 10:
            first = int(g.t.iloc[i - 9])
            break
    signed = g["S~"].median()
    return {"label": label, "start": start, "end": end,
            "mean_index": float(g.I.mean()) if g.I.notna().any() else None,
            "median_score": float(g.score.median()) if g.score.notna().any() else None,
            "seconds_in_band": {band: int((g.band == band).sum()) for band in ("Low", "Medium", "High")},
            "unscored_seconds": int(g.I.isna().sum()),
            "direction": "faster" if signed > 0 else "slower" if signed < 0 else "unchanged" if signed == 0 else None,
            "first_sustained_high": first,
            "high_delay_seconds": float(first - start) if first is not None else None}


def analyze(data: np.ndarray | Intervals | BeatSeries | str | Path, fs: float | None = None,
            modality: str = "ecg", rest: tuple[float, float] | None = None,
            window: float = 30, step: float | None = None, tau: float = 30,
            smooth: float = 20, *, input_kind: str = "signal", units: str = "s",
            annotations: str | Path | pd.DataFrame | None = None,
            times: np.ndarray | None = None, column: str | None = None,
            channel: int = 0, scale: str = "surprise") -> AnalysisResult:
    """Analyze a waveform, beats, RR durations or an existing Intervals object.

    Arrays default to waveforms. Set input_kind='beats' or 'rr' for interval
    inputs. All output times and rest/annotation bounds are in seconds.
    """
    if isinstance(data, (str, Path)):
        data, fs, times = read_input(data, input_kind=input_kind, fs=fs, units=units, column=column, channel=channel)
    if isinstance(data, Intervals):
        iv = data
    elif isinstance(data, BeatSeries):
        iv = Intervals.from_beats(data.t, data.run_id, start=data.start, end=data.end)
    elif input_kind == "beats":
        iv = Intervals.from_beats(np.asarray(data, float) / (1000 if units == "ms" else 1))
    elif input_kind == "rr":
        iv = Intervals.from_rr(np.asarray(data), units=units)
    elif input_kind == "signal":
        if fs is None:
            raise ValueError("A waveform needs a sampling rate fs")
        beats = detect_beats(np.asarray(data), fs, modality, times=times)
        iv = Intervals.from_beats(beats.t, beats.run_id, start=beats.start, end=beats.end)
    else:
        raise ValueError("input_kind must be signal, beats or rr")
    if units not in ("s", "ms"):
        raise ValueError("units must be s or ms")
    ref = fit_reference(iv, rest)
    windows = window_index(iv, ref, window, step, scale=scale)
    seconds = beat_index(iv, ref, tau, smooth, scale=scale)
    blocks = read_annotations(annotations)
    if blocks.empty:
        blocks = pd.DataFrame([{"start": iv.start, "end": iv.end, "label": "Recording"}])
    pop = population()
    summary = {"window": window, "step": window / 2 if step is None else step,
               "tau": tau, "smooth": smooth, "scale": scale, "rest": list(ref.rest),
               "n_intervals": len(iv.t), "valid_interval_fraction": float(iv.valid.mean()),
               "n_windows": len(windows), "n_valid_windows": int(windows.I.notna().sum()),
               "n_seconds": len(seconds), "n_valid_seconds": int(seconds.I.notna().sum()),
               "population_status": pop["status"], "population_generated_utc": pop["generated_utc"],
               "population_online_smooth": pop["online"][f"{tau:g}"]["smooth"],
               "summary_source": "integer-second samples of the displayed online index",
               "blocks": [_block_summary(seconds, float(r.start), float(r.end), r.label) for r in blocks.itertuples()]}
    return AnalysisResult(iv, ref, windows, seconds, blocks, summary)
