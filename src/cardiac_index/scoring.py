"""Population rest units, empirical CDF and rest-anchored scores."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
import json
from typing import Any
import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def population() -> dict[str, Any]:
    """Load the bundled population constants and their provenance."""
    return json.loads(files("cardiac_index").joinpath("data/population.json").read_text())


def population_entry(kind: str, duration: float) -> dict[str, Any]:
    """Get an exact supported duration, without interpolation between models."""
    key = f"{duration:g}"
    entries = population()[kind]
    if key not in entries:
        raise ValueError(f"Unsupported {kind} duration {duration}. Choose {', '.join(entries)} s")
    return entries[key]


def score_from_probability(p: np.ndarray | float, scale: str = "surprise") -> np.ndarray:
    """Map upper-tail rest probability to surprise or percentile, preserving NaN."""
    p = np.asarray(p, float)
    if scale == "surprise":
        return np.minimum(100, (100 / 3) * np.log10(1 / np.maximum(np.clip(p, 0, 1), 0.001)))
    if scale == "percentile":
        return 100 * (1 - np.clip(p, 0, 1))
    raise ValueError("scale must be 'surprise' or 'percentile'")


def score_index(values: np.ndarray, entry: dict[str, Any], scale: str = "surprise") -> np.ndarray:
    """Approximate the weighted resting CDF from the shipped quantile knots.

    Both scales use the left CDF at equality, so the tail includes equal values.
    Between knots interpolate from the lower right CDF to the upper left CDF.
    """
    x = np.asarray(entry["cdf"]["x"], float)
    f = np.asarray(entry["cdf"]["probability"], float)
    ux, first, counts = np.unique(x, return_index=True, return_counts=True)
    left, right = f[first], f[first + counts - 1]
    v = np.asarray(values, float)
    flat = v.ravel()
    j = np.searchsorted(ux, flat, side="left")
    cdf = np.where(j == len(ux), 1.0, 0.0)
    equal = (j < len(ux)) & (ux[np.minimum(j, len(ux) - 1)] == flat)
    cdf[equal] = left[j[equal]]
    between = (j > 0) & (j < len(ux)) & ~equal
    upper = j[between]
    fraction = (flat[between] - ux[upper - 1]) / (ux[upper] - ux[upper - 1])
    cdf[between] = right[upper - 1] + fraction * (left[upper] - right[upper - 1])
    scores = score_from_probability(1 - cdf.reshape(v.shape), scale)
    return np.where(np.isfinite(v), scores, np.nan)


def bands(scores: np.ndarray, scale: str = "surprise") -> np.ndarray:
    """Low, Medium and High bands with empty strings for missing values."""
    if scale not in ("surprise", "percentile"):
        raise ValueError("Unknown score scale")
    low, high = (100 / 3, 200 / 3) if scale == "surprise" else (90, 99)
    s = np.asarray(scores, float)
    return np.where(~np.isfinite(s), "", np.where(s < low - 1e-9, "Low", np.where(s < high - 1e-9, "Medium", "High")))


def add_scores(table: pd.DataFrame, entry: dict[str, Any], scale: str) -> pd.DataFrame:
    """Add score, band and signed direction to a component table."""
    table["score"] = score_index(table["I"].to_numpy(float), entry, scale)
    table["band"] = bands(table.score.to_numpy(), scale)
    if "S~" in table:
        signed = table["S~"].to_numpy(float)
        table["direction"] = np.where(~np.isfinite(signed), "", np.where(signed > 0, "faster", np.where(signed < 0, "slower", "unchanged")))
    table.attrs["scale"] = scale
    return table
