"""Offline IPFM beat-train example. No downloads are needed."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from cardiac_index import Intervals, analyze, make_report


def synthetic_beats(seed: int = 42) -> np.ndarray:
    """Five minutes of rest and five of faster beats with weaker respiratory modulation."""
    rng = np.random.default_rng(seed)
    dt = 0.01
    t = np.arange(0, 600 + dt, dt)
    task = t >= 300
    period = np.where(task, 0.68, 0.85)
    respiratory = np.where(task, 0.018, 0.08)
    noise = lfilter([0.0015], [1, -0.97], rng.normal(size=len(t)))
    frequency = (1 + respiratory * np.sin(2 * np.pi * 0.24 * t)
                 + 0.025 * np.sin(2 * np.pi * 0.09 * t) + noise) / period
    phase = np.r_[0, np.cumsum((frequency[:-1] + frequency[1:]) * 0.5 * dt)]
    pulses = np.arange(0, np.floor(phase[-1]) + 1)
    return np.interp(pulses, phase, t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).parent / "output/synthetic")
    args = parser.parse_args()
    beats = synthetic_beats()
    blocks = pd.DataFrame({"start": [0, 300], "end": [300, 600], "label": ["Rest", "Task"]})
    iv = Intervals.from_beats(beats, start=0, end=600)
    result = analyze(iv, rest=(0, 180), annotations=blocks)
    report = make_report(result, args.outdir)
    pd.DataFrame({"t": beats}).to_csv(args.outdir / "beats.csv", index=False)
    print(report)


if __name__ == "__main__":
    main()
