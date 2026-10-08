"""Analyze one WESAD chest ECG directly from the original ZIP archive."""
from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import zipfile
import numpy as np
import pandas as pd
from cardiac_index import analyze, make_report

LABELS = {1: "Baseline", 2: "Stress", 3: "Amusement", 4: "Meditation"}


def load_subject(archive: str | Path, subject: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Read the trusted original WESAD pickle using latin1 for Python 2 compatibility."""
    with zipfile.ZipFile(Path(archive).expanduser()) as z:
        candidates = [n for n in z.namelist() if n.endswith(f"/{subject}/{subject}.pkl") or n == f"{subject}/{subject}.pkl"]
        if len(candidates) != 1:
            raise ValueError(f"Expected one pickle for {subject}, found {len(candidates)}")
        with z.open(candidates[0]) as f:
            data = pickle.load(f, encoding="latin1")
    ecg = np.asarray(data["signal"]["chest"]["ECG"], float).reshape(-1)
    labels = np.asarray(data["label"], int).reshape(-1)
    if len(ecg) != len(labels):
        raise ValueError("Chest ECG and labels have different lengths")
    boundaries = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, len(labels)]
    rows = [{"start": float(a / 700), "end": float(b / 700), "label": LABELS[int(labels[a])]}
            for a, b in zip(boundaries[:-1], boundaries[1:]) if labels[a] in LABELS]
    return ecg, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--subject", default="S5")
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    ecg, blocks = load_subject(args.zip, args.subject)
    baseline = blocks[blocks.label == "Baseline"]
    if baseline.empty or baseline.iloc[0].end - baseline.iloc[0].start < 60:
        raise ValueError("Subject has no baseline of at least 60 s")
    a = float(baseline.iloc[0].start)
    b = min(a + 180, float(baseline.iloc[0].end))
    out = args.outdir or Path(__file__).parent / "output" / f"wesad_{args.subject}"
    result = analyze(ecg, fs=700, modality="ecg", rest=(a, b), annotations=blocks)
    print(make_report(result, out))


if __name__ == "__main__":
    main()
