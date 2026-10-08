# Cardiac index of stress and cognitive load

Code for the paper **Point process time rescaling with Riemannian geometry for a cardiac index of stress and
cognitive load** (Sokol, Hejda, Volf and Kutílek, 2026, submitted).

The index scores how far a person's heartbeat has moved away from their own rest. It needs only beat times
(ECG R peaks, PPG pulses or device inter-beat intervals) and a short resting segment, with no training and no labels.
It combines three components:

- **K**, the Kolmogorov–Smirnov misfit of the person's resting inverse Gaussian point process model after time rescaling,
- **S**, the same misfit with its sign (positive for faster beats than at rest),
- **D**, the affine-invariant Riemannian distance of delay-vector covariances from their resting mean.

Each component is centred on the person's rest and divided by its spread during other people's rest. The index is
`I = (K~ + D~ + S~) / sqrt(3)`, and a 0–100 score with Low, Medium and High bands tells how rare such a value is
during rest. The index can be computed over windows of 10 to 120 s or updated beat by beat.

![Overview report for WESAD participant S5, chest ECG](docs/overview.png)

## Repository

```
src/cardiac_index/   installable package (index, scores, CLI, reports, population constants)
tests/               package tests
examples/            synthetic demo and a WESAD example
docs/                toolkit reference
analysis/            research code of the paper (beat extraction, benchmark, all analyses)
```

## Installation

Python 3.10 or later.

```bash
pip install .
pip install '.[edf,wfdb]'   # optional EDF and WFDB readers
```

## Quick start

```python
import numpy as np
from cardiac_index import Intervals, fit_reference, window_index, beat_index, analyze, make_report

times = np.loadtxt("beats.csv", delimiter=",", skiprows=1)    # beat times in seconds
intervals = Intervals.from_beats(times)
ref = fit_reference(intervals, rest=(0, 180))                  # first 3 min are rest
windows = window_index(intervals, ref, window=30)              # 30 s windows
seconds = beat_index(intervals, ref, tau=30)                   # causal, beat by beat, at 1 Hz
print(windows[["t0", "I", "score", "band", "direction"]].head())

make_report(analyze(intervals, rest=(0, 180), window=30, tau=30), "output")
```

From the command line, with an ECG waveform or a file of beat times:

```bash
cardiac-index analyze ecg.npy --fs 700 --modality ecg --rest 0:180 --window 30 --output report --outdir output
cardiac-index analyze beats.csv --input-kind beats --units s --rest 0:180 --output numbers --outdir output
```

Inputs, outputs, the scores, calibration and timing rules are described in [docs/toolkit.md](docs/toolkit.md).
The score expresses how unusual a value is during rest. It is not a probability of stress or a diagnosis, and
exercise, breathing changes or illness can also raise it.

## Reproducing the paper

[`analysis/`](analysis/README.md) holds the code of every analysis in the paper: beat extraction, the window and
beat-by-beat benchmark against heart rate and HRV, and the supplementary analyses. The datasets are public and
are not redistributed here.

## Citation

```bibtex
@unpublished{sokol2026cardiac,
  author = {Sokol, Marek and Hejda, Jan and Volf, Petr and Kut{\'i}lek, Patrik},
  title  = {Point process time rescaling with {R}iemannian geometry for a cardiac index of stress and cognitive load},
  year   = {2026},
  note   = {Submitted}
}
```

## License

MIT, see [LICENSE](LICENSE).
