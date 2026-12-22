# Cardiac index of stress and cognitive load

Code for **Point process time rescaling with Riemannian geometry for a cardiac index of stress and cognitive load** (Sokol, Hejda, Volf and Kutílek, submitted).

This index measures how a person's beat timing changes from rest during stress and cognitive load tasks.
It takes ECG R peaks, PPG pulse times or inter-beat intervals and a designated resting segment
from the same session. Personal calibration requires no task labels.

The index combines three components.

- **K**, the Kolmogorov–Smirnov misfit of the person's resting inverse Gaussian point process model after time rescaling,
- **S**, the same misfit with its sign (positive for faster beats than at rest),
- **D**, the affine-invariant Riemannian distance of delay-vector covariances from their resting mean.

Each component is centred on the person's rest and divided by its spread during other people's rest. The index is
`I = (K~ + D~ + S~) / sqrt(3)`, and a 0–100 score with Low, Medium and High bands tells how rare such a value is
during rest. The index can be computed over windows of 10 to 120 s or updated beat by beat.

An **extended index I+** for 30 and 60 s windows also compares six-beat patterns, reversals of beat-to-beat change and
heart rate with the person's rest. Both indices were tested unchanged on
[independent data](#external-evaluation).

![Overview report for WESAD participant S5, chest ECG](docs/overview.png)

## Repository

```
src/cardiac_index/   installable package (index, extended index, scores, CLI, reports, population constants)
tests/               package tests
examples/            synthetic demo and a WESAD example
docs/                toolkit reference
analysis/            research code of the paper (beat extraction, benchmark, all analyses)
analysis/external/   external evaluation: description and aggregate results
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

The extended index uses the same reference. It has its own scale, without a 0–100 score or bands.

```python
from cardiac_index import extended_index

extended = extended_index(intervals, ref, window=60)           # 30 or 60 s
print(extended[["t0", "I", "I+", "d_hr", "d_reversal", "d_pattern"]].tail())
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
beat-by-beat benchmark against heart rate and HRV, the external evaluation and the supplementary analyses. The datasets
are available publicly or on request from their providers and are not redistributed here.

### External evaluation

The formulas and constants were frozen and an internal analysis plan was written before any beat of the external data was
detected. The plan was not publicly registered. The table gives the mean AUROC over participants for mental arithmetic
against withheld rest in [ECG recordings of 65 people](https://doi.org/10.17632/s87jk3p5ws.1), at 60 s.

| Score | Cognitive load (47 people) | Acute stress (53 people) |
|---|---:|---:|
| Extended index I+ | 0.906 | 0.912 |
| Index I | 0.851 | 0.855 |
| Heart rate change | 0.887 | 0.804 |
| Four-feature HRV norm | 0.728 | 0.799 |

I+ was more accurate than I in both sessions and more accurate than heart rate change under stress. Under cognitive load
its lead over heart rate change was not established, and heart rate change was more accurate than I. I+ did not follow
task difficulty. In 1107 healthy adults lying at rest, 8.4% of 60 s windows reached Medium or High (nominal 10%).
Confidence intervals, 30 s results, post hoc analyses and limits are in
[analysis/external](analysis/external/README.md).

### Interpreting the development benchmark

The revised manuscript compares task periods with held-out rest. We average AUROCs within each
session, then across sessions in a dataset and finally across datasets with equal weight. The fixed index was selected after examining the 18 benchmark datasets.
The 120-second minimum protocol baseline was also chosen after the initial analysis.

| Comparison | 30 s | 60 s |
|---|---:|---:|
| Fixed index, cognitive load versus rest | 0.708 | 0.742 |
| Fixed index, acute stress versus rest | 0.875 | 0.911 |
| Nested selection among 66 formulas, cognitive load versus rest | 0.686 | 0.745 |
| Four-feature HRV norm on the same candidate windows, cognitive load versus rest | 0.686 | 0.719 |

The first two rows use windows shared with ten comparators. The last two use a stricter set of
windows shared by the candidate formulas. They evaluate the selection procedure and its comparator.
The differences between these sets of rows cannot be attributed to selection alone.

At 30 seconds, 332 of 434 represented stress sessions supported the common-window comparison.
A missing score gives no information about stress level. Including the shorter-baseline protocols
reduced the stress AUROC to 0.801, below heart rate change (0.856). I+ was tuned on the same 18 datasets, so its
development results are optimistic and are not listed here.
See the [sensitivity analyses](analysis/README.md#sensitivity-analyses) for replication commands.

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
