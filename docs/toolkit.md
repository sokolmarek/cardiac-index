# Toolkit reference

Technical notes for the `cardiac_index` package: inputs, outputs, scores, calibration, timing and the bundled
population constants. The [README](../README.md) has the overview and a quick start.

## Inputs

`Intervals.from_beats(times)` takes beat times in seconds, `Intervals.from_rr(rr, units="ms")` takes RR durations.
For a NumPy waveform, use `analyze(ecg, fs=700, modality="ecg", rest=(0, 180))`.
`detect_beats(ecg, 700)` returns a `BeatSeries` with `.t` and `.run_id`. Passing that object to
`analyze` preserves signal gaps. All rest and annotation times are in seconds, regardless of input units.
Default rest is the first 180 seconds, truncated to the recording length. The software requires at least 60 seconds.
That minimum only determines whether a fit can be attempted. It does not establish that one minute is reliable.
Check the segment for rest, signal quality and movement before interpreting results. Reacquire a clean reference
if the baseline is absent or outdated. The default start time does not identify rest automatically.

The CLI reads CSV, `.npy`, EDF and local WFDB records:

```bash
cardiac-index analyze ecg.npy --fs 700 --modality ecg --rest 0:180 \
  --window 30 --tau 30 --output report --outdir output --annotations blocks.csv
cardiac-index analyze beats.csv --input-kind beats --units s --rest 0:180 \
  --window 30 --tau 30 --smooth 20 --output numbers --outdir output
cardiac-index analyze rr.csv --input-kind rr --units ms --rest 0:180 \
  --output plots --outdir figures
```

`python -m cardiac_index` exposes the same CLI. CSV files need headers. Common column names are
`signal`, `ecg`, `ppg`, `t`, `time`, `rr`, and `ibi`. Use `--column NAME` to choose explicitly.
Waveforms may include a `t` or `time` column. Beat files can include `run` or `run_id`.
RR files with known gaps need closing times and run IDs. Without closing times, RR durations
are accumulated from zero. A CSV annotation file has `start,end,label` columns.
EDF and local WFDB records provide their sampling rates.
Use `--channel 0` to select an EDF, WFDB or two-dimensional NumPy channel.

Window lengths are 10, 15, 30, 60, 90 and 120 seconds. Default step is half the window,
and `--step` can change it. Memories are 10, 30 and 60 seconds. Calibration needs at least
two windows separated by W/4, so a 120-second window needs at least 150 seconds of clean rest.
Very short or sparse baselines may not support a long window or memory and produce a clear error.

## Scores and outputs

The default `scale="surprise"` maps an index to the upper-tail probability `p` among other people's
held-out resting moments: `score = min(100, (100/3) * log10(1/max(p,0.001)))`.
Thus 33.3 means roughly one in ten resting moments are at least this high, 66.7 means one in a
hundred, and 100 means one in a thousand or rarer. The bands are Low, Medium and High, with displayed
boundaries of 33.3 and 66.7. Only labels are rounded. Internal cutoffs are exactly `100/3` and `200/3`,
which correspond to the 90th and 99th resting percentiles.
`scale="percentile"` or `--scale percentile` gives `100 * (1-p)`, with bands at 90 and 99.
Both scales use the same inclusive upper tail, including equal index values. At a tied quantile value
the left CDF applies. Between knots, interpolation runs from the lower right CDF to the upper left CDF.
These are reference frequencies, not probabilities of stress or diagnoses.

`numbers` writes `windows.csv`, `seconds.csv`, their JSON equivalents, `intervals.csv`,
`annotations.csv` and `summary.json`. Window columns include `t0,t1,K,D,S,K~,D~,S~,I,score,band,direction`.
Second rows include `t,I,score,band` and smoothed components, rest units, coverage and `I_raw` for inspection.
`I_raw` is the smooth=0 index with its own smooth=0 calibration medians.
CSV missing values are empty and JSON missing values are null. Missing directions and bands are empty strings.
Exactly zero signed departure is labelled `unchanged`.

`plots` writes a one-page overview as PNG and PDF and five single PNG figures. `report` writes the figures and
numerical files plus `report.html`, which embeds its images and needs no external assets or internet access.
Block summaries use the displayed online index, with mean index, median score, time in each band,
direction and the onset of the first High episode lasting ten consecutive seconds. Time in bands counts
1 Hz samples. Missing seconds interrupt a High episode and remain visible as unscored time.

## Extended index

`extended_index(intervals, ref, window=60)` returns one row per window with `t0, t1, I, I+`, the changes from rest
`d_hr` (beats/min), `d_change`, `d_reversal` and `d_pattern`, coverage and beat counts. The default step is half the window.

`I+` adds to `I` the distance of six-beat patterns from the person's resting patterns, the change in the fraction of
beat-to-beat changes that reverse direction and the change in heart rate. Large values are attenuated when the changes
resemble exertion. Its terms and constants were chosen on the 18 development datasets without regression and then tested
unchanged on one independent dataset of mental arithmetic with ECG.

It accepts only the two window lengths tested there, 30 and 60 s. It has its own scale, so the 0–100 score and bands do
not apply. Windows that overlap the calibration rest have no `I+`, because they would be compared with their own patterns.
`patterns` is False when a window or the reference has fewer than 12 complete patterns. The pattern term is then zero.
`I+` did not follow task difficulty and does not identify the cause of a change. The CLI and the report show `I` only.

## Calibration and timing

Rest sets the renewal IG mean and shape, and the interval mean and SD with `ddof=0`.
Window references use a Karcher mean of Gaussian embeddings at calibration step W/4.
The online SPD reference uses a pooled resting embedding with 0.1 shrinkage and at least 20 complete vectors.
All four intervals of a calibration delay vector lie inside rest. Evaluation vectors can reach back
before a window starts. No interval bridges a known detector run boundary. Offline vectors respect run IDs.
Online vectors follow connected interval stretches, independent of detector run labels.

Offline interval cleaning keeps intervals of 0.3–2.0 seconds within 25% of the centred 11-interval median.
Online uses the in-bounds intervals among the current and ten preceding
positions of its connected stretch, where openings match the preceding closing beat within 1e-6 seconds.
The median is 1.0 when no position is in bounds. Its decisions never inspect future beats. The two masks
are exported separately. Rest is cleaned within its own segment to avoid task leakage.
An optional `excluded` mask on `Intervals` preserves external quality exclusions through rest fitting,
automatic cleaning and subsets. Excluded intervals cannot be rehabilitated by rest recleaning.
Overlapping intervals and recording bounds that fail to enclose the intervals are rejected.

`beat_index` is causal for supplied beat times when its reference was fitted before the scored period.
Window outputs are retrospective and are not causal because centred cleaning can use later beats.
The window plots place summaries at window midpoints, which are not availability times or onset estimates.

Each online update decays by `exp(-(t_k-t_(k-1))/tau)`, using actual elapsed time even for invalid
intervals. Invalid intervals receive zero weight. Squared weights decay by the square of that factor.
Filters restart at the first interval, when its opening is more than five seconds after the previous
closing beat, or when the interval itself exceeds five seconds. A changed run ID alone does not restart
the filters. Warm-up starts at the first opening, or at the closing of a long invalid interval.
The output grid includes every integer second of the recording. Its state is taken after the last
beat closing at or before that second. Values are NaN if that beat is older than three seconds,
valid closed intervals cover less than 70% of trailing `min(tau,30)` seconds, or the run has not
completed its first tau seconds. Coverage clips intervals at the trailing boundary.

Smoothing is a causal EMA of each 1 Hz component **K, D and S**, before calibration centering and fusion.
It defaults to 20 seconds. An ideal step at the input of this filter reaches half its final
amplitude after about 14 seconds. Brief excursions may never cross a threshold. The index is not smoothed again.
`smooth=0` disables it. NaNs hold the filter state and remain NaN, with a reset after more than five
missing seconds. Population online constants assume 20-second component smoothing. Other smoothing
choices use that same mapping, so their nominal resting band frequencies are approximate.
The recording that contains rest is processed continuously from its start through rest end, using its
original masks. Filters do not reset at rest start. Calibration medians select only grid seconds in
`rest_start <= t < rest_end`, after component smoothing, with at least 30 defined seconds per component.
The reference stores this context, so centering is independent of any later recording scored with it.
Rest alone fits the IG model and pooled SPD. Pre-rest context affects the online calibration medians.
Waveform detection and cleaning are offline. Scores displayed before rest ends are retrospective uses
of the completed reference.

## Population constants

`src/cardiac_index/data/population.json` includes each supported duration's K, D and S population spreads
and 1001 weighted resting quantile knots. CDF values are interpolated linearly between knots.
Spreads are the median over datasets of their median resting IQR divided by 1.349 across
eligible groups of unit, channel and fold with at least four finite resting observations.
The CDF gives equal weight to each dataset, each person within that dataset, and each observation within
that person. The first cardiac channel in each dataset table is used, as in the paper.
All eligible datasets contribute to the deployment constants. No dataset family is withheld for new users.
The published reference pool includes neutral desk work (SWELL) and practice (HPO-CLD) where available.
These periods can differ from quiet rest. The sensitivity analysis excluding both sources does not change
the shipped constants. Band frequencies depend on how the reference and evaluation periods are chosen.

The window spreads equal the constants of Supplementary Table S2 computed from all eligible datasets.
Continuous spreads and resting references follow the paper's online procedure with no dataset family withheld.
Fewer datasets have usable long calibration windows. The JSON records exact counts for spread donors and score
references, dataset names, source paths relative to the run directory, file sizes and modification times,
a SHA-256 of the source inventory, export time and the calculation rules.

To regenerate them from the runs of [`analysis/run_all.sh`](../analysis/README.md):

```bash
cd analysis
python scripts/export_toolkit_constants.py --status final --tag paper3 --online-root online
```

The exporter reads `benchmark/paper3/W<W>/<corpus>.parquet` and `online/tau<tau>/<corpus>.parquet`
from the run directory. It calls the research window spread function and verifies the constants against
`reports/paper/numbers.json`. Online inputs must have 20 second component smoothing from
`scripts/run_online.py --smooth 20`. The exporter centres those stored smoothed components on their
continuous recording calibration medians, reads `_rest_spreads.csv`, verifies its spreads against
a fresh research computation, and recomputes I and the weighted CDF. It does not smooth the inputs again.
Use `--runs PATH` to select the run directory and `--output PATH` to select the JSON destination.
`--refresh-provenance` refreshes an existing JSON's relative source inventory without recalculating its
numerical constants or changing its status.

## Examples and tests

```bash
python examples/synthetic_demo.py
python examples/wesad_example.py --zip /path/to/WESAD.zip --subject S5
python -m pytest -q tests
```

The synthetic example uses integral pulse frequency modulation with respiratory and slow oscillations.
It writes to `examples/output/synthetic/`. The WESAD example reads the original subject pickle directly from
the ZIP with `encoding="latin1"`, detects beats from the 700 Hz chest ECG, uses the first 180 seconds of
baseline label 1 for calibration, and annotates labels 1–4. Its output is `examples/output/wesad_S5/`
(the overview in the README). Only open trusted original archives because WESAD stores its data in pickle format.

Tests cover the formulas, affine invariance, calibration boundaries, causality, elapsed-time decay,
integer-second gaps, warm-up, coverage, smoothing, scoring, CLI and report output.
End-to-end online parity covers later and drifting rest, smooth=0 and smooth=20, and long invalid intervals.
`tests/test_extended.py` compares `I+` with the research formula used in the external evaluation.
`tests/research_parity.py` compares the package with the research implementation in `analysis/`
(or the copy set in `CARDIAC_INDEX_RESEARCH_REPO`). K and S match directly. D matches when rest starts
at the recording start. With later rest, removing legacy reach-back changes the first calibration embeddings
and can consequently change the reference and D in all later windows.
