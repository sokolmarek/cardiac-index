# Analysis code of the paper

Research implementation and every analysis behind the numbers in the paper. The installable package in
`../src/cardiac_index` is a standalone reimplementation of the same index, checked against this code by
`../tests/research_parity.py`.

```
src/cardiac_index/   research implementation: beat extraction, point process, Riemannian geometry,
                     window and beat-by-beat streams, HRV baselines, metrics
src/data/            readers of the harmonized data layout
configs/             beat channels and conditions per dataset, excluded vendor channels
scripts/             one script per analysis (run from this folder)
external/            external evaluation: description and aggregate results
run_all.sh           the analyses of the paper in their order
tests/               tests of the research code
```

## Setup

```bash
cd analysis
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The neural network benchmark (`scripts/iter12_nn.py --stage r1, r2`) also needs `torch`.

## Data

The datasets are available publicly or on request and must be obtained from their original sources. The scripts read them from a
harmonized layout under `data/` in this folder, produced by a separate harmonization step that is not part of this
repository:

```
data/processed/<dataset>/signals/<recording>/   one array per channel, with masks, timestamps,
                                                 labels.parquet and recording.json
data/manifests/splits/SUITE_v18.json             persons shared between datasets
```

Recordings and participants are identified by opaque hashed IDs. Datasets, devices, protocols and conditions are
listed in Table 1 and Section 2.1 of the paper, and `configs/benchmark/` maps their channels and labelled
conditions.

## Running

Each step writes to `runs/` (intermediate tables) and `reports/` (results). Set `TMPDIR` to a disk with
enough free space.

```bash
python scripts/extract_beats.py --workers 4                    # 1. beat times from ECG and PPG -> data/derived/beats_v2
python scripts/iter8_tiles_beats.py --workers 4                #    and from the short TILES-2018 snippets
python scripts/run_stream.py --tag stream --workers 4          # 2. per-person reference fits and beat-level residuals
bash run_all.sh                                                # 3. windows, benchmark and analyses, then paper_numbers.py
```

`run_all.sh` computes the 10 to 120 s windows (`iter6_windows.py`), shorter and label-free rest references,
the beat-by-beat index (`run_online.py`), the multimodal, scoring, self-report, dose-response and trajectory
analyses, the comparison with heart rate (`iter8_beyond_hr.py`), TILES-2018 and the simulation
(`simulate_ipfm.py`). Its last stage, `paper_numbers.py`, collects the numbers of the main analyses into
`reports/paper/numbers.json`; `bash run_all.sh numbers` reruns only that stage.

The supplementary analyses run separately, after `run_all.sh`, and write their own reports:

| Script | Analysis |
|---|---|
| `iter10_ceiling.py` | learned ceilings from the stored beat statistics |
| `iter10_missing.py`, `iter10_waveform.py` | missing PPG time, beats re-extracted from the waveforms |
| `iter11_short.py`, `iter11_alarm.py`, `iter11_refresh.py` | short rest, causal alarms, reference refresh |
| `iter12_ml.py`, `iter12_nn_extract.py`, `iter12_nn.py`, `iter12_fix.py`, `iter12_fix_report.py` | supervised classifiers and neural networks |
| `export_toolkit_constants.py` | population constants of the package (`../src/cardiac_index/data/population.json`) |

The main benchmark excludes the target family from its population constants. Each evaluated person still
provides a calibration reference. Split-half runs exchange calibration and withheld rest from the same
session and share task windows.

## External evaluation

[`external/README.md`](external/README.md) describes the data layout and the results. After the main benchmark has created
`runs/benchmark/paper3/` and `runs/stream_beats/`:

```bash
python -m pip install ..
WORKERS=8 bash run_all.sh external
```

| Script | Content |
|---|---|
| `iter18_prototype.py` | the extended index I+ as evaluated (called J in the code) |
| `ext_validation.py` | beat detection, resting references, windows and scores, with a self-test against the benchmark |
| `ext_report.py` | AUROCs, paired differences, difficulty, recovery and false alarms at rest |
| `ext_posthoc.py` | post hoc removal of single terms and the random forest trained on the development datasets |

## Sensitivity analyses

Run the revised manuscript checks from `analysis/` after the main benchmark has created
`runs/benchmark/paper3/`, `runs/stream_beats/` and `runs/iter7/`. Install the standalone package
in the analysis environment for the WESAD waveform check. This step also needs the harmonized WESAD signals.

```bash
python -m pip install ..
bash run_all.sh revision
```

This stage writes local summaries under `revision/` and logs under `runs/logs/`.
It uses the original index and leaves the package constants and input tables unchanged.

| Script | Local outputs | What to check in the revised manuscript |
|---|---|---|
| [revision_nested.py](scripts/revision_nested.py) | `nested{W}.json` for 10, 15, 30, 60, 90 and 120 s | Table 3, formula selection and the matched HRV comparators |
| [revision_audit.py](scripts/revision_audit.py) | `coverage.json`, `folds.json`, `stressid.json`, `bands30.json`, `bands60.json` | Coverage, calibration halves, the short baseline and reference composition |
| [revision_rates.py](scripts/revision_rates.py) | `rates.json` | Agreement after waveform resampling |

* The coverage audit counts scheduled windows within stored channel spans, including failures at the
  70% coverage gate. Each fold contributes its own scheduled windows. The unit denominator counts sessions
  with at least one retained task or rest window. The split-half comparison requires estimable AUROCs in both runs.
* The StressID analysis compares each session's task and Relax medians with its own calibration median.
  The band audit removes SWELL and HPO-CLD from both spread estimation and the weighted reference, rescaling
  the stored components in the target frame. It reports withheld baseline halves separately from all rest blocks.
* The nested screen freezes the original 66 formulas and their tie order. Inner scaling excludes both
  inner and outer families. Each outer winner maximises the mean of the two training construct means.
  The original ranking and fixed formula are also recomputed on the candidate mask. Earlier design choices
  and protocol inclusion were informed by the whole collection.
* The waveform check repeats beat detection and calibration after antialiased resampling of WESAD.
  It uses toolkit constants including WESAD for a paired technical comparison. It is not a new holdout.

For example, compare `means.load.nested` and `means.load.H_dep4` in `nested30.json`.
Both round to 0.686. In `nested60.json` they round to 0.745 and 0.719, respectively.
The fixed index on these candidate windows is stored under `rs|stouffer:K+D+S`.
The main benchmark uses a different set of windows for its eleven-score comparison.
