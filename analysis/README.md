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

All datasets are public and must be obtained from their original sources. The scripts read them from a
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

Each script documents its arguments and outputs in its docstring. Evaluation is leave-one-dataset-out:
population constants that score a dataset never use that dataset or its family, and persons are never split across folds.
