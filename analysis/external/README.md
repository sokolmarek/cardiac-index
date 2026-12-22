# External evaluation

Test of the index **I** and the extended index **I+** on data that played no part in their design (December 2026).
The code and the result files call the extended index `J`.

## Data

| Dataset | Content | Use |
|---|---|---|
| [EEG-ECG dataset of stress and mental workload](https://doi.org/10.17632/s87jk3p5ws.1) (Atiwiwat and Hemakom), `MIST` in the code | 65 people, two sessions, ECG at 1000 Hz: rest with eyes open, four levels of mental arithmetic in ascending order, recovery in 53 people | cognitive load (session without time pressure) and acute stress (time limits, manipulated failure, evaluative feedback) |
| [Autonomic Aging](https://doi.org/10.1038/s41597-022-01202-y) (Schumann and Bär) | 1120 supine resting recordings of healthy volunteers | false alarms at rest, by age |

The recordings are not redistributed. `ext_validation.py` expects

- `data/external/MIST/<session>_<segment>.npz`, with session `control` or `stress` and segment `EO`, `AC1` to `AC4` or
  `SC`. Each file holds one ECG array per participant at 1000 Hz, with NaN for invalid samples. A JSON file of the same
  name lists them under `participants`.
- `data/processed/AutonomicAging/signals/` in the harmonized layout of the other datasets.

## Procedure

An internal analysis plan was written before any beat was detected in these data. It was not publicly registered.
It is Supplementary Data Sheet 1 of the paper. In short:

- Formulas, population constants, beat detection, interval cleaning, the 70% coverage rule and the comparators stayed as
  in the development benchmark. Nothing was estimated on the external data.
- In the arithmetic dataset the first rest was split into halves with two-fold cross-fitting. The outcome was the AUROC of
  task windows against the withheld half, averaged over folds and then over people. Windows of 30 and 60 s were primary.
- I+ was to enter the main text only if, at 60 s, the 95% interval of its difference from I lay above zero for load and
  the difference for stress was at least -0.02.
- In the ageing dataset the first 180 s were the reference and the remaining rest was scored.
- Intervals are 95% percentile intervals from 3000 resamples of people.

## Results

Mean AUROC with 95% interval. All scores in a column share the same windows.

| Score | Load, 30 s (n = 47) | Load, 60 s (n = 47) | Stress, 30 s (n = 55) | Stress, 60 s (n = 53) |
|---|---|---|---|---|
| Extended index I+ | 0.870 (0.833 to 0.903) | 0.906 (0.872 to 0.939) | 0.877 (0.840 to 0.911) | 0.912 (0.877 to 0.945) |
| Index I | 0.812 (0.764 to 0.861) | 0.851 (0.798 to 0.899) | 0.811 (0.759 to 0.860) | 0.855 (0.805 to 0.900) |
| Heart rate change | 0.859 (0.817 to 0.900) | 0.887 (0.843 to 0.926) | 0.790 (0.726 to 0.850) | 0.804 (0.738 to 0.868) |
| Absolute heart rate change | 0.734 (0.677 to 0.791) | 0.755 (0.692 to 0.815) | 0.747 (0.691 to 0.803) | 0.777 (0.715 to 0.833) |
| Norm of heart rate and RMSSD changes | 0.746 (0.691 to 0.801) | 0.767 (0.707 to 0.825) | 0.762 (0.705 to 0.819) | 0.796 (0.730 to 0.856) |
| Four-feature HRV norm | 0.710 (0.659 to 0.761) | 0.728 (0.671 to 0.785) | 0.772 (0.718 to 0.825) | 0.799 (0.739 to 0.853) |
| Composite of heart rate and RMSSD | 0.845 (0.804 to 0.883) | 0.872 (0.829 to 0.910) | 0.774 (0.710 to 0.832) | 0.782 (0.715 to 0.848) |

Paired differences:

| Difference | Load, 30 s | Load, 60 s | Stress, 30 s | Stress, 60 s |
|---|---|---|---|---|
| I+ minus I | +0.057 (+0.030 to +0.087) | +0.056 (+0.027 to +0.088) | +0.065 (+0.035 to +0.100) | +0.058 (+0.030 to +0.089) |
| I+ minus heart rate change | +0.011 (-0.021 to +0.044) | +0.019 (-0.014 to +0.056) | +0.087 (+0.040 to +0.139) | +0.108 (+0.055 to +0.165) |
| I+ minus four-feature norm | +0.160 (+0.126 to +0.196) | +0.179 (+0.139 to +0.221) | +0.105 (+0.067 to +0.141) | +0.114 (+0.067 to +0.160) |
| I minus heart rate change | -0.047 (-0.068 to -0.027) | -0.036 (-0.060 to -0.015) | +0.021 (-0.019 to +0.070) | +0.050 (+0.001 to +0.105) |
| I minus four-feature norm | +0.103 (+0.073 to +0.135) | +0.123 (+0.083 to +0.163) | +0.039 (+0.006 to +0.071) | +0.056 (+0.018 to +0.095) |

- I+ met the criterion of the plan. Its lead over heart rate change was clear for stress and not established for load.
- For load, heart rate change was more accurate than I. For stress, the interval of the 60 s difference excluded zero
  but a signed rank test did not confirm it (p = 0.22).
- Against the recovery block after the tasks, the AUROCs at 60 s were 0.849 for I+, 0.820 for I and 0.859 for heart rate
  change under load, and 0.804, 0.769 and 0.763 under stress.
- I+ did not follow the four difficulty levels (mean within-person rank correlation at 60 s +0.035 and -0.009).

False alarms at rest in the ageing dataset, 60 s windows, 1107 people: 8.4% of windows in Medium or High (nominal 10%),
0.64% in High (nominal 1%), and 6.3% above the development threshold of I+ (nominal 5%). Medium or High was more frequent
in older adults (7.2, 9.3, 12.6, 11.2% at 18–29, 30–44, 45–59 and 60 years or more).

## Post hoc analyses

These were added after the results were known.

- **Gaps.** Invalid samples during the calibration rest left most of the missing people without a score. Bridging them
  raised the numbers at 60 s to 57 and 62 people, with AUROCs of 0.906 and 0.902 for I+ and 0.852 and 0.826 for I.
- **Terms of I+.** The distance of six-beat patterns contributed most. Without it the 60 s AUROCs fell to 0.867 and 0.882.
- **Random forest.** Trained on eight HRV changes and the labels of the development datasets, it reached 0.810 and 0.801 at 60 s.

## Limits

One laboratory, mental arithmetic only, rest always first and difficulty always ascending. Between 47 and 55 of the 65
people could be scored without bridging. I+ was tuned on the 18 development datasets, so its accuracy there (the
`development` entries of the post hoc files) is optimistic. For stress at 30 s it was less accurate there than I
(0.839 against 0.875).

## Files

| File in `results/` | Content |
|---|---|
| `MIST.json` | planned analyses for windows of 10 to 120 s (I+ at 30 and 60 s only) |
| `MIST_bridged.json` | the same with short gaps bridged, post hoc |
| `AutonomicAging.json` | false alarms at rest, by age and sex |
| `thresholds.json` | 95th percentiles of development rest |
| `posthoc_W30.json`, `posthoc_W60.json` | removal of single terms and the random forest |

All values are aggregates over people. An `auc` entry holds the mean and its interval. A `diff` entry holds the mean paired
difference, its interval and a signed rank p value. `inverted` is the share of people with an AUROC below 0.4.
`H_HR` is the heart rate change, `H_absHR` its absolute value, `H_dep2` and `H_dep4` the norms of two and four HRV
changes, and `H_HRV` the composite of heart rate and RMSSD.

To reproduce them, run `bash run_all.sh external` in `analysis/` after the main benchmark.
