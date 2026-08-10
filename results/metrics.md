# Multi-Stage Attack Chain Detection - Results

_Generated 2026-08-08 14:19:02 | seed=42 | wall time 6.0s_

Dataset config: 30 entities, 6 windows/entity of 14.0 time-units.

## 1. Dataset

- events generated: **619**
- windows: **180** (train 126 / test 54)
- windows containing a complete kill-chain: **58** (32.2%)
- ground-truth complete kill-chains: **93**

## 2. Chain-level detection (test windows)

| model | precision | recall | F1 | avg precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chain detector (RandomForest) | 0.769 | 0.714 | 0.741 | 0.825 | 0.912 |
| Chain detector (GradientBoosting) | 0.692 | 0.643 | 0.667 | 0.839 | 0.905 |
| Chain detector (LSTM - optional) | 1.000 | 0.714 | 0.833 | 0.909 | 0.952 |

LSTM path: trained 6 epochs, 0.27s CPU (threshold 0.506; secondary/optional).

## 3. False-positive reduction vs the naive 3-alert baseline

| metric | naive (3 alerts) | chain detector |
| --- | ---: | ---: |
| window-level precision | 0.483 | 0.769 |
| window-level recall | 1.000 | 0.714 |
| window-level F1 | 0.651 | 0.741 |
| alerts raised | 48 | 13 |
| false positives | 6 events / 15 windows | 3 windows |
| **FP reduction** | | **80.0%** |
| **Alert-volume reduction** | | **72.9%** |

FP reduction = 1 - (chain-detector FP windows / naive FP windows). Alert-volume reduction = 1 - (composite alerts / naive per-detector alerts).  Both measured on the **test** split; the naive baseline also fires on isolated non-chain events (its event-level FP count is reported as `false positives` in the table).

## 4. Composite campaign alerts (example, test split)

| alert | entity | window | confidence | stages found | chain order |
| --- | --- | ---: | ---: | --- | --- |
| #1 | user-03 | 0 | 0.992 | exfil,lateral,recon | yes |
| #2 | user-03 | 2 | 0.880 | exfil,lateral,recon | yes |
| #3 | user-03 | 4 | 0.816 | exfil,lateral,recon | yes |
| #4 | user-03 | 5 | 0.762 | exfil,recon | no |
| #5 | user-07 | 0 | 0.700 | exfil,lateral,recon | yes |
| #6 | user-07 | 4 | 0.932 | exfil,lateral,recon | yes |
| #7 | user-07 | 5 | 0.984 | exfil,lateral,recon | yes |
| #8 | user-10 | 4 | 0.568 | exfil,lateral | no |

## 5. Top sequence features (RandomForest importances)

- `max_anomaly_exfil` : 0.134
- `n_events` : 0.128
- `p95_anomaly` : 0.078
- `stage_present_2` : 0.069
- `max_anomaly` : 0.062
- `stage_count_2` : 0.056
- `ordered_02` : 0.039
- `max_insider` : 0.037

## 6. Figures

| figure | file |
| --- | --- |
| Kill-chain timeline + entity graph | `figures/killchain_timeline.png` |
| False-positive reduction | `figures/fp_reduction.png` |
| Chain-level precision-recall | `figures/pr_curve.png` |