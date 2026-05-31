# HME MOSI Random Missing Reproduction Summary

## Environment

- hostname: jupyter-whrzmawsqjyhpb9d
- platform: Linux-5.15.0-161-generic-x86_64-with-glibc2.35
- GPU: NVIDIA GeForce RTX 3090, 24576 MiB, 580.119.02
- Python: 3.11.11
- PyTorch: 2.6.0+cu124
- git commit: d9505163011a9f68996e67274dd910b34f8949dc
- git status: dirty; see local git status

## Experiment Matrix

| config_name | dataset | learning_rate | d_l | latent_dim | layers | hyper_depth | latent_layers | n_epochs | missing_rate | seeds/runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cfgD96 | mosi | 4e-5 | 96 | 96 | 4 | 3 | 4 | 200 | 0.0, 0.1, 0.2 | 111, 1111, 11111 when --seed is supported |
| cfgD192 | mosi | 4e-5 | 192 | 192 | 4 | 3 | 4 | 200 | 0.0, 0.1, 0.2 | 111, 1111, 11111 when --seed is supported |

## Main Results

`best_line_*` is selected by validation loss in the original training script. `max_test_*` is diagnostic only and must not be treated as the reproduced result.

| config | MR | n | status | best ACC | best F1 | last ACC | last F1 | max test ACC diagnostic only | max test F1 diagnostic only | best MAE | best Corr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cfgD192 | 0.0 | 3 | completed:3 | 83.94±0.75 | 83.98±0.70 | 84.35±0.35 | 84.33±0.27 | 86.33±0.09 | 86.16±0.15 | 75.56±3.28 | 78.82±0.10 |
| cfgD192 | 0.1 | 3 | completed:3 | 80.84±1.38 | 80.90±1.33 | 82.16±1.88 | 82.17±1.83 | 84.91±0.53 | 84.62±0.56 | 82.47±1.01 | 74.87±0.19 |
| cfgD192 | 0.2 | 3 | completed:3 | 78.05±2.05 | 78.11±1.96 | 79.58±0.95 | 79.41±0.81 | 81.81±0.17 | 81.56±0.22 | 88.19±2.47 | 69.68±1.55 |
| cfgD96 | 0.0 | 3 | completed:3; failed:2; no_metrics:1 | 83.54±0.70 | 83.54±0.71 | 82.82±0.58 | 82.86±0.61 | 85.78±0.93 | 85.64±0.95 | 74.98±2.49 | 78.39±0.62 |
| cfgD96 | 0.1 | 3 | completed:3 | 79.63±1.07 | 79.71±1.08 | 80.79±1.25 | 80.69±1.18 | 83.53±0.85 | 83.28±0.84 | 84.73±1.50 | 74.19±1.77 |
| cfgD96 | 0.2 | 3 | completed:3 | 78.86±0.49 | 78.86±0.61 | 78.15±1.38 | 77.97±1.07 | 81.20±0.38 | 81.06±0.26 | 86.52±1.05 | 70.97±0.22 |

## Paper Comparison

Paper targets are MOSI random missing protocol: MR=0.0 ACC/F1 86.4/86.3, MR=0.1 84.9/84.7, MR=0.2 82.9/82.9. Gap is paper minus reproduced `best_line`.

| config | MR | paper ACC | paper F1 | reproduced ACC | reproduced F1 | ACC gap | F1 gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cfgD192 | 0.0 | 86.40 | 86.30 | 83.94±0.75 | 83.98±0.70 | 2.46 | 2.32 |
| cfgD192 | 0.1 | 84.90 | 84.70 | 80.84±1.38 | 80.90±1.33 | 4.06 | 3.80 |
| cfgD192 | 0.2 | 82.90 | 82.90 | 78.05±2.05 | 78.11±1.96 | 4.85 | 4.79 |
| cfgD96 | 0.0 | 86.40 | 86.30 | 83.54±0.70 | 83.54±0.71 | 2.86 | 2.76 |
| cfgD96 | 0.1 | 84.90 | 84.70 | 79.63±1.07 | 79.71±1.08 | 5.27 | 4.99 |
| cfgD96 | 0.2 | 82.90 | 82.90 | 78.86±0.49 | 78.86±0.61 | 4.04 | 4.04 |

## Key Findings

- Reproduction success: cfgD192 MR=0.0: gap (ACC gap 2.46, F1 gap 2.32); cfgD192 MR=0.1: gap (ACC gap 4.06, F1 gap 3.80); cfgD192 MR=0.2: gap (ACC gap 4.85, F1 gap 4.79); cfgD96 MR=0.0: gap (ACC gap 2.86, F1 gap 2.76); cfgD96 MR=0.1: gap (ACC gap 5.27, F1 gap 4.99); cfgD96 MR=0.2: gap (ACC gap 4.04, F1 gap 4.04)
- D96 versus D192: no, D96 is not uniformly better by best_line ACC
- MR=0.2 abnormal drop: yes, MR=0.2 is more than 2 ACC points below paper for at least one config
- Checkpoint selection: source code selects by `valid_loss`; cfgD192 MR=0.0 max_test exceeds best_line by 2.39 ACC points; cfgD192 MR=0.1 max_test exceeds best_line by 4.06 ACC points; cfgD192 MR=0.2 max_test exceeds best_line by 3.76 ACC points; cfgD96 MR=0.0 max_test exceeds best_line by 2.24 ACC points; cfgD96 MR=0.1 max_test exceeds best_line by 3.91 ACC points; cfgD96 MR=0.2 max_test exceeds best_line by 2.33 ACC points
- Test oracle warning: `max_test_*` is higher-by-construction diagnostic information only.

## Recommendations

- If D96 is consistently better, use D96 as the MOSI reproduced baseline.
- If MR=0.0 is close but MR=0.2 is low, inspect the missing mask distribution and whether masks are regenerated for train/dev/test each epoch.
- If `best_line` and `max_test` differ substantially, record valid ACC/F1 and evaluate selecting checkpoints by validation ACC/F1.
- If all configs are more than 2 points below the paper, inspect data split, feature shape, label distribution, and official code/version differences.
- If OOM appears in `run_summary.csv`, lower batch size or prioritize D96.

## Missing-Mask Code Locations

- HME_MSA/HME_main.py:301 argument parser, including --seed and --missing_rate
- HME_MSA/HME_main.py:424 train mask generation via generate_missing_matrix
- HME_MSA/HME_main.py:476 dev mask generation via generate_missing_matrix
- HME_MSA/HME_main.py:523 test mask generation via generate_missing_matrix
- HME_MSA/utils.py:52 generate_missing_matrix implementation
- HME_MSA/HME_main.py:623-669 current metrics and valid-loss selected best metrics

## Artifacts

- epoch metrics: `/root/rivermind-data/HME/repro_outputs/hme_mosi_reproduce/csv/epoch_metrics.csv`
- run summary: `/root/rivermind-data/HME/repro_outputs/hme_mosi_reproduce/csv/run_summary.csv`
- aggregate table: `/root/rivermind-data/HME/repro_outputs/hme_mosi_reproduce/csv/aggregate_by_config_mr.csv`
- parsed logs: `/root/rivermind-data/HME/repro_outputs/hme_mosi_reproduce/logs`

Parsed 21 log files and 1222 epoch rows.
