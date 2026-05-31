# HME MOSI Random Missing Reproduction Plan

## Goal

Systematically reproduce HME paper metrics on the MOSI random missing protocol and determine whether local results approach the reported ACC/F1:

| Missing rate | Paper ACC | Paper F1 |
| --- | ---: | ---: |
| 0.0 | 86.4 | 86.3 |
| 0.1 | 84.9 | 84.7 |
| 0.2 | 82.9 | 82.9 |

## Constraints

- Do not make broad model-source changes.
- Keep all new experiment orchestration, parsing, and reporting files under `repro_outputs/hme_mosi_reproduce/`.
- Run experiments sequentially, not in parallel.
- Do not overwrite existing logs.
- Treat `max_test_*` metrics as diagnostic only, never as the formal reproduction result.

## Training Entry Point

The repository root does not contain `HME_main.py`; the training entry point is:

- `HME_MSA/HME_main.py`

The run script starts at `/root/rivermind-data/HME`, detects this path, and runs training from `HME_MSA/` so the existing dataset relative path `../datasets/aligned_mosi.pkl` remains valid.

`HME_MSA/HME_main.py` currently supports `--seed`, so the planned runs use seeds `111`, `1111`, and `11111`. If a future checkout removes `--seed`, the run script will fall back to `run1`, `run2`, and `run3` without passing a seed.

## Experiment Matrix

Common settings:

- `dataset=mosi`
- `learning_rate=4e-5`
- `layers=4`
- `hyper_depth=3`
- `latent_layers=4`
- `n_epochs=200`
- `missing_rate in [0.0, 0.1, 0.2]`
- `seed in [111, 1111, 11111]` when supported

Configurations:

| config_name | d_l | latent_dim |
| --- | ---: | ---: |
| cfgD96 | 96 | 96 |
| cfgD192 | 192 | 192 |

This produces 18 runs when `--seed` is supported.

## Commands

Dry-run:

```bash
repro_outputs/hme_mosi_reproduce/scripts/run_mosi_reproduce.sh --dry-run
```

Formal run after confirmation:

```bash
repro_outputs/hme_mosi_reproduce/scripts/run_mosi_reproduce.sh
```

Parse logs:

```bash
python3 repro_outputs/hme_mosi_reproduce/scripts/parse_hme_logs.py
```

Analyze results:

```bash
python3 repro_outputs/hme_mosi_reproduce/scripts/analyze_mosi_results.py
```

## Output Files

- `repro_outputs/hme_mosi_reproduce/logs/`
- `repro_outputs/hme_mosi_reproduce/csv/epoch_metrics.csv`
- `repro_outputs/hme_mosi_reproduce/csv/run_summary.csv`
- `repro_outputs/hme_mosi_reproduce/csv/aggregate_by_config_mr.csv`
- `repro_outputs/hme_mosi_reproduce/reports/mosi_reproduce_summary.md`

## Log Parsing Semantics

- `epoch_metrics.csv` stores each epoch's `current` test metrics printed by the existing script.
- `run_summary.csv` stores the final validation-loss-selected `best_line_*` metrics, last-current metrics, and diagnostic test maxima.
- `best_line_*` is the formal reproduction result because the source updates best metrics only when validation loss improves.
- `max_test_*` is diagnostic only because it selects using test labels across epochs.

## Missing-Mask Diagnostics

Relevant source locations identified without changing training logic:

- `HME_MSA/HME_main.py:424` creates train masks with `generate_missing_matrix`.
- `HME_MSA/HME_main.py:476` creates dev masks with `generate_missing_matrix`.
- `HME_MSA/HME_main.py:523` creates test masks with `generate_missing_matrix`.
- `HME_MSA/utils.py:52` implements `generate_missing_matrix`.

The current training code regenerates missing masks separately for train/dev/test evaluation calls. If reproduced MR=0.2 drops more than expected, inspect actual missing-mask distributions and whether fixed evaluation masks are required by the paper protocol.
