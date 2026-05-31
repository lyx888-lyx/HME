# HME MOSI Checkpoint Selection Diagnosis

## 1. Background

The previous MOSI reproduction showed that valid-loss `best_line` results were below the paper table, while diagnostic max-test values were close to the paper for D192 at MR=0.0 and MR=0.1. This run records validation ACC/F1 at every epoch and compares legal validation-based checkpoint rules against diagnostic test-oracle rules.

Environment: hostname `jupyter-whrzmawsqjyhpb9d`, platform `Linux-5.15.0-161-generic-x86_64-with-glibc2.35`, GPU `NVIDIA GeForce RTX 3090, 24576 MiB, 580.119.02`, Python `3.11.11`, PyTorch `2.6.0+cu124`, git commit `d9505163011a9f68996e67274dd910b34f8949dc`.

## 2. Source Inspection

Summary from `source_inspection.md`:

- Original early stopping is driven only by `valid_loss`.
- Original `best_line` means the test metrics observed at the epoch where `valid_loss` improved.
- This diagnosis adds validation-set MAE/Corr/ACC/F1 logging with `CKPT_METRICS` lines.
- It does not change model forward, loss, optimizer, missing-mask generation logic, data split, or early stopping.
- The existing `torch.as_tensor(batch_ps, device=DEVICE)` compatibility fix is retained and documented.
- The added validation metric pass preserves and restores RNG state so it does not shift the original following test evaluation or later train masks.

## 3. Experiment Matrix

| config | dataset | learning_rate | d_l | latent_dim | MR | seeds | n_epochs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cfgD192 | mosi | 4e-5 | 192 | 192 | 0.0, 0.1, 0.2 | 111, 1111, 11111 | 200 |

## 4. Main Results

Validation-based strategies are valid reproduction candidates. `max_test_*` is diagnostic only.

| config | MR | n | valid_loss ACC | valid_loss F1 | valid_mae ACC | valid_mae F1 | valid_acc ACC | valid_acc F1 | valid_f1 ACC | valid_f1 F1 | max_test ACC diag | max_test F1 diag | paper ACC | paper F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cfgD192 | 0.0 | 3 | 83.94+/-0.75 | 83.98+/-0.70 | 84.96+/-0.92 | 84.92+/-0.87 | 84.55+/-0.88 | 84.52+/-0.77 | 84.55+/-0.88 | 84.52+/-0.77 | 86.33+/-0.09 | 86.16+/-0.15 | 86.40 | 86.30 |
| cfgD192 | 0.1 | 3 | 80.84+/-1.38 | 80.90+/-1.33 | 82.62+/-2.16 | 82.65+/-2.11 | 81.05+/-0.09 | 81.03+/-0.10 | 81.05+/-0.09 | 81.03+/-0.10 | 84.91+/-0.53 | 84.62+/-0.56 | 84.90 | 84.70 |
| cfgD192 | 0.2 | 3 | 78.05+/-2.05 | 78.11+/-1.96 | 77.64+/-2.95 | 77.69+/-2.86 | 79.02+/-2.37 | 78.98+/-2.30 | 79.02+/-2.37 | 78.98+/-2.30 | 81.81+/-0.17 | 81.56+/-0.22 | 82.90 | 82.90 |

Gap is paper minus selected test metric:

| config | MR | valid_loss ACC gap | valid_loss F1 gap | valid_acc ACC gap | valid_acc F1 gap | valid_f1 ACC gap | valid_f1 F1 gap | max_test ACC gap diag | max_test F1 gap diag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cfgD192 | 0.0 | 2.46 | 2.32 | 1.85 | 1.78 | 1.85 | 1.78 | 0.07 | 0.14 |
| cfgD192 | 0.1 | 4.06 | 3.80 | 3.85 | 3.67 | 3.85 | 3.67 | -0.01 | 0.08 |
| cfgD192 | 0.2 | 4.85 | 4.79 | 3.88 | 3.92 | 3.88 | 3.92 | 1.09 | 1.34 |

## 5. Checkpoint Selection Findings

- cfgD192 MR=0.0: valid_acc selection changes ACC by +0.61 points versus valid_loss; valid_f1 selection changes ACC by +0.61; max_test exceeds valid_acc by +1.78; valid_acc gap to paper is +1.85.
- cfgD192 MR=0.1: valid_acc selection changes ACC by +0.21 points versus valid_loss; valid_f1 selection changes ACC by +0.21; max_test exceeds valid_acc by +3.86; valid_acc gap to paper is +3.85.
- cfgD192 MR=0.2: valid_acc selection changes ACC by +0.97 points versus valid_loss; valid_f1 selection changes ACC by +0.97; max_test exceeds valid_acc by +2.79; valid_acc gap to paper is +3.88.

Questions addressed:

- If valid ACC/F1 selection closes the paper gap, checkpoint selection is the main explanation.
- If only max-test closes the gap, local strict reproduction remains unsuccessful and the paper table may depend on a different or insufficiently specified checkpoint selection protocol.
- ACC/F1-optimal epochs can differ from MAE/loss-optimal epochs; this report quantifies that difference through the strategy table above.
- MR=0.2 remains suspect if all validation-based strategies stay several points below the paper.

## 6. Conclusion

Use validation-based checkpoint selection (`valid_acc` or `valid_f1`) as the strict diagnostic criterion. Treat `max_test` only as an upper-bound diagnostic. For future HME innovation experiments, report both the original valid-loss baseline and a validation-ACC/F1-selected baseline if this run shows a meaningful selection effect.

## Source Inspection Appendix

```text
# Source Inspection: HME MOSI Checkpoint Selection

## Files Searched

Command:

```bash
rg -n "valid_loss|test_acc2|best mae|best_mae|Early stopping|acc2_non_zero|f_score_non_zero|do_test|evaluate" HME_MSA
```

## Findings

- Training entry point: `HME_MSA/HME_main.py`.
- `valid_loss` is computed in `eval_epoch(model, dev_dataloader)` at `HME_MSA/HME_main.py:471-515`.
- Per-epoch test metrics are computed in `test_score_model(model, test_data_loader)` at `HME_MSA/HME_main.py:572-600`, using predictions from `test_epoch(...)`.
- The original training loop calls `eval_epoch(...)`, then computes test metrics, then prints:
  - `epoch:{...}, train_loss:{...}, valid_loss:{...}, test_acc2:{...}`
  - `current mae:{...}, current corr:{...}, ... acc2_non_zero:{...}, f_score_non_zero:{...}`
- The original `best_line` values are updated only when `valid_loss < best_valid_loss` at `HME_MSA/HME_main.py:645-658`.
- Original early stopping is also driven only by `valid_loss`, using `patience = 10`.
- Existing metric code for `acc2_non_zero` and `f_score_non_zero` is already present inside `test_score_model(...)`.
- There is no separate validation ACC/F1 evaluation in the original training loop.

## Safety Notes For This Diagnosis

- It is safe to compute validation ACC/F1 by reusing the existing prediction and metric logic on the validation dataloader under `model.eval()` and `torch.no_grad()`.
- The added validation metric evaluation should not affect training behavior. Because missing masks are generated with NumPy random calls, the new validation metric pass preserves and restores Python, NumPy, PyTorch CPU, and PyTorch CUDA RNG states before returning. This keeps the following original test evaluation and subsequent training masks aligned with the original control flow as much as possible.
- This diagnosis does not change:
  - model forward logic
  - loss function
  - optimizer
  - missing-mask generation function
  - data split
  - original valid-loss early stopping
  - original best-line update rule

## Existing Compatibility Fix

The previous reproduction run exposed a local PyTorch/NumPy compatibility issue where:

```python
torch.from_numpy(batch_ps).to(DEVICE)
```

raised `TypeError: expected np.ndarray (got numpy.ndarray)`. This has been changed to:

```python
torch.as_tensor(batch_ps, device=DEVICE)
```

This only changes tensor conversion/device placement and does not alter mask values or mask-generation logic.

```

## Artifacts

- epoch metrics: `/root/rivermind-data/HME/repro_outputs/hme_mosi_ckpt_selection/csv/epoch_valid_test_metrics.csv`
- run summary: `/root/rivermind-data/HME/repro_outputs/hme_mosi_ckpt_selection/csv/run_ckpt_summary.csv`
- aggregate table: `/root/rivermind-data/HME/repro_outputs/hme_mosi_ckpt_selection/csv/aggregate_ckpt_selection_by_config_mr.csv`
- logs: `/root/rivermind-data/HME/repro_outputs/hme_mosi_ckpt_selection/logs`
