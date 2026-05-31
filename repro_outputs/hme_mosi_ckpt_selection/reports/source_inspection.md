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
