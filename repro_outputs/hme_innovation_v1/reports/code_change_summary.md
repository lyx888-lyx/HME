# HME-MT-MP Innovation v1 Code Change Summary

## Files Changed

- `HME_MSA/HME_model.py`
- `HME_MSA/HME_main.py`

Backups were saved under `repro_outputs/hme_innovation_v1/patches/` before modification.

## New Parameters

Metric-aligned multi-task head:

- `--use_metric_mt`, default `0`
- `--mt_binary_weight`, default `0.2`
- `--mt_ordinal_weight`, default `0.1`
- `--mt_margin_weight`, default `0.05`
- `--mt_corr_weight`, default `0.0`
- `--mt_nonzero_only`, default `1`
- `--mt_margin_value`, default `0.2`

Missing-pattern prompt:

- `--use_missing_prompt`, default `0`
- `--missing_prompt_dim`, default `0`, meaning use `d_l`
- `--missing_prompt_dropout`, default `0.1`
- `--missing_prompt_mode`, default `add`; `concat` is reserved and raises an explicit error in v1

Controlled fixed eval mask:

- `--fixed_eval_mask`, default `0`
- `--eval_mask_seed`, default `2026`
- `--eval_shuffle`, default `1`; forced to `False` when `fixed_eval_mask=1`
- `--save_eval_masks`, default `1`
- `--eval_mask_dir`, default `../repro_outputs/hme_innovation_v1/eval_masks`

Logging:

- `--export_epoch_metrics`, default `0`
- `--epoch_metrics_path`, default empty
- `--select_metric`, default `valid_mae`, choices: `valid_loss`, `valid_mae`, `valid_acc2_non_zero`, `valid_f1_non_zero`

## Behavior

- Default HME behavior is unchanged when all new switches remain at their defaults.
- MT adds auxiliary binary, ordinal, margin, and optional correlation losses only when `use_metric_mt=1`.
- MP computes the pattern id from `batch_ps` in `[L, A, V]` order as `L*4 + A*2 + V`, then adds an embedding to the four final fusion tokens before the all-modality transformer.
- Fixed eval masks are used only when `fixed_eval_mask=1`; train masks remain dynamically sampled.
- Original valid-loss early stopping is unchanged. `select_metric` only controls exported CSV markers for later analysis.

## Compatibility Fix Retained

The previous tensor conversion compatibility fix is retained:

- `torch.from_numpy(batch_ps).to(DEVICE)` was replaced by `torch.as_tensor(batch_ps, device=DEVICE)`.
