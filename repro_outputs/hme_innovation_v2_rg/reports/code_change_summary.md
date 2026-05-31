# Reliability-Gated HME Innovation v2 Code Change Summary

## Files Changed

- `HME_MSA/HME_model.py`
- `HME_MSA/HME_main.py`

Backups were saved in `repro_outputs/hme_innovation_v2_rg/patches/` before the RG edits.

## New Parameters

Reliability Gate:

- `--use_reliability_gate`, default `0`
- `--rg_hidden_dim`, default `128`
- `--rg_dropout`, default `0.1`
- `--rg_temperature`, default `1.0`
- `--rg_residual_scale`, default `0.5`
- `--rg_use_missing_mask`, default `1`
- `--rg_use_uncertainty`, default `1`
- `--rg_use_token_stats`, default `1`
- `--rg_mode`, default `token_reweight`; supported modes in v2 are `token_reweight` and `token_residual`

Existing v1 controls remain default-off:

- `--use_metric_mt`, default `0`
- `--use_missing_prompt`, default `0`

Fixed eval mask and epoch CSV export remain available. The default eval mask directory now points to `../repro_outputs/hme_innovation_v2_rg/eval_masks`.

## Model Change

The source creates final fusion tokens as:

`all_embed = torch.stack((refine_ls, refine_as, refine_vs, hyper_all), dim=0)`

Thus the actual RG token order is `[L, A, V, H]`. The gate is inserted after optional missing prompt and before `transformer_encoder_all`.

When enabled, the gate builds a context from:

- availability mask `batch_ps` in `[L,A,V]` order
- mean VIB std for L/A/V
- per-token L2 norm
- per-token cosine similarity to the token mean

The router MLP outputs four softmax weights. Its final linear layer is zero-initialized so the initial router distribution is uniform.

## Default Behavior

With `--use_reliability_gate=0`, original HME forward behavior is unchanged. Loss, optimizer, train missing-mask sampling, and early stopping remain unchanged.
