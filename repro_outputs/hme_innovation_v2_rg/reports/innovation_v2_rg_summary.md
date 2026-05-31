# Reliability-Gated HME Innovation v2 Summary
## 1. Motivation
Original HME uses uncertainty-aware fusion, but the final four tokens are passed forward without an explicit reliability-conditioned router. v1 MT/MP disturbed training or representations in the sanity subset, so v2 uses a conservative gate before final fusion.
## 2. Method
- The actual source order is `[L, A, V, H]`: language, audio, vision, hyper-modality.
- Reliability Gate context concatenates the availability mask, VIB uncertainty summaries, token L2 norms, and token cosine similarity to the token mean.
- A small MLP outputs four router weights. The final layer is zero-initialized so initial weights are uniform.
- `token_reweight` scales each token by `1 + residual_scale * weight`; `token_residual` adds a weighted context residual to all tokens.
- Loss, optimizer, train missing masks, and original default behavior are unchanged.
## 3. Experiment Protocol
MOSI D192, learning_rate=4e-5, layers=4, hyper_depth=3, latent_layers=4, latent_dim=192, seed=111 for sanity, fixed_eval_mask=1, eval_mask_seed=2026, select_metric=valid_mae.
## 4. Sanity Results
| method | MR | n | ACC/F1 | MAE | Corr | improvement over baseline | gap to official HME | RG weights [L,A,V,H] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0 | 1 | 84.45+/-0.00 / 84.39+/-0.00 | 0.7316+/-0.0000 | 0.7948+/-0.0000 | 0.00 / 0.00 | 1.95 / 1.91 |  |
| RG_reweight | 0.0 | 1 | 84.15+/-0.00 / 84.14+/-0.00 | 0.7550+/-0.0000 | 0.7861+/-0.0000 | -0.30 / -0.25 | 2.25 / 2.16 | [0.288, 0.222, 0.247, 0.243] |
| RG_residual | 0.0 | 1 | 85.21+/-0.00 / 85.24+/-0.00 | 0.7298+/-0.0000 | 0.7964+/-0.0000 | 0.76 / 0.85 | 1.19 / 1.06 | [0.301, 0.222, 0.242, 0.235] |
| RG_reweight_soft | 0.0 | 1 | 84.30+/-0.00 / 84.37+/-0.00 | 0.7532+/-0.0000 | 0.7894+/-0.0000 | -0.15 / -0.02 | 2.10 / 1.93 | [0.269, 0.236, 0.247, 0.248] |
| baseline | 0.1 | 1 | 80.79+/-0.00 / 80.82+/-0.00 | 0.8047+/-0.0000 | 0.7478+/-0.0000 | 0.00 / 0.00 | 4.11 / 3.88 |  |
| RG_reweight | 0.1 | 1 | 82.16+/-0.00 / 82.23+/-0.00 | 0.8084+/-0.0000 | 0.7459+/-0.0000 | 1.37 / 1.41 | 2.74 / 2.47 | [0.285, 0.223, 0.246, 0.246] |
| RG_residual | 0.1 | 1 | 82.16+/-0.00 / 82.21+/-0.00 | 0.8143+/-0.0000 | 0.7461+/-0.0000 | 1.37 / 1.39 | 2.74 / 2.49 | [0.302, 0.221, 0.241, 0.236] |
| RG_reweight_soft | 0.1 | 1 | 81.86+/-0.00 / 81.84+/-0.00 | 0.8035+/-0.0000 | 0.7457+/-0.0000 | 1.07 / 1.02 | 3.04 / 2.86 | [0.272, 0.233, 0.245, 0.250] |
| baseline | 0.2 | 1 | 82.93+/-0.00 / 82.55+/-0.00 | 0.8129+/-0.0000 | 0.7418+/-0.0000 | 0.00 / 0.00 | -0.03 / 0.35 |  |
| RG_reweight | 0.2 | 1 | 80.49+/-0.00 / 80.59+/-0.00 | 0.8370+/-0.0000 | 0.7195+/-0.0000 | -2.44 / -1.96 | 2.41 / 2.31 | [0.272, 0.223, 0.247, 0.257] |
| RG_residual | 0.2 | 1 | 82.32+/-0.00 / 82.29+/-0.00 | 0.8293+/-0.0000 | 0.7468+/-0.0000 | -0.61 / -0.26 | 0.58 / 0.61 | [0.302, 0.217, 0.245, 0.237] |
| RG_reweight_soft | 0.2 | 1 | 79.42+/-0.00 / 79.53+/-0.00 | 0.8617+/-0.0000 | 0.7213+/-0.0000 | -3.51 / -3.02 | 3.48 / 3.37 | [0.266, 0.232, 0.248, 0.254] |
## 5. Router Analysis
- RG_reweight MR=0.0: mean router weights [L,A,V,H] = [0.288, 0.222, 0.247, 0.243].
- RG_residual MR=0.0: mean router weights [L,A,V,H] = [0.301, 0.222, 0.242, 0.235].
- RG_reweight_soft MR=0.0: mean router weights [L,A,V,H] = [0.269, 0.236, 0.247, 0.248].
- RG_reweight MR=0.1: mean router weights [L,A,V,H] = [0.285, 0.223, 0.246, 0.246].
- RG_residual MR=0.1: mean router weights [L,A,V,H] = [0.302, 0.221, 0.241, 0.236].
- RG_reweight_soft MR=0.1: mean router weights [L,A,V,H] = [0.272, 0.233, 0.245, 0.250].
- RG_reweight MR=0.2: mean router weights [L,A,V,H] = [0.272, 0.223, 0.247, 0.257].
- RG_residual MR=0.2: mean router weights [L,A,V,H] = [0.302, 0.217, 0.245, 0.237].
- RG_reweight_soft MR=0.2: mean router weights [L,A,V,H] = [0.266, 0.232, 0.248, 0.254].
Weight collapse should be checked if one token receives most mass across MR values.
## 6. Decision
Best positive missing-setting candidate is `RG_reweight` at MR=0.1. Consider full run only for baseline plus this RG method.
## 7. Environment
- hostname: jupyter-whrzmawsqjyhpb9d
- python: 3.11.11
- torch: 2.6.0+cu124
- gpu: NVIDIA GeForce RTX 3090, 24576 MiB
- git commit: bf0c194d0be31a0428eedf9d87e863e3708fda23
## 8. Conclusion
Use valid-based selected results for claims. Max-test remains diagnostic only.
