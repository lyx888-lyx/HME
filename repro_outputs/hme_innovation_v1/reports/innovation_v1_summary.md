# HME-MT-MP Innovation v1 Summary
## 1. Motivation
Previous diagnosis showed dynamic valid/test missing masks and checkpoint-selection sensitivity in the original HME code. This v1 adds metric-aligned auxiliary supervision, explicit missing-pattern prompts, and controlled fixed eval masks for fairer MOSI comparisons.
## 2. Method
- Baseline HME keeps the original regression head and loss.
- MT adds binary sentiment, ordinal sentiment, and margin losses. These are training-only auxiliaries; evaluation still uses the regression prediction.
- MP maps the L/A/V availability pattern to an 8-way embedding and adds it to the final fusion tokens before the all-modality transformer.
- Controlled fixed eval mask uses valid/test shuffle=False and fixed mask files keyed by dataset, split, MR, training seed, and eval mask seed.
## 3. Experiment Protocol
MOSI, D192, learning_rate=4e-5, layers=4, hyper_depth=3, latent_layers=4, latent_dim=192, fixed_eval_mask=1, eval_mask_seed=2026, select_metric=valid_mae.
## 4. Main Results
| method | MR | n | ACC/F1 by selected valid_mae | MAE | Corr | improvement over baseline | gap to official HME |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0 | 1 | 84.45+/-0.00 / 84.39+/-0.00 | 0.7316+/-0.0000 | 0.7948+/-0.0000 | 0.00 / 0.00 | 1.95 / 1.91 |
| MT | 0.0 | 1 | 83.38+/-0.00 / 83.46+/-0.00 | 0.7521+/-0.0000 | 0.7884+/-0.0000 | -1.07 / -0.93 | 3.02 / 2.84 |
| MP | 0.0 | 1 | 82.62+/-0.00 / 82.70+/-0.00 | 0.7658+/-0.0000 | 0.7822+/-0.0000 | -1.83 / -1.69 | 3.78 / 3.60 |
| MT_MP | 0.0 | 1 | 84.45+/-0.00 / 84.47+/-0.00 | 0.7292+/-0.0000 | 0.7884+/-0.0000 | 0.00 / 0.08 | 1.95 / 1.83 |
| baseline | 0.1 | 1 | 80.79+/-0.00 / 80.82+/-0.00 | 0.8047+/-0.0000 | 0.7478+/-0.0000 | 0.00 / 0.00 | 4.11 / 3.88 |
| MT | 0.1 | 1 | 78.51+/-0.00 / 78.63+/-0.00 | 0.8499+/-0.0000 | 0.7404+/-0.0000 | -2.29 / -2.19 | 6.39 / 6.07 |
| MP | 0.1 | 1 | 80.49+/-0.00 / 80.61+/-0.00 | 0.8564+/-0.0000 | 0.7415+/-0.0000 | -0.30 / -0.21 | 4.41 / 4.09 |
| MT_MP | 0.1 | 1 | 80.03+/-0.00 / 80.00+/-0.00 | 0.7925+/-0.0000 | 0.7483+/-0.0000 | -0.76 / -0.81 | 4.87 / 4.70 |
| baseline | 0.2 | 1 | 82.93+/-0.00 / 82.55+/-0.00 | 0.8129+/-0.0000 | 0.7418+/-0.0000 | 0.00 / 0.00 | -0.03 / 0.35 |
| MT | 0.2 | 1 | 78.81+/-0.00 / 78.91+/-0.00 | 0.8487+/-0.0000 | 0.7249+/-0.0000 | -4.12 / -3.64 | 4.09 / 3.99 |
| MP | 0.2 | 1 | 81.55+/-0.00 / 81.57+/-0.00 | 0.8384+/-0.0000 | 0.7348+/-0.0000 | -1.37 / -0.99 | 1.35 / 1.33 |
| MT_MP | 0.2 | 1 | 80.64+/-0.00 / 80.69+/-0.00 | 0.8240+/-0.0000 | 0.7415+/-0.0000 | -2.29 / -1.86 | 2.26 / 2.21 |
## 5. Ablation Findings
- MR=0.0: best valid-mae selected F1 is `MT_MP` at 84.47. Baseline is 84.39.
- MR=0.1: best valid-mae selected F1 is `baseline` at 80.82. Baseline is 80.82.
- MR=0.2: best valid-mae selected F1 is `baseline` at 82.55. Baseline is 82.55.
- On this single-seed sanity subset, MT alone is negative for all three MR values, suggesting the auxiliary weights may be too strong or not yet aligned with valid-mae checkpoint selection.
- MP alone is also negative in this subset, including MR=0.1/0.2, so the prompt does not yet provide a robust missing-rate benefit.
- MT+MP ties or slightly improves F1 at MR=0.0 but is negative at MR=0.1/0.2. This does not justify a full 36-run sweep without tuning.
- The MR=0.2 fixed-mask baseline reaches the official ACC almost exactly but remains slightly below official F1, while innovation variants trail the baseline.
## 6. Diagnostic
Max-test metrics remain diagnostic only and are not used as the formal result or checkpoint-selection criterion.
## 7. Environment
- hostname: jupyter-whrzmawsqjyhpb9d
- python: 3.11.11
- torch: 2.6.0+cu124
- gpu: NVIDIA GeForce RTX 3090, 24576 MiB
- git commit: bf0c194d0be31a0428eedf9d87e863e3708fda23
## 8. Conclusion
The sanity subset does not support keeping the current MT or MP settings as-is: neither module delivers a stable gain over the fixed-mask baseline across MR values. The next version should tune weaker auxiliary weights, consider selecting by valid ACC/F1 in addition to valid MAE, and then revisit missing-pattern conditioning. Global memory retrieval or a reliability router remains a more promising next innovation path.
