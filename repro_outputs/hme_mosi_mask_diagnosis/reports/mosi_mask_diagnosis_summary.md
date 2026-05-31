# HME MOSI Missing Mask / Evaluation Stability Diagnosis

## 1. Background

The first reproduction found that valid-based checkpoint results were below the paper, while diagnostic max-test results were close to the paper. The checkpoint-selection diagnosis showed legal validation ACC/F1 selection still did not close the gap. This report checks whether evaluation mask randomness can explain part of the discrepancy.

## 2. Source Inspection

Key conclusions:

- `generate_missing_matrix(...)` in `HME_MSA/utils.py` creates masks dynamically.
- `batch_ps` is the per-batch modality availability mask passed into the model.
- `train_epoch(...)` samples a new train mask each epoch.
- `eval_epoch(...)` samples a new dev mask every validation-loss call.
- `test_epoch(...)` samples a new test mask every test metric call.
- Valid/test dataloaders use `shuffle=True`, so mask rows are not tied to stable sample ids.
- Therefore valid/test masks are dynamic rather than fixed evaluation masks.

Source details:

```text
# Source Mask Inspection

## Search Command

```bash
rg -n "missing_rate|mask|drop|modality|batch_ps|np\\.random|random|torch\\.rand|zeros|evaluate|do_test|valid|test" HME_MSA
```

## Relevant Files And Functions

- `HME_MSA/utils.py`
  - `set_random_seed(seed)` sets Python, NumPy, PyTorch CPU, and CUDA seeds.
  - `generate_missing_matrix(M, view_num=3, missing_rate=0.5)` creates a NumPy mask matrix with shape `[M, 3]`. Columns correspond to the three modalities used by the model: text/language `L`, audio `A`, and vision `V` in the code's call order.
  - `generate_missing_modalities(...)` can apply a mask to text/audio/video tensors, but the main MOSI training loop uses `batch_ps` passed into the model instead.
- `HME_MSA/HME_main.py`
  - `set_up_data_loader()` loads `../datasets/aligned_{args.dataset}.pkl` and builds PyTorch `DataLoader`s. It does not attach a missing mask to the dataset.
  - `train_epoch(...)` creates `ps = generate_missing_matrix(args.train_nums, 3, missing_rate=args.missing_rate)` once per training epoch. It slices `batch_ps` by `batch_idx * batch_size : ...` and passes `batch_ps` into `model(...)`.
  - `eval_epoch(...)` creates `ps = generate_missing_matrix(args.dev_nums, 3, missing_rate=args.missing_rate)` every time validation loss is evaluated.
  - `test_epoch(...)` creates `ps = generate_missing_matrix(args.test_nums, 3, missing_rate=args.missing_rate)` every time test metrics are evaluated.
  - `test_score_model(...)` computes MAE/Corr/ACC/F1 from predictions returned by `test_epoch(...)`.

## Key Judgments

- Missing masks are not dataset-level fixed fields. They are dynamically generated in memory by `generate_missing_matrix(...)`.
- Training masks are epoch-level dynamic: a new full-train split mask is sampled for each `train_epoch(...)` call.
- Validation loss masks are evaluation-call dynamic: `eval_epoch(...)` samples a new dev mask each call.
- Test metric masks are evaluation-call dynamic: `test_epoch(...)` samples a new test mask each call.
- Because `dev_dataloader` and `test_dataloader` use `shuffle=True`, the sampled `ps` sequence is sliced by batch order rather than by stable sample id. Thus even identical `ps` arrays would be assigned to different samples if the dataloader order changes.
- `batch_ps` is the per-batch modality availability mask passed into the HME model. Its rows contain three binary values. In call order the columns are text/language, audio, vision.

## Existing Local Modifications

- The compatibility fix `torch.from_numpy(batch_ps).to(DEVICE)` -> `torch.as_tensor(batch_ps, device=DEVICE)` is present. This does not change generated mask values.
- The checkpoint-selection diagnosis added `CKPT_METRICS` logging and a validation metric pass with RNG preservation. That logging is diagnostic and does not change loss, optimizer, model forward, data split, or missing mask generation.

## Implication

The current code does not use fixed evaluation masks for valid/test. Evaluation masks can change across epochs and repeated evaluations. This can affect checkpoint selection, validation metrics, and diagnostic `max_test` values.

```

## 3. Mask Distribution

| split | MR | actual MR mean | actual MR std | avg avail | LVA | only L | only V | only A | L,V | L,A | V,A | zero total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 0.0 | 0.0000 | 0.0000 | 3.000 | 229.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| test | 0.0 | 0.0000 | 0.0000 | 3.000 | 686.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| train | 0.0 | 0.0000 | 0.0000 | 3.000 | 1284.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| dev | 0.1 | 0.1000 | 0.0022 | 2.700 | 166.3 | 3.0 | 1.7 | 1.3 | 17.0 | 18.3 | 21.3 | 0 |
| test | 0.1 | 0.0960 | 0.0007 | 2.712 | 501.3 | 4.7 | 5.0 | 3.3 | 58.7 | 54.7 | 58.3 | 0 |
| train | 0.1 | 0.1011 | 0.0017 | 2.697 | 924.7 | 9.7 | 10.3 | 10.0 | 108.3 | 109.7 | 111.3 | 0 |
| dev | 0.2 | 0.2023 | 0.0025 | 2.393 | 109.7 | 6.0 | 6.3 | 7.3 | 32.7 | 35.0 | 32.0 | 0 |
| test | 0.2 | 0.2012 | 0.0032 | 2.397 | 334.3 | 18.7 | 23.0 | 20.7 | 103.0 | 92.0 | 94.3 | 0 |
| train | 0.2 | 0.2015 | 0.0048 | 2.395 | 624.0 | 34.0 | 40.0 | 42.3 | 173.0 | 186.3 | 184.3 | 0 |

Actual MR is close to the configured value and no zero-modality samples were observed.

## 4. Mask Reproducibility

Consecutive mask-generation calls differed in 18/27 cases. After resetting the same seed, masks matched in 27/27 cases.

This confirms that masks are reproducible only when the same seed/state is reset before mask generation. Normal consecutive validation/test calls consume RNG and produce different masks.

## 5. Repeated Evaluation Stability

No HME checkpoint files were saved by the training code, so the fallback diagnostic was used: short D192 seed=111 runs for MR=0.1 and MR=0.2, with 3 extra test evaluations after every epoch.

| MR | repeat rows | mean epoch ACC std | max epoch ACC range | mean epoch F1 std | max epoch F1 range | unique mask hashes |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 60 | 0.710 | 3.050 | 0.740 | 3.020 | 60 |
| 0.2 | 60 | 0.923 | 4.120 | 1.010 | 4.960 | 60 |

The same model state can produce different test ACC/F1 values across repeated evaluations because each evaluation samples a different test mask.

## 6. Fixed Eval Mask Experiment

A fixed-eval-mask option was not implemented in this pass. The reason is that a robust fixed mask should be tied to stable sample ids or deterministic evaluation order. The current valid/test dataloaders use `shuffle=True`, and simply caching a mask array by row index would not guarantee that the same sample receives the same mask unless evaluation order is also fixed. Changing dataloader order is a protocol change, so this report recommends a separate controlled patch rather than silently changing it here.

## 7. Conclusions

- Current valid/test evaluation masks are dynamic and change across evaluation calls.
- Evaluation mask randomness can add measurable ACC/F1 variance for the same model state.
- Diagnostic `max_test` values can therefore include both checkpoint-selection effects and favorable random mask draws.
- The reproduction gap cannot be cleanly attributed to checkpoint selection alone. Strict local reproduction should report validation-based checkpoint results and avoid test-oracle max selection.
- Future strict experiments should use a clearly specified mask protocol. A fixed evaluation mask tied to sample id would make checkpoint selection and comparison more stable.

## 8. Recommendations

- In the reproduction report, state that HME's current valid/test masks are regenerated every evaluation call.
- For future innovation baselines, use one unified protocol: either dynamic masks with repeated-run averages, or fixed per-split evaluation masks tied to sample ids.
- Ask the official authors for the exact checkpoint and missing-mask protocol used for MOSI random missing results.
- If implementing fixed eval masks, also set valid/test dataloaders to deterministic order or store masks by sample id.

## Artifacts

- source inspection: `/root/rivermind-data/HME/repro_outputs/hme_mosi_mask_diagnosis/reports/source_mask_inspection.md`
- mask distribution: `/root/rivermind-data/HME/repro_outputs/hme_mosi_mask_diagnosis/csv/mask_distribution.csv`
- mask reproducibility: `/root/rivermind-data/HME/repro_outputs/hme_mosi_mask_diagnosis/csv/mask_reproducibility.csv`
- repeated eval metrics: `/root/rivermind-data/HME/repro_outputs/hme_mosi_mask_diagnosis/csv/repeated_eval_metrics.csv`
- mask distribution report: `/root/rivermind-data/HME/repro_outputs/hme_mosi_mask_diagnosis/reports/mask_distribution_summary.md`
- repeated eval report: `/root/rivermind-data/HME/repro_outputs/hme_mosi_mask_diagnosis/reports/repeated_eval_stability.md`
