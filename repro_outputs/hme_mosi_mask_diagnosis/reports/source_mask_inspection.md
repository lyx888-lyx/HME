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
