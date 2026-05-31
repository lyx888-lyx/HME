#!/usr/bin/env python3
"""Create final MOSI missing-mask diagnosis report."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Sequence


OUTPUT_ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = OUTPUT_ROOT / "csv"
REPORT_DIR = OUTPUT_ROOT / "reports"


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(value: object) -> float:
    return float(value)  # type: ignore[arg-type]


def fmt(value: object, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def mask_distribution_table(rows: List[Dict[str, str]]) -> str:
    grouped: Dict[tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["expected_missing_rate"])].append(row)
    table_rows = []
    for (split, mr), group in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0])):
        table_rows.append([
            split,
            mr,
            fmt(mean(f(r["actual_missing_rate"]) for r in group), 4),
            fmt(stdev([f(r["actual_missing_rate"]) for r in group]) if len(group) > 1 else 0.0, 4),
            fmt(mean(f(r["average_available_modalities"]) for r in group), 3),
            fmt(mean(f(r["LVA"]) for r in group), 1),
            fmt(mean(f(r["only_L"]) for r in group), 1),
            fmt(mean(f(r["only_V"]) for r in group), 1),
            fmt(mean(f(r["only_A"]) for r in group), 1),
            fmt(mean(f(r["L_V"]) for r in group), 1),
            fmt(mean(f(r["L_A"]) for r in group), 1),
            fmt(mean(f(r["V_A"]) for r in group), 1),
            int(sum(int(r["zero_modality"]) for r in group)),
        ])
    return md_table(
        ["split", "MR", "actual MR mean", "actual MR std", "avg avail", "LVA", "only L", "only V", "only A", "L,V", "L,A", "V,A", "zero total"],
        table_rows,
    )


def reproducibility_summary(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return "No reproducibility rows available."
    same_false = sum(row["same_loader_two_pass_mask_equal"] == "False" for row in rows)
    reinit_true = sum(row["reinit_loader_mask_equal"] == "True" for row in rows)
    return (
        f"Consecutive mask-generation calls differed in {same_false}/{len(rows)} cases. "
        f"After resetting the same seed, masks matched in {reinit_true}/{len(rows)} cases."
    )


def repeated_eval_table(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return "No repeated evaluation rows available."
    grouped: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["missing_rate"]][row["epoch"]].append(row)
    table_rows = []
    for mr in sorted(grouped, key=float):
        acc_stds, f1_stds, acc_ranges, f1_ranges = [], [], [], []
        hashes = set()
        for epoch_rows in grouped[mr].values():
            accs = [f(r["test_acc2_non_zero"]) * 100 for r in epoch_rows]
            f1s = [f(r["test_f_score_non_zero"]) * 100 for r in epoch_rows]
            hashes.update(r["mask_distribution_hash"] for r in epoch_rows)
            if len(accs) > 1:
                acc_stds.append(stdev(accs))
                f1_stds.append(stdev(f1s))
                acc_ranges.append(max(accs) - min(accs))
                f1_ranges.append(max(f1s) - min(f1s))
        table_rows.append([
            mr,
            sum(len(v) for v in grouped[mr].values()),
            fmt(mean(acc_stds), 3),
            fmt(max(acc_ranges), 3),
            fmt(mean(f1_stds), 3),
            fmt(max(f1_ranges), 3),
            len(hashes),
        ])
    return md_table(
        ["MR", "repeat rows", "mean epoch ACC std", "max epoch ACC range", "mean epoch F1 std", "max epoch F1 range", "unique mask hashes"],
        table_rows,
    )


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    mask_rows = read_csv(CSV_DIR / "mask_distribution.csv")
    repro_rows = read_csv(CSV_DIR / "mask_reproducibility.csv")
    repeat_rows = read_csv(CSV_DIR / "repeated_eval_metrics.csv")
    source_text = (REPORT_DIR / "source_mask_inspection.md").read_text(encoding="utf-8") if (REPORT_DIR / "source_mask_inspection.md").exists() else ""

    report = f"""# HME MOSI Missing Mask / Evaluation Stability Diagnosis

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
{source_text[:5000]}
```

## 3. Mask Distribution

{mask_distribution_table(mask_rows)}

Actual MR is close to the configured value and no zero-modality samples were observed.

## 4. Mask Reproducibility

{reproducibility_summary(repro_rows)}

This confirms that masks are reproducible only when the same seed/state is reset before mask generation. Normal consecutive validation/test calls consume RNG and produce different masks.

## 5. Repeated Evaluation Stability

No HME checkpoint files were saved by the training code, so the fallback diagnostic was used: short D192 seed=111 runs for MR=0.1 and MR=0.2, with 3 extra test evaluations after every epoch.

{repeated_eval_table(repeat_rows)}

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

- source inspection: `{REPORT_DIR / 'source_mask_inspection.md'}`
- mask distribution: `{CSV_DIR / 'mask_distribution.csv'}`
- mask reproducibility: `{CSV_DIR / 'mask_reproducibility.csv'}`
- repeated eval metrics: `{CSV_DIR / 'repeated_eval_metrics.csv'}`
- mask distribution report: `{REPORT_DIR / 'mask_distribution_summary.md'}`
- repeated eval report: `{REPORT_DIR / 'repeated_eval_stability.md'}`
"""
    (REPORT_DIR / "mosi_mask_diagnosis_summary.md").write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_DIR / 'mosi_mask_diagnosis_summary.md'}")


if __name__ == "__main__":
    main()
