#!/usr/bin/env python3
"""Aggregate checkpoint-selection diagnostics for HME MOSI."""

from __future__ import annotations

import csv
import platform
import socket
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Sequence


OUTPUT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = OUTPUT_ROOT.parents[1]
CSV_DIR = OUTPUT_ROOT / "csv"
REPORT_DIR = OUTPUT_ROOT / "reports"

PAPER_TARGETS = {
    "0.0": (86.4, 86.3),
    "0.1": (84.9, 84.7),
    "0.2": (82.9, 82.9),
}

STRATEGIES = {
    "valid_loss": ("test_acc2_non_zero_by_valid_loss", "test_f1_non_zero_by_valid_loss"),
    "valid_mae": ("test_acc2_non_zero_by_valid_mae", "test_f1_non_zero_by_valid_mae"),
    "valid_acc": ("test_acc2_non_zero_by_valid_acc2_non_zero", "test_f1_non_zero_by_valid_acc2_non_zero"),
    "valid_f1": ("test_acc2_non_zero_by_valid_f1_non_zero", "test_f1_non_zero_by_valid_f1_non_zero"),
    "max_test_acc": ("max_test_acc2_non_zero", "test_f1_non_zero_at_max_test_acc2"),
    "max_test_f1": ("test_acc2_non_zero_at_max_test_f1", "max_test_f1_non_zero"),
}

AGG_FIELDS = [
    "config_name",
    "missing_rate",
    "n_runs",
    "status_counts",
    "paper_acc",
    "paper_f1",
]

for strategy in STRATEGIES:
    AGG_FIELDS.extend([
        f"{strategy}_acc_mean",
        f"{strategy}_acc_std",
        f"{strategy}_f1_mean",
        f"{strategy}_f1_std",
        f"{strategy}_gap_acc",
        f"{strategy}_gap_f1",
    ])


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value: object) -> float | None:
    try:
        if value == "" or value is None:
            return None
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def pct(value: float | None) -> float | None:
    if value is None:
        return None
    return value * 100 if abs(value) <= 1.5 else value


def mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None, None
    return mean(clean), stdev(clean) if len(clean) > 1 else 0.0


def fmt(value: object, digits: int = 2) -> str:
    parsed = as_float(value)
    if parsed is None:
        return "NA" if value in ("", None) else str(value)
    return f"{parsed:.{digits}f}"


def pm(row: Dict[str, object], prefix: str, kind: str) -> str:
    return f"{fmt(row.get(prefix + '_' + kind + '_mean'))}+/-{fmt(row.get(prefix + '_' + kind + '_std'))}"


def status_counts(rows: Sequence[Dict[str, str]]) -> str:
    counts: Dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row.get("status", "unknown")] += 1
    return "; ".join(f"{key}:{counts[key]}" for key in sorted(counts))


def aggregate(rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("config_name", ""), row.get("missing_rate", ""))].append(row)

    aggregate_rows: List[Dict[str, object]] = []
    for (config_name, missing_rate), group in sorted(grouped.items()):
        completed = [row for row in group if row.get("status") == "completed" and as_float(row.get("test_acc2_non_zero_by_valid_loss")) is not None]
        paper_acc, paper_f1 = PAPER_TARGETS.get(missing_rate, ("", ""))
        out: Dict[str, object] = {
            "config_name": config_name,
            "missing_rate": missing_rate,
            "n_runs": len(completed),
            "status_counts": status_counts(group),
            "paper_acc": paper_acc,
            "paper_f1": paper_f1,
        }
        for strategy, (acc_key, f1_key) in STRATEGIES.items():
            acc_values = [pct(as_float(row.get(acc_key))) for row in completed]
            f1_values = [pct(as_float(row.get(f1_key))) for row in completed]
            acc_mean, acc_std = mean_std([v for v in acc_values if v is not None])
            f1_mean, f1_std = mean_std([v for v in f1_values if v is not None])
            out[f"{strategy}_acc_mean"] = acc_mean
            out[f"{strategy}_acc_std"] = acc_std
            out[f"{strategy}_f1_mean"] = f1_mean
            out[f"{strategy}_f1_std"] = f1_std
            out[f"{strategy}_gap_acc"] = paper_acc - acc_mean if isinstance(paper_acc, float) and acc_mean is not None else ""
            out[f"{strategy}_gap_f1"] = paper_f1 - f1_mean if isinstance(paper_f1, float) and f1_mean is not None else ""
        aggregate_rows.append(out)
    return aggregate_rows


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AGG_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def run_cmd(cmd: Sequence[str], cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        return result.stdout.strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def torch_version() -> str:
    try:
        import torch  # type: ignore

        return torch.__version__
    except Exception as exc:
        return f"unavailable ({exc})"


def write_report(aggregate_rows: Sequence[Dict[str, object]], run_rows: Sequence[Dict[str, str]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    source_text = (REPORT_DIR / "source_inspection.md").read_text(encoding="utf-8") if (REPORT_DIR / "source_inspection.md").exists() else ""
    gpu_info = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    git_commit = run_cmd(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT) if (PROJECT_ROOT / ".git").exists() else "not a git repository"

    rows = []
    for row in aggregate_rows:
        rows.append([
            row["config_name"],
            row["missing_rate"],
            row["n_runs"],
            pm(row, "valid_loss", "acc"),
            pm(row, "valid_loss", "f1"),
            pm(row, "valid_mae", "acc"),
            pm(row, "valid_mae", "f1"),
            pm(row, "valid_acc", "acc"),
            pm(row, "valid_acc", "f1"),
            pm(row, "valid_f1", "acc"),
            pm(row, "valid_f1", "f1"),
            pm(row, "max_test_acc", "acc"),
            pm(row, "max_test_acc", "f1"),
            fmt(row["paper_acc"]),
            fmt(row["paper_f1"]),
        ])

    gap_rows = []
    for row in aggregate_rows:
        gap_rows.append([
            row["config_name"],
            row["missing_rate"],
            fmt(row.get("valid_loss_gap_acc")),
            fmt(row.get("valid_loss_gap_f1")),
            fmt(row.get("valid_acc_gap_acc")),
            fmt(row.get("valid_acc_gap_f1")),
            fmt(row.get("valid_f1_gap_acc")),
            fmt(row.get("valid_f1_gap_f1")),
            fmt(row.get("max_test_acc_gap_acc")),
            fmt(row.get("max_test_acc_gap_f1")),
        ])

    findings = []
    for row in aggregate_rows:
        vl = as_float(row.get("valid_loss_acc_mean"))
        va = as_float(row.get("valid_acc_acc_mean"))
        vf = as_float(row.get("valid_f1_acc_mean"))
        mt = as_float(row.get("max_test_acc_acc_mean"))
        paper_acc = as_float(row.get("paper_acc"))
        if None not in (vl, va, vf, mt, paper_acc):
            findings.append(
                f"{row['config_name']} MR={row['missing_rate']}: valid_acc selection changes ACC by {va - vl:+.2f} points versus valid_loss; valid_f1 selection changes ACC by {vf - vl:+.2f}; max_test exceeds valid_acc by {mt - va:+.2f}; valid_acc gap to paper is {paper_acc - va:+.2f}."
            )

    report = f"""# HME MOSI Checkpoint Selection Diagnosis

## 1. Background

The previous MOSI reproduction showed that valid-loss `best_line` results were below the paper table, while diagnostic max-test values were close to the paper for D192 at MR=0.0 and MR=0.1. This run records validation ACC/F1 at every epoch and compares legal validation-based checkpoint rules against diagnostic test-oracle rules.

Environment: hostname `{socket.gethostname()}`, platform `{platform.platform()}`, GPU `{gpu_info}`, Python `{sys.version.split()[0]}`, PyTorch `{torch_version()}`, git commit `{git_commit}`.

## 2. Source Inspection

Summary from `source_inspection.md`:

- Original early stopping is driven only by `valid_loss`.
- Original `best_line` means the test metrics observed at the epoch where `valid_loss` improved.
- This diagnosis adds validation-set MAE/Corr/ACC/F1 logging with `CKPT_METRICS` lines.
- It does not change model forward, loss, optimizer, missing-mask generation logic, data split, or early stopping.
- The existing `torch.as_tensor(batch_ps, device=DEVICE)` compatibility fix is retained and documented.
- The added validation metric pass preserves and restores RNG state so it does not shift the original following test evaluation or later train masks.

## 3. Experiment Matrix

{md_table(
    ["config", "dataset", "learning_rate", "d_l", "latent_dim", "MR", "seeds", "n_epochs"],
    [["cfgD192", "mosi", "4e-5", "192", "192", "0.0, 0.1, 0.2", "111, 1111, 11111", "200"]],
)}

## 4. Main Results

Validation-based strategies are valid reproduction candidates. `max_test_*` is diagnostic only.

{md_table(
    ["config", "MR", "n", "valid_loss ACC", "valid_loss F1", "valid_mae ACC", "valid_mae F1", "valid_acc ACC", "valid_acc F1", "valid_f1 ACC", "valid_f1 F1", "max_test ACC diag", "max_test F1 diag", "paper ACC", "paper F1"],
    rows,
)}

Gap is paper minus selected test metric:

{md_table(
    ["config", "MR", "valid_loss ACC gap", "valid_loss F1 gap", "valid_acc ACC gap", "valid_acc F1 gap", "valid_f1 ACC gap", "valid_f1 F1 gap", "max_test ACC gap diag", "max_test F1 gap diag"],
    gap_rows,
)}

## 5. Checkpoint Selection Findings

{chr(10).join(f"- {item}" for item in findings) if findings else "- No completed runs available yet."}

Questions addressed:

- If valid ACC/F1 selection closes the paper gap, checkpoint selection is the main explanation.
- If only max-test closes the gap, local strict reproduction remains unsuccessful and the paper table may depend on a different or insufficiently specified checkpoint selection protocol.
- ACC/F1-optimal epochs can differ from MAE/loss-optimal epochs; this report quantifies that difference through the strategy table above.
- MR=0.2 remains suspect if all validation-based strategies stay several points below the paper.

## 6. Conclusion

Use validation-based checkpoint selection (`valid_acc` or `valid_f1`) as the strict diagnostic criterion. Treat `max_test` only as an upper-bound diagnostic. For future HME innovation experiments, report both the original valid-loss baseline and a validation-ACC/F1-selected baseline if this run shows a meaningful selection effect.

## Source Inspection Appendix

```text
{source_text[:6000]}
```

## Artifacts

- epoch metrics: `{CSV_DIR / 'epoch_valid_test_metrics.csv'}`
- run summary: `{CSV_DIR / 'run_ckpt_summary.csv'}`
- aggregate table: `{CSV_DIR / 'aggregate_ckpt_selection_by_config_mr.csv'}`
- logs: `{OUTPUT_ROOT / 'logs'}`
"""
    (REPORT_DIR / "mosi_checkpoint_selection_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    run_rows = read_csv(CSV_DIR / "run_ckpt_summary.csv")
    aggregate_rows = aggregate(run_rows)
    write_csv(CSV_DIR / "aggregate_ckpt_selection_by_config_mr.csv", aggregate_rows)
    write_report(aggregate_rows, run_rows)
    print(f"Wrote {CSV_DIR / 'aggregate_ckpt_selection_by_config_mr.csv'} ({len(aggregate_rows)} rows)")
    print(f"Wrote {REPORT_DIR / 'mosi_checkpoint_selection_summary.md'}")


if __name__ == "__main__":
    main()
