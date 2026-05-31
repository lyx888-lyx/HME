#!/usr/bin/env python3
"""Aggregate HME MOSI reproduction metrics and write a Markdown report."""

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

METRIC_FIELDS = [
    "best_line_acc2_non_zero",
    "best_line_f_score_non_zero",
    "last_current_acc2_non_zero",
    "last_current_f_score_non_zero",
    "max_test_acc2_non_zero",
    "max_test_f_score_non_zero",
    "best_line_mae",
    "best_line_corr",
    "last_current_mae",
    "last_current_corr",
]

AGG_FIELDS = [
    "config_name",
    "missing_rate",
    "n_runs",
    "status_counts",
    "best_line_acc2_non_zero_mean",
    "best_line_acc2_non_zero_std",
    "best_line_f_score_non_zero_mean",
    "best_line_f_score_non_zero_std",
    "last_current_acc2_non_zero_mean",
    "last_current_acc2_non_zero_std",
    "last_current_f_score_non_zero_mean",
    "last_current_f_score_non_zero_std",
    "max_test_acc2_non_zero_mean",
    "max_test_acc2_non_zero_std",
    "max_test_f_score_non_zero_mean",
    "max_test_f_score_non_zero_std",
    "best_line_mae_mean",
    "best_line_mae_std",
    "best_line_corr_mean",
    "best_line_corr_std",
    "last_current_mae_mean",
    "last_current_mae_std",
    "last_current_corr_mean",
    "last_current_corr_std",
    "paper_acc",
    "paper_f1",
    "gap_acc_paper_minus_best_line",
    "gap_f1_paper_minus_best_line",
]


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AGG_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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


def fmt(value: float | None, digits: int = 2) -> str:
    if value is None or value == "":
        return "NA"
    if isinstance(value, str):
        parsed = as_float(value)
        if parsed is None:
            return value
        value = parsed
    return f"{value:.{digits}f}"


def mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None, None
    return mean(clean), stdev(clean) if len(clean) > 1 else 0.0


def mean_pm_std(row: Dict[str, object], metric: str) -> str:
    return f"{fmt(row.get(metric + '_mean'))}±{fmt(row.get(metric + '_std'))}"


def run_cmd(cmd: Sequence[str], cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        return result.stdout.strip()
    except Exception as exc:  # pragma: no cover - environment diagnostic only
        return f"unavailable ({exc})"


def torch_version() -> str:
    try:
        import torch  # type: ignore

        return torch.__version__
    except Exception as exc:
        return f"unavailable ({exc})"


def status_counts(rows: Sequence[Dict[str, str]]) -> str:
    counts: Dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row.get("status", "unknown")] += 1
    return "; ".join(f"{key}:{counts[key]}" for key in sorted(counts))


def aggregate(summary_rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in summary_rows:
        grouped[(row.get("config_name", ""), row.get("missing_rate", ""))].append(row)

    aggregate_rows: List[Dict[str, object]] = []
    for (config_name, missing_rate), rows in sorted(grouped.items()):
        metric_rows = [row for row in rows if as_float(row.get("best_line_acc2_non_zero")) is not None]
        out: Dict[str, object] = {
            "config_name": config_name,
            "missing_rate": missing_rate,
            "n_runs": len(metric_rows),
            "status_counts": status_counts(rows),
        }
        for metric in METRIC_FIELDS:
            values = [pct(as_float(row.get(metric))) for row in metric_rows]
            metric_mean, metric_std = mean_std([v for v in values if v is not None])
            out[f"{metric}_mean"] = metric_mean
            out[f"{metric}_std"] = metric_std

        paper = PAPER_TARGETS.get(missing_rate)
        if paper:
            out["paper_acc"], out["paper_f1"] = paper
            best_acc = out.get("best_line_acc2_non_zero_mean")
            best_f1 = out.get("best_line_f_score_non_zero_mean")
            out["gap_acc_paper_minus_best_line"] = paper[0] - best_acc if isinstance(best_acc, float) else None
            out["gap_f1_paper_minus_best_line"] = paper[1] - best_f1 if isinstance(best_f1, float) else None
        else:
            out["paper_acc"] = ""
            out["paper_f1"] = ""
            out["gap_acc_paper_minus_best_line"] = ""
            out["gap_f1_paper_minus_best_line"] = ""
        aggregate_rows.append(out)
    return aggregate_rows


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def source_locations() -> str:
    locations = [
        "HME_MSA/HME_main.py:301 argument parser, including --seed and --missing_rate",
        "HME_MSA/HME_main.py:424 train mask generation via generate_missing_matrix",
        "HME_MSA/HME_main.py:476 dev mask generation via generate_missing_matrix",
        "HME_MSA/HME_main.py:523 test mask generation via generate_missing_matrix",
        "HME_MSA/utils.py:52 generate_missing_matrix implementation",
        "HME_MSA/HME_main.py:623-669 current metrics and valid-loss selected best metrics",
    ]
    return "\n".join(f"- {item}" for item in locations)


def write_report(aggregate_rows: Sequence[Dict[str, object]], summary_rows: Sequence[Dict[str, str]], epoch_rows: Sequence[Dict[str, str]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_info = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    git_commit = run_cmd(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT) if (PROJECT_ROOT / ".git").exists() else "not a git repository"
    git_status = run_cmd(["git", "status", "--short"], cwd=PROJECT_ROOT) if (PROJECT_ROOT / ".git").exists() else ""

    main_rows = []
    for row in aggregate_rows:
        main_rows.append(
            [
                row["config_name"],
                row["missing_rate"],
                row["n_runs"],
                row["status_counts"],
                mean_pm_std(row, "best_line_acc2_non_zero"),
                mean_pm_std(row, "best_line_f_score_non_zero"),
                mean_pm_std(row, "last_current_acc2_non_zero"),
                mean_pm_std(row, "last_current_f_score_non_zero"),
                mean_pm_std(row, "max_test_acc2_non_zero"),
                mean_pm_std(row, "max_test_f_score_non_zero"),
                mean_pm_std(row, "best_line_mae"),
                mean_pm_std(row, "best_line_corr"),
            ]
        )

    gap_rows = []
    for row in aggregate_rows:
        gap_rows.append(
            [
                row["config_name"],
                row["missing_rate"],
                fmt(row.get("paper_acc")),
                fmt(row.get("paper_f1")),
                mean_pm_std(row, "best_line_acc2_non_zero"),
                mean_pm_std(row, "best_line_f_score_non_zero"),
                fmt(row.get("gap_acc_paper_minus_best_line")),
                fmt(row.get("gap_f1_paper_minus_best_line")),
            ]
        )

    d96_better = "not enough completed data"
    for mr in PAPER_TARGETS:
        d96 = next((r for r in aggregate_rows if r["config_name"] == "cfgD96" and r["missing_rate"] == mr), None)
        d192 = next((r for r in aggregate_rows if r["config_name"] == "cfgD192" and r["missing_rate"] == mr), None)
        if d96 and d192 and isinstance(d96.get("best_line_acc2_non_zero_mean"), float) and isinstance(d192.get("best_line_acc2_non_zero_mean"), float):
            if d96["best_line_acc2_non_zero_mean"] <= d192["best_line_acc2_non_zero_mean"]:
                d96_better = "no, D96 is not uniformly better by best_line ACC"
                break
        else:
            break
    else:
        d96_better = "yes, D96 is uniformly higher by best_line ACC"

    checkpoint_notes = []
    for row in aggregate_rows:
        best_acc = row.get("best_line_acc2_non_zero_mean")
        max_acc = row.get("max_test_acc2_non_zero_mean")
        if isinstance(best_acc, float) and isinstance(max_acc, float) and max_acc - best_acc >= 1.0:
            checkpoint_notes.append(f"{row['config_name']} MR={row['missing_rate']} max_test exceeds best_line by {max_acc - best_acc:.2f} ACC points")
    checkpoint_text = "; ".join(checkpoint_notes) if checkpoint_notes else "no large max_test versus best_line gap detected yet"

    success_notes = []
    for row in aggregate_rows:
        gap_acc = row.get("gap_acc_paper_minus_best_line")
        gap_f1 = row.get("gap_f1_paper_minus_best_line")
        if isinstance(gap_acc, float) and isinstance(gap_f1, float):
            close = abs(gap_acc) <= 1.0 and abs(gap_f1) <= 1.0
            success_notes.append(f"{row['config_name']} MR={row['missing_rate']}: {'close' if close else 'gap'} (ACC gap {gap_acc:.2f}, F1 gap {gap_f1:.2f})")
    success_text = "; ".join(success_notes) if success_notes else "no completed metrics available yet"

    mr02_notes = [r for r in aggregate_rows if r.get("missing_rate") == "0.2" and isinstance(r.get("gap_acc_paper_minus_best_line"), float)]
    mr02_text = "insufficient data"
    if mr02_notes:
        large = [r for r in mr02_notes if abs(r["gap_acc_paper_minus_best_line"]) > 2.0]
        mr02_text = "yes, MR=0.2 is more than 2 ACC points below paper for at least one config" if large else "no obvious abnormal MR=0.2 drop relative to paper"

    report = f"""# HME MOSI Random Missing Reproduction Summary

## Environment

- hostname: {socket.gethostname()}
- platform: {platform.platform()}
- GPU: {gpu_info or 'unavailable'}
- Python: {sys.version.split()[0]}
- PyTorch: {torch_version()}
- git commit: {git_commit}
- git status: {'clean' if not git_status else 'dirty; see local git status'}

## Experiment Matrix

{md_table(
    ['config_name', 'dataset', 'learning_rate', 'd_l', 'latent_dim', 'layers', 'hyper_depth', 'latent_layers', 'n_epochs', 'missing_rate', 'seeds/runs'],
    [
        ['cfgD96', 'mosi', '4e-5', '96', '96', '4', '3', '4', '200', '0.0, 0.1, 0.2', '111, 1111, 11111 when --seed is supported'],
        ['cfgD192', 'mosi', '4e-5', '192', '192', '4', '3', '4', '200', '0.0, 0.1, 0.2', '111, 1111, 11111 when --seed is supported'],
    ],
)}

## Main Results

`best_line_*` is selected by validation loss in the original training script. `max_test_*` is diagnostic only and must not be treated as the reproduced result.

{md_table(
    ['config', 'MR', 'n', 'status', 'best ACC', 'best F1', 'last ACC', 'last F1', 'max test ACC diagnostic only', 'max test F1 diagnostic only', 'best MAE', 'best Corr'],
    main_rows,
)}

## Paper Comparison

Paper targets are MOSI random missing protocol: MR=0.0 ACC/F1 86.4/86.3, MR=0.1 84.9/84.7, MR=0.2 82.9/82.9. Gap is paper minus reproduced `best_line`.

{md_table(
    ['config', 'MR', 'paper ACC', 'paper F1', 'reproduced ACC', 'reproduced F1', 'ACC gap', 'F1 gap'],
    gap_rows,
)}

## Key Findings

- Reproduction success: {success_text}
- D96 versus D192: {d96_better}
- MR=0.2 abnormal drop: {mr02_text}
- Checkpoint selection: source code selects by `valid_loss`; {checkpoint_text}
- Test oracle warning: `max_test_*` is higher-by-construction diagnostic information only.

## Recommendations

- If D96 is consistently better, use D96 as the MOSI reproduced baseline.
- If MR=0.0 is close but MR=0.2 is low, inspect the missing mask distribution and whether masks are regenerated for train/dev/test each epoch.
- If `best_line` and `max_test` differ substantially, record valid ACC/F1 and evaluate selecting checkpoints by validation ACC/F1.
- If all configs are more than 2 points below the paper, inspect data split, feature shape, label distribution, and official code/version differences.
- If OOM appears in `run_summary.csv`, lower batch size or prioritize D96.

## Missing-Mask Code Locations

{source_locations()}

## Artifacts

- epoch metrics: `{CSV_DIR / 'epoch_metrics.csv'}`
- run summary: `{CSV_DIR / 'run_summary.csv'}`
- aggregate table: `{CSV_DIR / 'aggregate_by_config_mr.csv'}`
- parsed logs: `{OUTPUT_ROOT / 'logs'}`

Parsed {len(summary_rows)} log files and {len(epoch_rows)} epoch rows.
"""

    (REPORT_DIR / "mosi_reproduce_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = read_csv(CSV_DIR / "run_summary.csv")
    epoch_rows = read_csv(CSV_DIR / "epoch_metrics.csv")
    aggregate_rows = aggregate(summary_rows)
    write_csv(CSV_DIR / "aggregate_by_config_mr.csv", aggregate_rows)
    write_report(aggregate_rows, summary_rows, epoch_rows)
    print(f"Wrote {CSV_DIR / 'aggregate_by_config_mr.csv'} ({len(aggregate_rows)} rows)")
    print(f"Wrote {REPORT_DIR / 'mosi_reproduce_summary.md'}")


if __name__ == "__main__":
    main()
