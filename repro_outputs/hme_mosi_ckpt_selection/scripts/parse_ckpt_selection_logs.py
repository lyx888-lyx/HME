#!/usr/bin/env python3
"""Parse HME checkpoint-selection diagnostic logs."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List


OUTPUT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = OUTPUT_ROOT / "logs"
CSV_DIR = OUTPUT_ROOT / "csv"

NAME_RE = re.compile(
    r"mosi_ckpt_(?P<config_name>cfgD\d+)_mr(?P<missing_rate>[0-9.]+)_seed(?P<seed>\d+)"
)

CKPT_RE = re.compile(
    r"CKPT_METRICS epoch:(?P<epoch>\d+),\s*"
    r"train_loss:(?P<train_loss>[-+0-9.eE]+),\s*"
    r"valid_loss:(?P<valid_loss>[-+0-9.eE]+),\s*"
    r"valid_mae:(?P<valid_mae>[-+0-9.eE]+),\s*"
    r"valid_corr:(?P<valid_corr>[-+0-9.eE]+),\s*"
    r"valid_acc7:(?P<valid_acc7>[-+0-9.eE]+),\s*"
    r"valid_acc5:(?P<valid_acc5>[-+0-9.eE]+),\s*"
    r"valid_acc2_non_zero:(?P<valid_acc2_non_zero>[-+0-9.eE]+),\s*"
    r"valid_f_score_non_zero:(?P<valid_f_score_non_zero>[-+0-9.eE]+),\s*"
    r"valid_acc2:(?P<valid_acc2>[-+0-9.eE]+),\s*"
    r"valid_f_score:(?P<valid_f_score>[-+0-9.eE]+),\s*"
    r"test_mae:(?P<test_mae>[-+0-9.eE]+),\s*"
    r"test_corr:(?P<test_corr>[-+0-9.eE]+),\s*"
    r"test_acc7:(?P<test_acc7>[-+0-9.eE]+),\s*"
    r"test_acc5:(?P<test_acc5>[-+0-9.eE]+),\s*"
    r"test_acc2_non_zero:(?P<test_acc2_non_zero>[-+0-9.eE]+),\s*"
    r"test_f_score_non_zero:(?P<test_f_score_non_zero>[-+0-9.eE]+),\s*"
    r"test_acc2:(?P<test_acc2>[-+0-9.eE]+),\s*"
    r"test_f_score:(?P<test_f_score>[-+0-9.eE]+)"
)

EPOCH_FIELDS = [
    "config_name",
    "missing_rate",
    "seed",
    "epoch",
    "train_loss",
    "valid_loss",
    "valid_mae",
    "valid_corr",
    "valid_acc7",
    "valid_acc5",
    "valid_acc2_non_zero",
    "valid_f_score_non_zero",
    "valid_acc2",
    "valid_f_score",
    "test_mae",
    "test_corr",
    "test_acc7",
    "test_acc5",
    "test_acc2_non_zero",
    "test_f_score_non_zero",
    "test_acc2",
    "test_f_score",
    "log_path",
]

SUMMARY_FIELDS = [
    "config_name",
    "missing_rate",
    "seed",
    "status",
    "final_epoch",
    "epoch_by_valid_loss",
    "valid_loss_min",
    "test_acc2_non_zero_by_valid_loss",
    "test_f1_non_zero_by_valid_loss",
    "test_mae_by_valid_loss",
    "test_corr_by_valid_loss",
    "epoch_by_valid_mae",
    "valid_mae_min",
    "test_acc2_non_zero_by_valid_mae",
    "test_f1_non_zero_by_valid_mae",
    "test_mae_by_valid_mae",
    "test_corr_by_valid_mae",
    "epoch_by_valid_acc2_non_zero",
    "valid_acc2_non_zero_max",
    "test_acc2_non_zero_by_valid_acc2_non_zero",
    "test_f1_non_zero_by_valid_acc2_non_zero",
    "test_mae_by_valid_acc2_non_zero",
    "test_corr_by_valid_acc2_non_zero",
    "epoch_by_valid_f1_non_zero",
    "valid_f1_non_zero_max",
    "test_acc2_non_zero_by_valid_f1_non_zero",
    "test_f1_non_zero_by_valid_f1_non_zero",
    "test_mae_by_valid_f1_non_zero",
    "test_corr_by_valid_f1_non_zero",
    "epoch_by_max_test_acc2_non_zero",
    "max_test_acc2_non_zero",
    "test_f1_non_zero_at_max_test_acc2",
    "epoch_by_max_test_f1_non_zero",
    "max_test_f1_non_zero",
    "test_acc2_non_zero_at_max_test_f1",
    "log_path",
]


def parse_name(path: Path) -> Dict[str, str]:
    match = NAME_RE.search(path.stem)
    if match:
        return match.groupdict()
    return {"config_name": "unknown", "missing_rate": "", "seed": ""}


def as_float(row: Dict[str, object], key: str) -> float:
    try:
        return float(row[key])  # type: ignore[arg-type]
    except Exception:
        return math.nan


def pick_min(rows: List[Dict[str, object]], key: str) -> Dict[str, object]:
    return min(rows, key=lambda row: as_float(row, key))


def pick_max(rows: List[Dict[str, object]], key: str) -> Dict[str, object]:
    return max(rows, key=lambda row: as_float(row, key))


def parse_log(path: Path) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    meta = parse_name(path)
    rows: List[Dict[str, object]] = []
    markers: List[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if "CUDA out of memory" in line or "out of memory" in line.lower():
                markers.append("oom")
            elif "Traceback" in line or "[FAIL]" in line:
                markers.append("failed")
            match = CKPT_RE.search(line)
            if match:
                row: Dict[str, object] = {}
                row.update(meta)
                row.update(match.groupdict())
                row["log_path"] = str(path)
                rows.append(row)

    status = "completed"
    if "oom" in markers:
        status = "oom"
    elif markers:
        status = "failed"
    elif not rows:
        status = "no_metrics"

    summary: Dict[str, object] = {field: "" for field in SUMMARY_FIELDS}
    summary.update(meta)
    summary["status"] = status
    summary["log_path"] = str(path)

    if not rows:
        return rows, summary

    summary["final_epoch"] = rows[-1]["epoch"]

    by_valid_loss = pick_min(rows, "valid_loss")
    summary["epoch_by_valid_loss"] = by_valid_loss["epoch"]
    summary["valid_loss_min"] = by_valid_loss["valid_loss"]
    summary["test_acc2_non_zero_by_valid_loss"] = by_valid_loss["test_acc2_non_zero"]
    summary["test_f1_non_zero_by_valid_loss"] = by_valid_loss["test_f_score_non_zero"]
    summary["test_mae_by_valid_loss"] = by_valid_loss["test_mae"]
    summary["test_corr_by_valid_loss"] = by_valid_loss["test_corr"]

    by_valid_mae = pick_min(rows, "valid_mae")
    summary["epoch_by_valid_mae"] = by_valid_mae["epoch"]
    summary["valid_mae_min"] = by_valid_mae["valid_mae"]
    summary["test_acc2_non_zero_by_valid_mae"] = by_valid_mae["test_acc2_non_zero"]
    summary["test_f1_non_zero_by_valid_mae"] = by_valid_mae["test_f_score_non_zero"]
    summary["test_mae_by_valid_mae"] = by_valid_mae["test_mae"]
    summary["test_corr_by_valid_mae"] = by_valid_mae["test_corr"]

    by_valid_acc = pick_max(rows, "valid_acc2_non_zero")
    summary["epoch_by_valid_acc2_non_zero"] = by_valid_acc["epoch"]
    summary["valid_acc2_non_zero_max"] = by_valid_acc["valid_acc2_non_zero"]
    summary["test_acc2_non_zero_by_valid_acc2_non_zero"] = by_valid_acc["test_acc2_non_zero"]
    summary["test_f1_non_zero_by_valid_acc2_non_zero"] = by_valid_acc["test_f_score_non_zero"]
    summary["test_mae_by_valid_acc2_non_zero"] = by_valid_acc["test_mae"]
    summary["test_corr_by_valid_acc2_non_zero"] = by_valid_acc["test_corr"]

    by_valid_f1 = pick_max(rows, "valid_f_score_non_zero")
    summary["epoch_by_valid_f1_non_zero"] = by_valid_f1["epoch"]
    summary["valid_f1_non_zero_max"] = by_valid_f1["valid_f_score_non_zero"]
    summary["test_acc2_non_zero_by_valid_f1_non_zero"] = by_valid_f1["test_acc2_non_zero"]
    summary["test_f1_non_zero_by_valid_f1_non_zero"] = by_valid_f1["test_f_score_non_zero"]
    summary["test_mae_by_valid_f1_non_zero"] = by_valid_f1["test_mae"]
    summary["test_corr_by_valid_f1_non_zero"] = by_valid_f1["test_corr"]

    by_test_acc = pick_max(rows, "test_acc2_non_zero")
    summary["epoch_by_max_test_acc2_non_zero"] = by_test_acc["epoch"]
    summary["max_test_acc2_non_zero"] = by_test_acc["test_acc2_non_zero"]
    summary["test_f1_non_zero_at_max_test_acc2"] = by_test_acc["test_f_score_non_zero"]

    by_test_f1 = pick_max(rows, "test_f_score_non_zero")
    summary["epoch_by_max_test_f1_non_zero"] = by_test_f1["epoch"]
    summary["max_test_f1_non_zero"] = by_test_f1["test_f_score_non_zero"]
    summary["test_acc2_non_zero_at_max_test_f1"] = by_test_f1["test_acc2_non_zero"]

    return rows, summary


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    all_epoch_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    for log_path in sorted(LOG_DIR.glob("mosi_ckpt_*.log")):
        epoch_rows, summary = parse_log(log_path)
        all_epoch_rows.extend(epoch_rows)
        summaries.append(summary)
    write_csv(CSV_DIR / "epoch_valid_test_metrics.csv", EPOCH_FIELDS, all_epoch_rows)
    write_csv(CSV_DIR / "run_ckpt_summary.csv", SUMMARY_FIELDS, summaries)
    print(f"Wrote {CSV_DIR / 'epoch_valid_test_metrics.csv'} ({len(all_epoch_rows)} rows)")
    print(f"Wrote {CSV_DIR / 'run_ckpt_summary.csv'} ({len(summaries)} rows)")


if __name__ == "__main__":
    main()
