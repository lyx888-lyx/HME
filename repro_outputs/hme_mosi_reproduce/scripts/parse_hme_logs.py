#!/usr/bin/env python3
"""Parse HME MOSI reproduction logs into epoch-level and run-level CSV files."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


OUTPUT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = OUTPUT_ROOT / "logs"
CSV_DIR = OUTPUT_ROOT / "csv"

EPOCH_RE = re.compile(
    r"epoch:(?P<epoch>\d+),\s*train_loss:(?P<train_loss>[-+0-9.eE]+),\s*"
    r"valid_loss:(?P<valid_loss>[-+0-9.eE]+),\s*test_acc2:(?P<test_acc2>[-+0-9.eE]+)"
)
CURRENT_RE = re.compile(
    r"current mae:(?P<current_mae>[-+0-9.eE]+),\s*current corr:(?P<current_corr>[-+0-9.eE]+),\s*"
    r"acc7:(?P<acc7>[-+0-9.eE]+),\s*acc5:(?P<acc5>[-+0-9.eE]+),\s*"
    r"acc2_non_zero:(?P<acc2_non_zero>[-+0-9.eE]+),\s*"
    r"f_score_non_zero:(?P<f_score_non_zero>[-+0-9.eE]+),\s*"
    r"acc2:(?P<acc2>[-+0-9.eE]+),\s*f_score:(?P<f_score>[-+0-9.eE]+)"
)
BEST_RE = re.compile(
    r"best mae:(?P<best_line_mae>[-+0-9.eE]+),\s*current corr:(?P<best_line_corr>[-+0-9.eE]+),\s*"
    r"acc7:(?P<best_line_acc7>[-+0-9.eE]+),\s*acc5:(?P<best_line_acc5>[-+0-9.eE]+),\s*"
    r"acc2_non_zero:(?P<best_line_acc2_non_zero>[-+0-9.eE]+),\s*"
    r"f_score_non_zero:(?P<best_line_f_score_non_zero>[-+0-9.eE]+),\s*"
    r"acc2:(?P<best_line_acc2>[-+0-9.eE]+),\s*f_score:(?P<best_line_f_score>[-+0-9.eE]+)"
)
NAME_RE = re.compile(
    r"mosi_(?P<config_name>cfgD\d+)_mr(?P<missing_rate>[0-9.]+)_(?P<seed_or_run>(?:seed\d+|run\d+))"
)


EPOCH_FIELDS = [
    "config_name",
    "missing_rate",
    "seed_or_run",
    "epoch",
    "train_loss",
    "valid_loss",
    "test_acc2",
    "current_mae",
    "current_corr",
    "acc7",
    "acc5",
    "acc2_non_zero",
    "f_score_non_zero",
    "acc2",
    "f_score",
    "log_path",
]

SUMMARY_FIELDS = [
    "config_name",
    "missing_rate",
    "seed_or_run",
    "status",
    "final_epoch",
    "best_line_mae",
    "best_line_corr",
    "best_line_acc2_non_zero",
    "best_line_f_score_non_zero",
    "best_line_acc2",
    "best_line_f_score",
    "last_current_mae",
    "last_current_corr",
    "last_current_acc2_non_zero",
    "last_current_f_score_non_zero",
    "max_test_acc2_non_zero",
    "max_test_f_score_non_zero",
    "epoch_of_max_test_acc2_non_zero",
    "min_current_mae",
    "epoch_of_min_current_mae",
    "log_path",
]


def to_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


def parse_name(path: Path) -> Dict[str, str]:
    match = NAME_RE.search(path.stem)
    if match:
        return match.groupdict()
    return {"config_name": "unknown", "missing_rate": "", "seed_or_run": path.stem}


def parse_log(path: Path) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    meta = parse_name(path)
    epoch_rows: List[Dict[str, object]] = []
    best_line: Optional[Dict[str, str]] = None
    pending_epoch: Optional[Dict[str, str]] = None
    text_markers: List[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if "Traceback" in line:
                text_markers.append("traceback")
            if "CUDA out of memory" in line or "out of memory" in line.lower():
                text_markers.append("oom")
            if "[FAIL]" in line or "RUN_STATUS=failed" in line:
                text_markers.append("failed")

            epoch_match = EPOCH_RE.search(line)
            if epoch_match:
                pending_epoch = epoch_match.groupdict()
                continue

            current_match = CURRENT_RE.search(line)
            if current_match and pending_epoch:
                row: Dict[str, object] = {}
                row.update(meta)
                row.update(pending_epoch)
                row.update(current_match.groupdict())
                row["log_path"] = str(path)
                epoch_rows.append(row)
                pending_epoch = None
                continue

            best_match = BEST_RE.search(line)
            if best_match:
                best_line = best_match.groupdict()

    status = "completed"
    if "oom" in text_markers:
        status = "oom"
    elif text_markers:
        status = "failed"
    elif not epoch_rows:
        status = "no_metrics"

    summary: Dict[str, object] = {
        "config_name": meta["config_name"],
        "missing_rate": meta["missing_rate"],
        "seed_or_run": meta["seed_or_run"],
        "status": status,
        "final_epoch": "",
        "best_line_mae": "",
        "best_line_corr": "",
        "best_line_acc2_non_zero": "",
        "best_line_f_score_non_zero": "",
        "best_line_acc2": "",
        "best_line_f_score": "",
        "last_current_mae": "",
        "last_current_corr": "",
        "last_current_acc2_non_zero": "",
        "last_current_f_score_non_zero": "",
        "max_test_acc2_non_zero": "",
        "max_test_f_score_non_zero": "",
        "epoch_of_max_test_acc2_non_zero": "",
        "min_current_mae": "",
        "epoch_of_min_current_mae": "",
        "log_path": str(path),
    }

    if epoch_rows:
        last = epoch_rows[-1]
        summary["final_epoch"] = last["epoch"]
        summary["last_current_mae"] = last["current_mae"]
        summary["last_current_corr"] = last["current_corr"]
        summary["last_current_acc2_non_zero"] = last["acc2_non_zero"]
        summary["last_current_f_score_non_zero"] = last["f_score_non_zero"]

        max_acc_row = max(epoch_rows, key=lambda row: to_float(row["acc2_non_zero"]))
        summary["max_test_acc2_non_zero"] = max_acc_row["acc2_non_zero"]
        summary["max_test_f_score_non_zero"] = max_acc_row["f_score_non_zero"]
        summary["epoch_of_max_test_acc2_non_zero"] = max_acc_row["epoch"]

        min_mae_row = min(epoch_rows, key=lambda row: to_float(row["current_mae"]))
        summary["min_current_mae"] = min_mae_row["current_mae"]
        summary["epoch_of_min_current_mae"] = min_mae_row["epoch"]

    if best_line:
        for field in [
            "best_line_mae",
            "best_line_corr",
            "best_line_acc2_non_zero",
            "best_line_f_score_non_zero",
            "best_line_acc2",
            "best_line_f_score",
        ]:
            summary[field] = best_line.get(field, "")

    return epoch_rows, summary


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

    for log_path in sorted(LOG_DIR.glob("*.log")):
        if log_path.name.startswith("master_run_"):
            continue
        epoch_rows, summary = parse_log(log_path)
        all_epoch_rows.extend(epoch_rows)
        summaries.append(summary)

    write_csv(CSV_DIR / "epoch_metrics.csv", EPOCH_FIELDS, all_epoch_rows)
    write_csv(CSV_DIR / "run_summary.csv", SUMMARY_FIELDS, summaries)
    print(f"Wrote {CSV_DIR / 'epoch_metrics.csv'} ({len(all_epoch_rows)} rows)")
    print(f"Wrote {CSV_DIR / 'run_summary.csv'} ({len(summaries)} rows)")


if __name__ == "__main__":
    main()
