#!/usr/bin/env python3
"""Run/parse repeated-evaluation diagnostics for dynamic HME eval masks.

No HME training checkpoints are saved by the current code, so this script uses
the fallback requested in the task: short D192 MOSI runs with extra repeated
test evaluations after each epoch.
"""

from __future__ import annotations

import csv
import re
import subprocess
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List


OUTPUT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = OUTPUT_ROOT.parents[1]
LOG_DIR = OUTPUT_ROOT / "logs" / "repeated_eval"
CSV_DIR = OUTPUT_ROOT / "csv"
REPORT_DIR = OUTPUT_ROOT / "reports"

REPEAT_RE = re.compile(
    r"REPEAT_EVAL epoch:(?P<epoch>\d+),\s*repeat_id:(?P<repeat_id>\d+),\s*"
    r"test_mae:(?P<test_mae>[-+0-9.eE]+),\s*test_corr:(?P<test_corr>[-+0-9.eE]+),\s*"
    r"test_acc7:(?P<test_acc7>[-+0-9.eE]+),\s*test_acc5:(?P<test_acc5>[-+0-9.eE]+),\s*"
    r"test_acc2_non_zero:(?P<test_acc2_non_zero>[-+0-9.eE]+),\s*"
    r"test_f_score_non_zero:(?P<test_f_score_non_zero>[-+0-9.eE]+),\s*"
    r"test_acc2:(?P<test_acc2>[-+0-9.eE]+),\s*test_f_score:(?P<test_f_score>[-+0-9.eE]+),\s*"
    r"actual_missing_rate:(?P<actual_missing_rate>[-+0-9.eE]+),\s*"
    r"average_available_modalities:(?P<average_available_modalities>[-+0-9.eE]+),\s*"
    r"mask_hash:(?P<mask_hash>[a-f0-9]+)"
)

FIELDS = [
    "config_name",
    "missing_rate",
    "seed",
    "epoch",
    "repeat_id",
    "test_mae",
    "test_corr",
    "test_acc7",
    "test_acc5",
    "test_acc2_non_zero",
    "test_f_score_non_zero",
    "test_acc2",
    "test_f_score",
    "actual_missing_rate",
    "average_available_modalities",
    "mask_distribution_hash",
    "log_path",
]


def existing_hme_checkpoints() -> List[Path]:
    candidates: List[Path] = []
    for pattern in ["**/*.pt", "**/*.pth"]:
        for path in PROJECT_ROOT.glob(pattern):
            text = str(path)
            if "BERT_en" in text or "__pycache__" in text:
                continue
            if path.is_file():
                candidates.append(path)
    return sorted(set(candidates))


def run_fallback() -> List[Path]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logs: List[Path] = []
    for mr in ["0.1", "0.2"]:
        log_path = LOG_DIR / f"mosi_repeat_cfgD192_mr{mr}_seed111.log"
        if log_path.exists():
            stamp = time.strftime("%Y%m%d_%H%M%S")
            log_path = LOG_DIR / f"mosi_repeat_cfgD192_mr{mr}_seed111_{stamp}.log"
        cmd = [
            "python3",
            "HME_main.py",
            "--dataset=mosi",
            "--learning_rate=4e-5",
            "--d_l=192",
            f"--missing_rate={mr}",
            "--layers=4",
            "--hyper_depth=3",
            "--latent_layers=4",
            "--latent_dim=192",
            "--n_epochs=20",
            "--seed=111",
            "--diagnostic_repeat_eval_times=3",
        ]
        print(f"[RUN] mr={mr} log={log_path}")
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write("[COMMAND] " + " ".join(cmd) + "\n")
            handle.flush()
            proc = subprocess.run(cmd, cwd=PROJECT_ROOT / "HME_MSA", text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            handle.write(proc.stdout)
            handle.write(f"\n[STATUS] exit_code={proc.returncode}\n")
        logs.append(log_path)
    return logs


def parse_logs() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for log_path in sorted(LOG_DIR.glob("mosi_repeat_cfgD192_mr*_seed111*.log")):
        name = log_path.stem
        mr_match = re.search(r"mr(?P<mr>[0-9.]+)_seed(?P<seed>\d+)", name)
        mr = mr_match.group("mr") if mr_match else ""
        seed = mr_match.group("seed") if mr_match else ""
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = REPEAT_RE.search(line)
                if not match:
                    continue
                row: Dict[str, object] = {
                    "config_name": "cfgD192",
                    "missing_rate": mr,
                    "seed": seed,
                    "log_path": str(log_path),
                }
                row.update(match.groupdict())
                row["mask_distribution_hash"] = row.pop("mask_hash")
                rows.append(row)
    return rows


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def as_float(row: Dict[str, object], key: str) -> float:
    return float(row[key])  # type: ignore[arg-type]


def summarize(rows: List[Dict[str, object]]) -> str:
    lines = [
        "# Repeated Evaluation Stability",
        "",
        "No saved HME checkpoints were found, so this uses the requested fallback: short D192 seed=111 runs with 3 extra test evaluations after every epoch.",
        "",
        "| MR | rows | mean epoch-level ACC std | max epoch ACC range | mean epoch-level F1 std | max epoch F1 range | unique mask hashes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mr in sorted({str(row["missing_rate"]) for row in rows}):
        mr_rows = [row for row in rows if str(row["missing_rate"]) == mr]
        by_epoch: Dict[str, List[Dict[str, object]]] = {}
        for row in mr_rows:
            by_epoch.setdefault(str(row["epoch"]), []).append(row)
        acc_stds, f1_stds, acc_ranges, f1_ranges = [], [], [], []
        for epoch_rows in by_epoch.values():
            accs = [as_float(row, "test_acc2_non_zero") * 100 for row in epoch_rows]
            f1s = [as_float(row, "test_f_score_non_zero") * 100 for row in epoch_rows]
            if len(accs) > 1:
                acc_stds.append(stdev(accs))
                f1_stds.append(stdev(f1s))
                acc_ranges.append(max(accs) - min(accs))
                f1_ranges.append(max(f1s) - min(f1s))
        unique_hashes = len({row["mask_distribution_hash"] for row in mr_rows})
        lines.append(
            f"| {mr} | {len(mr_rows)} | {mean(acc_stds):.3f} | {max(acc_ranges):.3f} | {mean(f1_stds):.3f} | {max(f1_ranges):.3f} | {unique_hashes} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints = existing_hme_checkpoints()
    if checkpoints:
        print("[INFO] Found possible checkpoints, but no generic loader is implemented for this code path:")
        for path in checkpoints:
            print(f"  {path}")
    else:
        print("[INFO] No saved HME checkpoints found; running fallback repeated-eval diagnostic.")
    run_fallback()
    rows = parse_logs()
    write_csv(CSV_DIR / "repeated_eval_metrics.csv", FIELDS, rows)
    (REPORT_DIR / "repeated_eval_stability.md").write_text(summarize(rows), encoding="utf-8")
    print(f"Wrote {CSV_DIR / 'repeated_eval_metrics.csv'} ({len(rows)} rows)")
    print(f"Wrote {REPORT_DIR / 'repeated_eval_stability.md'}")


if __name__ == "__main__":
    main()
