#!/usr/bin/env python3
import csv
import os
import re
from pathlib import Path


ROOT = Path("/root/rivermind-data/HME")
OUT = ROOT / "repro_outputs" / "hme_innovation_v2_rg"
CSV_DIR = OUT / "csv"
LOG_DIR = OUT / "logs"
KNOWN_METHODS = {"baseline", "RG_reweight", "RG_residual", "RG_reweight_soft"}


def to_float(value):
    try:
        return float(value)
    except Exception:
        return None


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def infer_ids(path):
    m = re.match(r"epoch_metrics_(?P<method>.+)_mr(?P<mr>[0-9.]+)_seed(?P<seed>[0-9]+)(?:_.*)?\.csv$", Path(path).name)
    if not m:
        return None
    return m.group("method"), m.group("mr"), m.group("seed")


def find_log(method, mr, seed):
    matches = sorted(LOG_DIR.glob(f"mosi_v2_{method}_mr{mr}_seed{seed}*.log"))
    return str(matches[-1]) if matches else ""


def pick(rows, key, mode):
    valid = [(i, to_float(row.get(key, ""))) for i, row in enumerate(rows)]
    valid = [(i, v) for i, v in valid if v is not None]
    if not valid:
        return None
    index, _ = min(valid, key=lambda x: x[1]) if mode == "min" else max(valid, key=lambda x: x[1])
    return rows[index]


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    candidates = {}
    for metrics_path in sorted(CSV_DIR.glob("epoch_metrics_*_mr*_seed*.csv")):
        ids = infer_ids(metrics_path)
        if not ids:
            continue
        method, mr, seed = ids
        if method not in KNOWN_METHODS:
            continue
        rows = read_rows(metrics_path)
        key = (method, mr, seed)
        previous = candidates.get(key)
        if previous is None or len(rows) > len(previous[1]) or (
            len(rows) == len(previous[1]) and os.path.getmtime(metrics_path) > os.path.getmtime(previous[0])
        ):
            candidates[key] = (metrics_path, rows)

    fieldnames = [
        "method", "missing_rate", "seed", "status", "final_epoch", "selected_metric",
        "epoch_by_selected_metric", "test_acc2_non_zero_by_selected", "test_f1_non_zero_by_selected",
        "test_mae_by_selected", "test_corr_by_selected",
        "max_test_acc2_non_zero_diagnostic", "max_test_f1_non_zero_diagnostic", "epoch_by_max_test_acc2",
        "rg_w_0_mean", "rg_w_1_mean", "rg_w_2_mean", "rg_w_3_mean",
        "log_path", "epoch_metrics_path",
    ]
    summaries = []
    for (method, mr, seed), (metrics_path, rows) in sorted(candidates.items(), key=lambda x: (x[0][0], float(x[0][1]), int(x[0][2]))):
        status = "ok" if rows else "empty"
        selected_rows = [r for r in rows if str(r.get("is_best_by_selected_metric", "")).strip() in ("1", "True", "true")]
        selected = selected_rows[-1] if selected_rows else (pick(rows, "valid_mae", "min") if rows else None)
        max_acc_row = pick(rows, "test_acc2_non_zero", "max") if rows else None
        max_f1_row = pick(rows, "test_f_score_non_zero", "max") if rows else None
        summaries.append({
            "method": method,
            "missing_rate": mr,
            "seed": seed,
            "status": status,
            "final_epoch": rows[-1].get("epoch", "") if rows else "",
            "selected_metric": "valid_mae",
            "epoch_by_selected_metric": selected.get("epoch", "") if selected else "",
            "test_acc2_non_zero_by_selected": selected.get("test_acc2_non_zero", "") if selected else "",
            "test_f1_non_zero_by_selected": selected.get("test_f_score_non_zero", "") if selected else "",
            "test_mae_by_selected": selected.get("test_mae", "") if selected else "",
            "test_corr_by_selected": selected.get("test_corr", "") if selected else "",
            "max_test_acc2_non_zero_diagnostic": max_acc_row.get("test_acc2_non_zero", "") if max_acc_row else "",
            "max_test_f1_non_zero_diagnostic": max_f1_row.get("test_f_score_non_zero", "") if max_f1_row else "",
            "epoch_by_max_test_acc2": max_acc_row.get("epoch", "") if max_acc_row else "",
            "rg_w_0_mean": selected.get("rg_w_0", "") if selected else "",
            "rg_w_1_mean": selected.get("rg_w_1", "") if selected else "",
            "rg_w_2_mean": selected.get("rg_w_2", "") if selected else "",
            "rg_w_3_mean": selected.get("rg_w_3", "") if selected else "",
            "log_path": find_log(method, mr, seed),
            "epoch_metrics_path": str(metrics_path),
        })

    out_path = CSV_DIR / "run_summary.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Wrote {out_path} ({len(summaries)} runs)")


if __name__ == "__main__":
    main()
