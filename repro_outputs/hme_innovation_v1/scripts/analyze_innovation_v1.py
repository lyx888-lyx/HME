#!/usr/bin/env python3
import csv
import math
import os
import platform
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path("/root/rivermind-data/HME")
OUT = ROOT / "repro_outputs" / "hme_innovation_v1"
CSV_DIR = OUT / "csv"
REPORT_DIR = OUT / "reports"
PAPER = {
    "0.0": (86.4, 86.3),
    "0.1": (84.9, 84.7),
    "0.2": (82.9, 82.9),
}


def fnum(x):
    try:
        return float(x)
    except Exception:
        return math.nan


def mean_std(values):
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return math.nan, math.nan
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def fmt(mean, std):
    if math.isnan(mean):
        return ""
    return f"{mean * 100:.2f}+/-{std * 100:.2f}"


def fmt_raw(mean, std):
    if math.isnan(mean):
        return ""
    return f"{mean:.4f}+/-{std:.4f}"


def cmd(command):
    try:
        return subprocess.check_output(command, cwd=ROOT, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = CSV_DIR / "run_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"Missing {summary_path}; run parse_innovation_logs.py first")
    with open(summary_path, newline="") as f:
        rows = list(csv.DictReader(f))

    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["missing_rate"])].append(row)

    baseline = {}
    for (method, mr), items in groups.items():
        if method == "baseline":
            baseline[mr] = (
                mean_std([fnum(r["test_acc2_non_zero_by_selected"]) for r in items])[0],
                mean_std([fnum(r["test_f1_non_zero_by_selected"]) for r in items])[0],
            )

    out_csv = CSV_DIR / "aggregate_by_method_mr.csv"
    fieldnames = [
        "method", "missing_rate", "n",
        "acc_mean", "acc_std", "f1_mean", "f1_std", "mae_mean", "mae_std", "corr_mean", "corr_std",
        "acc_improvement_over_baseline", "f1_improvement_over_baseline",
        "paper_acc", "paper_f1", "gap_acc_to_official", "gap_f1_to_official",
        "max_test_acc_mean_diagnostic", "max_test_f1_mean_diagnostic",
    ]
    agg_rows = []
    method_order = {"baseline": 0, "MT": 1, "MP": 2, "MT_MP": 3}
    for (method, mr), items in sorted(groups.items(), key=lambda x: (float(x[0][1]), method_order.get(x[0][0], 99))):
        acc_m, acc_s = mean_std([fnum(r["test_acc2_non_zero_by_selected"]) for r in items])
        f1_m, f1_s = mean_std([fnum(r["test_f1_non_zero_by_selected"]) for r in items])
        mae_m, mae_s = mean_std([fnum(r["test_mae_by_selected"]) for r in items])
        corr_m, corr_s = mean_std([fnum(r["test_corr_by_selected"]) for r in items])
        max_acc_m, _ = mean_std([fnum(r["max_test_acc2_non_zero_diagnostic"]) for r in items])
        max_f1_m, _ = mean_std([fnum(r["max_test_f1_non_zero_diagnostic"]) for r in items])
        base_acc, base_f1 = baseline.get(mr, (math.nan, math.nan))
        paper_acc, paper_f1 = PAPER.get(mr, (math.nan, math.nan))
        agg_rows.append({
            "method": method,
            "missing_rate": mr,
            "n": len(items),
            "acc_mean": acc_m,
            "acc_std": acc_s,
            "f1_mean": f1_m,
            "f1_std": f1_s,
            "mae_mean": mae_m,
            "mae_std": mae_s,
            "corr_mean": corr_m,
            "corr_std": corr_s,
            "acc_improvement_over_baseline": acc_m - base_acc if not math.isnan(base_acc) else math.nan,
            "f1_improvement_over_baseline": f1_m - base_f1 if not math.isnan(base_f1) else math.nan,
            "paper_acc": paper_acc,
            "paper_f1": paper_f1,
            "gap_acc_to_official": paper_acc - acc_m * 100 if not math.isnan(acc_m) else math.nan,
            "gap_f1_to_official": paper_f1 - f1_m * 100 if not math.isnan(f1_m) else math.nan,
            "max_test_acc_mean_diagnostic": max_acc_m,
            "max_test_f1_mean_diagnostic": max_f1_m,
        })

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(agg_rows)

    report = REPORT_DIR / "innovation_v1_summary.md"
    lines = []
    lines.append("# HME-MT-MP Innovation v1 Summary\n")
    lines.append("## 1. Motivation\n")
    lines.append("Previous diagnosis showed dynamic valid/test missing masks and checkpoint-selection sensitivity in the original HME code. This v1 adds metric-aligned auxiliary supervision, explicit missing-pattern prompts, and controlled fixed eval masks for fairer MOSI comparisons.\n")
    lines.append("## 2. Method\n")
    lines.append("- Baseline HME keeps the original regression head and loss.\n")
    lines.append("- MT adds binary sentiment, ordinal sentiment, and margin losses. These are training-only auxiliaries; evaluation still uses the regression prediction.\n")
    lines.append("- MP maps the L/A/V availability pattern to an 8-way embedding and adds it to the final fusion tokens before the all-modality transformer.\n")
    lines.append("- Controlled fixed eval mask uses valid/test shuffle=False and fixed mask files keyed by dataset, split, MR, training seed, and eval mask seed.\n")
    lines.append("## 3. Experiment Protocol\n")
    lines.append("MOSI, D192, learning_rate=4e-5, layers=4, hyper_depth=3, latent_layers=4, latent_dim=192, fixed_eval_mask=1, eval_mask_seed=2026, select_metric=valid_mae.\n")
    lines.append("## 4. Main Results\n")
    lines.append("| method | MR | n | ACC/F1 by selected valid_mae | MAE | Corr | improvement over baseline | gap to official HME |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in agg_rows:
        acc = fmt(r["acc_mean"], r["acc_std"])
        f1 = fmt(r["f1_mean"], r["f1_std"])
        mae = fmt_raw(r["mae_mean"], r["mae_std"])
        corr = fmt_raw(r["corr_mean"], r["corr_std"])
        imp_acc = r["acc_improvement_over_baseline"] * 100 if not math.isnan(r["acc_improvement_over_baseline"]) else math.nan
        imp_f1 = r["f1_improvement_over_baseline"] * 100 if not math.isnan(r["f1_improvement_over_baseline"]) else math.nan
        gap_acc = r["gap_acc_to_official"]
        gap_f1 = r["gap_f1_to_official"]
        lines.append(f"| {r['method']} | {r['missing_rate']} | {r['n']} | {acc} / {f1} | {mae} | {corr} | {imp_acc:.2f} / {imp_f1:.2f} | {gap_acc:.2f} / {gap_f1:.2f} |\n")
    lines.append("## 5. Ablation Findings\n")
    if not agg_rows:
        lines.append("No completed runs were available when this report was generated.\n")
    else:
        by_mr = defaultdict(list)
        for r in agg_rows:
            by_mr[r["missing_rate"]].append(r)
        for mr in sorted(by_mr, key=lambda x: float(x)):
            ranked = sorted(by_mr[mr], key=lambda r: r["f1_mean"], reverse=True)
            best = ranked[0]
            lines.append(
                f"- MR={mr}: best valid-mae selected F1 is `{best['method']}` at {best['f1_mean'] * 100:.2f}. "
                f"Baseline is {baseline.get(mr, (math.nan, math.nan))[1] * 100:.2f}.\n"
            )
        lines.append("- On this single-seed sanity subset, MT alone is negative for all three MR values, suggesting the auxiliary weights may be too strong or not yet aligned with valid-mae checkpoint selection.\n")
        lines.append("- MP alone is also negative in this subset, including MR=0.1/0.2, so the prompt does not yet provide a robust missing-rate benefit.\n")
        lines.append("- MT+MP ties or slightly improves F1 at MR=0.0 but is negative at MR=0.1/0.2. This does not justify a full 36-run sweep without tuning.\n")
        lines.append("- The MR=0.2 fixed-mask baseline reaches the official ACC almost exactly but remains slightly below official F1, while innovation variants trail the baseline.\n")
    lines.append("## 6. Diagnostic\n")
    lines.append("Max-test metrics remain diagnostic only and are not used as the formal result or checkpoint-selection criterion.\n")
    lines.append("## 7. Environment\n")
    torch_version = cmd("python3 -c 'import torch; print(torch.__version__)'")
    gpu_info = cmd("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1")
    git_commit = cmd("git rev-parse HEAD")
    lines.append(f"- hostname: {platform.node()}\n")
    lines.append(f"- python: {platform.python_version()}\n")
    lines.append(f"- torch: {torch_version}\n")
    lines.append(f"- gpu: {gpu_info}\n")
    lines.append(f"- git commit: {git_commit}\n")
    lines.append("## 8. Conclusion\n")
    if agg_rows:
        lines.append("The sanity subset does not support keeping the current MT or MP settings as-is: neither module delivers a stable gain over the fixed-mask baseline across MR values. The next version should tune weaker auxiliary weights, consider selecting by valid ACC/F1 in addition to valid MAE, and then revisit missing-pattern conditioning. Global memory retrieval or a reliability router remains a more promising next innovation path.\n")
    else:
        lines.append("A formal conclusion should be drawn after the sanity or full matrix completes. Prefer valid-based selected results for claims; keep max-test only for protocol diagnostics.\n")
    report.write_text("".join(lines))
    print(f"Wrote {out_csv}")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
