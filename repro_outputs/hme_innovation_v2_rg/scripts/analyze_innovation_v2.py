#!/usr/bin/env python3
import csv
import math
import platform
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path("/root/rivermind-data/HME")
OUT = ROOT / "repro_outputs" / "hme_innovation_v2_rg"
CSV_DIR = OUT / "csv"
REPORT_DIR = OUT / "reports"
PAPER = {"0.0": (86.4, 86.3), "0.1": (84.9, 84.7), "0.2": (82.9, 82.9)}
METHOD_ORDER = {"baseline": 0, "RG_reweight": 1, "RG_residual": 2, "RG_reweight_soft": 3}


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
    return mean, math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))


def cmd(command):
    try:
        return subprocess.check_output(command, cwd=ROOT, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def fmt_pct(mean, std):
    if math.isnan(mean):
        return ""
    return f"{mean * 100:.2f}+/-{std * 100:.2f}"


def fmt_raw(mean, std):
    if math.isnan(mean):
        return ""
    return f"{mean:.4f}+/-{std:.4f}"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = CSV_DIR / "run_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"Missing {summary_path}; run parse_innovation_v2_logs.py first")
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

    agg_rows = []
    for (method, mr), items in sorted(groups.items(), key=lambda x: (float(x[0][1]), METHOD_ORDER.get(x[0][0], 99))):
        acc_m, acc_s = mean_std([fnum(r["test_acc2_non_zero_by_selected"]) for r in items])
        f1_m, f1_s = mean_std([fnum(r["test_f1_non_zero_by_selected"]) for r in items])
        mae_m, mae_s = mean_std([fnum(r["test_mae_by_selected"]) for r in items])
        corr_m, corr_s = mean_std([fnum(r["test_corr_by_selected"]) for r in items])
        rg_means = [mean_std([fnum(r[f"rg_w_{i}_mean"]) for r in items])[0] for i in range(4)]
        base_acc, base_f1 = baseline.get(mr, (math.nan, math.nan))
        paper_acc, paper_f1 = PAPER.get(mr, (math.nan, math.nan))
        agg_rows.append({
            "method": method, "missing_rate": mr, "n": len(items),
            "acc_mean": acc_m, "acc_std": acc_s, "f1_mean": f1_m, "f1_std": f1_s,
            "mae_mean": mae_m, "mae_std": mae_s, "corr_mean": corr_m, "corr_std": corr_s,
            "acc_improvement_over_baseline": acc_m - base_acc if not math.isnan(base_acc) else math.nan,
            "f1_improvement_over_baseline": f1_m - base_f1 if not math.isnan(base_f1) else math.nan,
            "paper_acc": paper_acc, "paper_f1": paper_f1,
            "gap_acc_to_official": paper_acc - acc_m * 100 if not math.isnan(acc_m) else math.nan,
            "gap_f1_to_official": paper_f1 - f1_m * 100 if not math.isnan(f1_m) else math.nan,
            "rg_w_0_mean": rg_means[0], "rg_w_1_mean": rg_means[1], "rg_w_2_mean": rg_means[2], "rg_w_3_mean": rg_means[3],
        })

    out_csv = CSV_DIR / "aggregate_by_method_mr.csv"
    fieldnames = list(agg_rows[0].keys()) if agg_rows else [
        "method", "missing_rate", "n", "acc_mean", "acc_std", "f1_mean", "f1_std",
        "mae_mean", "mae_std", "corr_mean", "corr_std",
        "acc_improvement_over_baseline", "f1_improvement_over_baseline",
        "paper_acc", "paper_f1", "gap_acc_to_official", "gap_f1_to_official",
        "rg_w_0_mean", "rg_w_1_mean", "rg_w_2_mean", "rg_w_3_mean",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(agg_rows)

    report = REPORT_DIR / "innovation_v2_rg_summary.md"
    lines = []
    lines.append("# Reliability-Gated HME Innovation v2 Summary\n")
    lines.append("## 1. Motivation\n")
    lines.append("Original HME uses uncertainty-aware fusion, but the final four tokens are passed forward without an explicit reliability-conditioned router. v1 MT/MP disturbed training or representations in the sanity subset, so v2 uses a conservative gate before final fusion.\n")
    lines.append("## 2. Method\n")
    lines.append("- The actual source order is `[L, A, V, H]`: language, audio, vision, hyper-modality.\n")
    lines.append("- Reliability Gate context concatenates the availability mask, VIB uncertainty summaries, token L2 norms, and token cosine similarity to the token mean.\n")
    lines.append("- A small MLP outputs four router weights. The final layer is zero-initialized so initial weights are uniform.\n")
    lines.append("- `token_reweight` scales each token by `1 + residual_scale * weight`; `token_residual` adds a weighted context residual to all tokens.\n")
    lines.append("- Loss, optimizer, train missing masks, and original default behavior are unchanged.\n")
    lines.append("## 3. Experiment Protocol\n")
    lines.append("MOSI D192, learning_rate=4e-5, layers=4, hyper_depth=3, latent_layers=4, latent_dim=192, seed=111 for sanity, fixed_eval_mask=1, eval_mask_seed=2026, select_metric=valid_mae.\n")
    lines.append("## 4. Sanity Results\n")
    lines.append("| method | MR | n | ACC/F1 | MAE | Corr | improvement over baseline | gap to official HME | RG weights [L,A,V,H] |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in agg_rows:
        imp_acc = r["acc_improvement_over_baseline"] * 100 if not math.isnan(r["acc_improvement_over_baseline"]) else math.nan
        imp_f1 = r["f1_improvement_over_baseline"] * 100 if not math.isnan(r["f1_improvement_over_baseline"]) else math.nan
        weights = [r[f"rg_w_{i}_mean"] for i in range(4)]
        weight_text = "" if any(math.isnan(w) for w in weights) else "[" + ", ".join(f"{w:.3f}" for w in weights) + "]"
        lines.append(
            f"| {r['method']} | {r['missing_rate']} | {r['n']} | {fmt_pct(r['acc_mean'], r['acc_std'])} / {fmt_pct(r['f1_mean'], r['f1_std'])} | "
            f"{fmt_raw(r['mae_mean'], r['mae_std'])} | {fmt_raw(r['corr_mean'], r['corr_std'])} | {imp_acc:.2f} / {imp_f1:.2f} | "
            f"{r['gap_acc_to_official']:.2f} / {r['gap_f1_to_official']:.2f} | {weight_text} |\n"
        )
    lines.append("## 5. Router Analysis\n")
    if agg_rows:
        rg_rows = [r for r in agg_rows if r["method"] != "baseline"]
        for r in rg_rows:
            weights = [r[f"rg_w_{i}_mean"] for i in range(4)]
            if not any(math.isnan(w) for w in weights):
                lines.append(f"- {r['method']} MR={r['missing_rate']}: mean router weights [L,A,V,H] = [{weights[0]:.3f}, {weights[1]:.3f}, {weights[2]:.3f}, {weights[3]:.3f}].\n")
        lines.append("Weight collapse should be checked if one token receives most mass across MR values.\n")
    else:
        lines.append("No completed RG runs yet.\n")
    lines.append("## 6. Decision\n")
    if agg_rows:
        candidates = [r for r in agg_rows if r["method"] != "baseline" and float(r["missing_rate"]) in (0.1, 0.2)]
        positive = [r for r in candidates if r["acc_improvement_over_baseline"] > 0 or r["f1_improvement_over_baseline"] > 0]
        if positive:
            best = max(positive, key=lambda r: r["f1_improvement_over_baseline"])
            lines.append(f"Best positive missing-setting candidate is `{best['method']}` at MR={best['missing_rate']}. Consider full run only for baseline plus this RG method.\n")
        else:
            lines.append("No RG method improved ACC/F1 on MR=0.1 or MR=0.2 in the available sanity results. Do not run full; move to global memory retrieval or retune RG scale/temperature.\n")
    else:
        lines.append("Run sanity before deciding whether full is worthwhile.\n")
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
    lines.append("Use valid-based selected results for claims. Max-test remains diagnostic only.\n")
    report.write_text("".join(lines))
    print(f"Wrote {out_csv}")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
