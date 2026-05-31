#!/usr/bin/env python3
"""Inspect HME missing-mask distribution and reproducibility for MOSI."""

from __future__ import annotations

import csv
import hashlib
import pickle
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


OUTPUT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = OUTPUT_ROOT.parents[1]
CSV_DIR = OUTPUT_ROOT / "csv"
REPORT_DIR = OUTPUT_ROOT / "reports"

sys.path.insert(0, str(PROJECT_ROOT / "HME_MSA"))
from utils import generate_missing_matrix  # noqa: E402


MISSING_RATES = [0.0, 0.1, 0.2]
SEEDS = [111, 1111, 11111]
SPLITS = [("train", 1284), ("dev", 229), ("test", 686)]
COMBO_NAMES = {
    (1, 1, 1): "LVA",
    (1, 0, 0): "only_L",
    (0, 1, 0): "only_A",
    (0, 0, 1): "only_V",
    (1, 1, 0): "L_A",
    (1, 0, 1): "L_V",
    (0, 1, 1): "A_V",
    (0, 0, 0): "zero",
}


DIST_FIELDS = [
    "dataset",
    "seed",
    "split",
    "num_samples",
    "expected_missing_rate",
    "actual_missing_rate",
    "average_available_modalities",
    "LVA",
    "only_L",
    "only_V",
    "only_A",
    "L_V",
    "L_A",
    "V_A",
    "zero_modality",
    "text_shape",
    "audio_shape",
    "vision_shape",
    "label_min",
    "label_max",
    "label_zero_count",
    "mask_hash",
]

REPRO_FIELDS = [
    "dataset",
    "seed",
    "split",
    "expected_missing_rate",
    "same_loader_two_pass_mask_equal",
    "reinit_loader_mask_equal",
    "pass1_hash",
    "pass2_hash",
    "reinit_hash",
    "note",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def hash_mask(mask: np.ndarray) -> str:
    return hashlib.sha256(mask.astype(np.int8).tobytes()).hexdigest()[:16]


def summarize_mask(mask: np.ndarray) -> Dict[str, object]:
    combos = Counter(tuple(int(x) for x in row) for row in mask.tolist())
    available = mask.sum(axis=1)
    total_cells = mask.shape[0] * mask.shape[1]
    out: Dict[str, object] = {
        "actual_missing_rate": float(1.0 - (mask.sum() / total_cells)),
        "average_available_modalities": float(available.mean()),
        "LVA": combos[(1, 1, 1)],
        "only_L": combos[(1, 0, 0)],
        "only_A": combos[(0, 1, 0)],
        "only_V": combos[(0, 0, 1)],
        "L_A": combos[(1, 1, 0)],
        "L_V": combos[(1, 0, 1)],
        "V_A": combos[(0, 1, 1)],
        "zero_modality": combos[(0, 0, 0)],
        "mask_hash": hash_mask(mask),
    }
    return out


def load_data() -> Dict[str, list]:
    with (PROJECT_ROOT / "datasets" / "aligned_mosi.pkl").open("rb") as handle:
        return pickle.load(handle)


def split_metadata(items: list) -> Dict[str, object]:
    labels = np.array([float(item[1]) for item in items], dtype=float)
    words, vision, audio = items[0][0]
    text_shape = f"tokens_len={len(words)}"
    return {
        "text_shape": text_shape,
        "audio_shape": str(audio.shape),
        "vision_shape": str(vision.shape),
        "label_min": float(labels.min()),
        "label_max": float(labels.max()),
        "label_zero_count": int(np.sum(labels == 0)),
    }


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    dist_rows: List[Dict[str, object]] = []
    repro_rows: List[Dict[str, object]] = []

    for seed in SEEDS:
        for mr in MISSING_RATES:
            for split, fallback_n in SPLITS:
                items = data[split]
                n = len(items) if items else fallback_n
                meta = split_metadata(items)

                set_seed(seed)
                mask1 = generate_missing_matrix(n, 3, missing_rate=mr)
                mask2 = generate_missing_matrix(n, 3, missing_rate=mr)
                set_seed(seed)
                mask3 = generate_missing_matrix(n, 3, missing_rate=mr)

                dist: Dict[str, object] = {
                    "dataset": "mosi",
                    "seed": seed,
                    "split": split,
                    "num_samples": n,
                    "expected_missing_rate": mr,
                }
                dist.update(summarize_mask(mask1))
                dist.update(meta)
                dist_rows.append(dist)

                repro_rows.append({
                    "dataset": "mosi",
                    "seed": seed,
                    "split": split,
                    "expected_missing_rate": mr,
                    "same_loader_two_pass_mask_equal": bool(np.array_equal(mask1, mask2)),
                    "reinit_loader_mask_equal": bool(np.array_equal(mask1, mask3)),
                    "pass1_hash": hash_mask(mask1),
                    "pass2_hash": hash_mask(mask2),
                    "reinit_hash": hash_mask(mask3),
                    "note": "Masks are generated by generate_missing_matrix call, not stored in dataloader.",
                })

    write_csv(CSV_DIR / "mask_distribution.csv", DIST_FIELDS, dist_rows)
    write_csv(CSV_DIR / "mask_reproducibility.csv", REPRO_FIELDS, repro_rows)

    lines = [
        "# Mask Distribution Summary",
        "",
        "Masks are dynamically generated by `generate_missing_matrix`; they are not stored in the MOSI dataset pickle.",
        "",
        "| seed | split | MR | actual MR | LVA | only L | only V | only A | L,V | L,A | V,A | zero | hash |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in dist_rows:
        lines.append(
            f"| {row['seed']} | {row['split']} | {row['expected_missing_rate']} | {float(row['actual_missing_rate']):.4f} | {row['LVA']} | {row['only_L']} | {row['only_V']} | {row['only_A']} | {row['L_V']} | {row['L_A']} | {row['V_A']} | {row['zero_modality']} | {row['mask_hash']} |"
        )

    lines.extend([
        "",
        "## Reproducibility",
        "",
        "- `same_loader_two_pass_mask_equal` compares two consecutive `generate_missing_matrix` calls without resetting RNG.",
        "- `reinit_loader_mask_equal` resets Python/NumPy seed before the second construction.",
        "- Consecutive calls are expected to differ for MR>0; reinitialized calls with the same seed are expected to match.",
    ])
    (REPORT_DIR / "mask_distribution_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {CSV_DIR / 'mask_distribution.csv'} ({len(dist_rows)} rows)")
    print(f"Wrote {CSV_DIR / 'mask_reproducibility.csv'} ({len(repro_rows)} rows)")
    print(f"Wrote {REPORT_DIR / 'mask_distribution_summary.md'}")


if __name__ == "__main__":
    main()
