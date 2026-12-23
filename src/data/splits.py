"""Deterministic 5-fold stratified CV with strictly nested label budgets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .datasets import SUPPORTED_DATASETS, extract_metadata

DEFAULT_BUDGETS = (0.10, 0.25, 0.50, 1.00)


def _budget_key(budget: float) -> str:
    pct = budget * 100.0
    return str(int(round(pct))) if abs(pct - round(pct)) < 1e-6 else f"{pct:.2f}"


def generate_splits(
    labels: Sequence[int],
    n_splits: int = 5,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Generate deterministic stratified folds with strictly nested per-class budgets.

    Each train fold's class indices are shuffled once with a fold-seeded RNG.
    Budgets take monotonically growing prefixes of each class, guaranteeing:
      budget_i ⊆ budget_j for i < j, and budget_100 == train_indices.
    """
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("labels must be a non-empty 1D sequence.")

    sorted_budgets = sorted(float(b) for b in budgets)
    if any(b <= 0.0 or b > 1.0 for b in sorted_budgets):
        raise ValueError(f"All budgets must be in (0, 1], got {sorted_budgets}.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: Dict[str, Dict] = {}

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        train_sorted = sorted(int(i) for i in train_idx)
        val_sorted = sorted(int(i) for i in val_idx)

        by_class: Dict[int, List[int]] = defaultdict(list)
        for i in train_sorted:
            by_class[int(y[i])].append(i)

        rng = np.random.default_rng(seed + fold_idx * 1000)
        shuffled_by_class: Dict[int, List[int]] = {}
        for cls_id in sorted(by_class):
            arr = np.asarray(by_class[cls_id], dtype=np.int64)
            rng.shuffle(arr)
            shuffled_by_class[cls_id] = arr.tolist()

        budget_map: Dict[str, List[int]] = {}
        prev_counts: Dict[int, int] = {cls_id: 0 for cls_id in shuffled_by_class}

        for b in sorted_budgets:
            selected: List[int] = []
            for cls_id in sorted(shuffled_by_class):
                cls_indices = shuffled_by_class[cls_id]
                n_cls = len(cls_indices)
                if b >= 1.0 - 1e-12:
                    k = n_cls
                else:
                    k = max(1, int(round(n_cls * b)))
                    k = min(n_cls, max(prev_counts[cls_id], k))
                prev_counts[cls_id] = k
                selected.extend(cls_indices[:k])
            budget_map[_budget_key(b)] = sorted(selected)

        folds[f"fold_{fold_idx}"] = {
            "train_indices": train_sorted,
            "val_indices": val_sorted,
            "budgets": budget_map,
        }

    return folds


def save_splits(
    output_path: str | Path,
    dataset: str,
    data_dir: str | Path,
    labels: Sequence[int],
    classes: Sequence[str],
    folds: Dict[str, Dict],
    n_splits: int = 5,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    seed: int = 42,
    split: str = "all",
    samples: Optional[Sequence[str]] = None,
) -> Path:
    """Serialize split metadata and fold indices to JSON."""
    payload = {
        "dataset": dataset,
        "data_dir": str(data_dir),
        "split": split,
        "num_samples": len(labels),
        "num_classes": len(classes),
        "classes": list(classes),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "budgets": [float(b) for b in sorted(budgets)],
        "folds": folds,
    }
    if samples is not None:
        payload["samples"] = list(samples)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 5-fold stratified CV + nested label budget splits."
    )
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--data_dir", required=True, help="Root directory of dataset.")
    parser.add_argument("--output", default=None, help="Default: configs/splits_<dataset>.json")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=float, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument(
        "--split",
        default=None,
        choices=("all", "train", "val", "test"),
        help="Default: 'all' for NEU-DET/GC10-DET, 'train' for DermaMNIST/CIFAR-100.",
    )
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    default_split = "all" if args.dataset in ("neu_det", "gc10_det") else "train"
    split = args.split or default_split
    output = args.output or f"configs/splits_{args.dataset}.json"

    labels, classes, rel_paths = extract_metadata(
        dataset=args.dataset,
        data_dir=args.data_dir,
        split=split,
        download=args.download,
    )
    folds = generate_splits(
        labels=labels,
        n_splits=args.n_splits,
        budgets=args.budgets,
        seed=args.seed,
    )
    out_path = save_splits(
        output_path=output,
        dataset=args.dataset,
        data_dir=args.data_dir,
        labels=labels,
        classes=classes,
        folds=folds,
        n_splits=args.n_splits,
        budgets=args.budgets,
        seed=args.seed,
        split=split,
        samples=rel_paths,
    )
    f0 = folds["fold_0"]
    counts = {k: len(v) for k, v in f0["budgets"].items()}
    print(
        f"Saved {out_path} | dataset={args.dataset} samples={len(labels)} "
        f"classes={len(classes)} folds={args.n_splits} fold0_budgets={counts}"
    )


if __name__ == "__main__":
    main()
