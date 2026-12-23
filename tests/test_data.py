"""CPU-safe unit tests for dataset loading and stratified nested CV splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from torch.utils.data import DataLoader

from src.data.datasets import build_dataset, discover_image_samples
from src.data.splits import generate_splits, save_splits


def _create_synthetic_imagefolder(root: Path, n_classes: int = 6, per_class: int = 10) -> Path:
    rng = np.random.default_rng(0)
    for c in range(n_classes):
        cls_dir = root / f"class_{c}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            if i % 2 == 0:
                arr = rng.integers(0, 256, size=(200, 200), dtype=np.uint8)
                img = Image.fromarray(arr, mode="L")
            else:
                arr = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
                img = Image.fromarray(arr, mode="RGB")
            img.save(cls_dir / f"img_{i:02d}.bmp")
    return root


def _create_synthetic_flat_neu(root: Path, per_class: int = 4) -> Path:
    prefixes = ("Cr", "In", "Pa", "PS", "RS", "Sc")
    images_dir = root / "IMAGES"
    images_dir.mkdir(parents=True, exist_ok=True)
    for p in prefixes:
        for i in range(per_class):
            arr = np.full((128, 128), 100 + i * 10, dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(images_dir / f"{p}_{i + 1}.bmp")
    return root


def test_cv_no_overlap_and_strict_nesting(tmp_path: Path) -> None:
    data_dir = _create_synthetic_imagefolder(tmp_path / "neu_synth", n_classes=6, per_class=10)
    paths, labels, classes = discover_image_samples(data_dir, "neu_det")
    assert len(paths) == 60
    assert len(classes) == 6

    folds = generate_splits(labels, n_splits=5, budgets=(0.10, 0.25, 0.50, 1.00), seed=42)
    assert len(folds) == 5

    all_indices = set(range(60))
    val_union = set()
    for fold_name, fold in folds.items():
        train_set = set(fold["train_indices"])
        val_set = set(fold["val_indices"])
        assert train_set.isdisjoint(val_set), f"Overlap in {fold_name}"
        assert train_set | val_set == all_indices
        val_union |= val_set

        b10 = set(fold["budgets"]["10"])
        b25 = set(fold["budgets"]["25"])
        b50 = set(fold["budgets"]["50"])
        b100 = set(fold["budgets"]["100"])

        assert b10.issubset(b25), f"10% not inside 25% in {fold_name}"
        assert b25.issubset(b50), f"25% not inside 50% in {fold_name}"
        assert b50.issubset(b100), f"50% not inside 100% in {fold_name}"
        assert b100 == train_set, f"100% != train fold in {fold_name}"

        # Every class must appear in every budget
        for key in ("10", "25", "50", "100"):
            present = {labels[i] for i in fold["budgets"][key]}
            assert present == set(range(6)), f"Missing class in {fold_name} budget {key}"

    assert val_union == all_indices

    # Determinism & JSON save round-trip
    folds_repeat = generate_splits(labels, n_splits=5, budgets=(0.10, 0.25, 0.50, 1.00), seed=42)
    assert folds == folds_repeat

    out_json = save_splits(
        tmp_path / "splits_neu_det.json",
        dataset="neu_det",
        data_dir=data_dir,
        labels=labels,
        classes=classes,
        folds=folds,
    )
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["num_samples"] == 60
    assert loaded["num_classes"] == 6


def test_batch_tensor_shape_train_and_eval(tmp_path: Path) -> None:
    data_dir = _create_synthetic_imagefolder(tmp_path / "neu_synth", n_classes=6, per_class=10)
    for is_train in (True, False):
        ds = build_dataset("neu_det", data_dir=data_dir, img_size=224, is_train=is_train)
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        images, targets = next(iter(loader))
        assert tuple(images.shape) == (8, 3, 224, 224)
        assert tuple(targets.shape) == (8,)


def test_flat_prefix_layout_detection(tmp_path: Path) -> None:
    data_dir = _create_synthetic_flat_neu(tmp_path / "neu_flat", per_class=4)
    paths, labels, classes = discover_image_samples(data_dir, "neu_det")
    assert len(paths) == 24
    assert len(classes) == 6
    assert set(labels) == set(range(6))


def test_missing_dataset_raises_explicit_error(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="neu_det"):
        build_dataset("neu_det", data_dir=missing_dir)
