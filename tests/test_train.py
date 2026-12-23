"""CPU-only smoke test for src/train.py and src/utils/metrics.py."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from src.data.datasets import discover_image_samples
from src.data.splits import generate_splits, save_splits


def _create_tiny_dataset(root: Path, n_classes: int = 6, per_class: int = 5) -> Path:
    rng = np.random.default_rng(7)
    for c in range(n_classes):
        cls_dir = root / f"class_{c}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"img_{i:02d}.png")
    return root


def test_train_cli_cpu_smoke(tmp_path: Path) -> None:
    data_dir = _create_tiny_dataset(tmp_path / "synth_neu", n_classes=6, per_class=5)
    root = Path(data_dir).resolve()
    paths, labels, classes = discover_image_samples(root, "neu_det")
    rel_paths = [str(p.resolve().relative_to(root)).replace("\\", "/") for p in paths]
    folds = generate_splits(labels, n_splits=5, budgets=(0.10, 0.25, 0.50, 1.00), seed=42)
    splits_json = save_splits(
        tmp_path / "splits_neu_det.json",
        dataset="neu_det",
        data_dir=root,
        labels=labels,
        classes=classes,
        folds=folds,
        samples=rel_paths,
    )

    out_dir = tmp_path / "results"
    cmd = [
        sys.executable,
        "-m",
        "src.train",
        "--dataset",
        "neu_det",
        "--data_dir",
        str(root),
        "--splits_json",
        str(splits_json),
        "--model",
        "vit_tiny",
        "--stem",
        "repwave",
        "--fold",
        "0",
        "--budget",
        "1.0",
        "--total_steps",
        "2",
        "--eval_every",
        "2",
        "--batch_size",
        "4",
        "--mixup",
        "0.2",
        "--seed",
        "42",
        "--num_workers",
        "0",
        "--out_dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    run_id = "neu_det__vit_tiny__repwave__f0__b100__s42"
    run_dir = out_dir / "runs" / run_id
    best_ckpt = run_dir / "best.pt"
    preds_npz = run_dir / "preds.npz"
    summary_json = out_dir / "runs" / f"{run_id}.json"
    runs_csv = out_dir / "runs.csv"

    assert best_ckpt.is_file()
    assert preds_npz.is_file()
    assert summary_json.is_file()
    assert runs_csv.is_file()

    preds = np.load(preds_npz)
    assert "y_true" in preds and "logits" in preds
    assert preds["y_true"].shape == (6,)
    assert preds["logits"].shape == (6, 6)

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    for key in ("acc", "macro_f1", "macro_auroc", "min_class_recall", "ece"):
        assert key in metrics
        assert math.isfinite(metrics[key]), f"{key} is not finite: {metrics[key]}"
    assert math.isfinite(summary["train_sec"])
    assert math.isfinite(summary["peak_vram_mb"])

    with runs_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["run_id"] == run_id
