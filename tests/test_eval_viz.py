"""CPU-safe unit tests for src/evaluate.py and src/visualize.py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluate import evaluate_runs
from src.models import build_model
from src.visualize import (
    generate_gradcam_grid,
    plot_confusion_matrix,
    plot_label_efficiency,
)


def _make_synth_runs_csv(path: Path) -> Path:
    rng = np.random.default_rng(42)
    rows = []
    configs = [
        ("vit_tiny", "repwave", 0.08),
        ("vit_tiny", "linear", 0.0),
        ("early_conv_vit", "repwave", 0.03),  # intentionally test stem normalization
    ]
    for budget in (0.1, 0.25, 0.5, 1.0):
        base = 0.55 + 0.30 * budget
        for model, stem, boost in configs:
            for fold in range(5):
                noise = float(rng.normal(0.0, 0.01))
                acc = float(np.clip(base + boost + noise, 0.0, 1.0))
                rows.append(
                    {
                        "run_id": f"neu_det__{model}__{stem}__f{fold}__b{int(budget*100)}",
                        "dataset": "neu_det",
                        "budget": budget,
                        "model": model,
                        "stem": stem,
                        "fold": fold,
                        "acc": acc,
                        "macro_f1": acc - 0.01,
                        "macro_auroc": min(0.999, acc + 0.04),
                        "min_class_recall": max(0.0, acc - 0.05),
                        "ece": max(0.01, 0.12 - 0.06 * budget),
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_evaluate_missing_csv_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        evaluate_runs(tmp_path / "missing_runs.csv", tmp_path / "out")


def test_evaluate_and_visualize_outputs(tmp_path: Path) -> None:
    runs_csv = _make_synth_runs_csv(tmp_path / "runs.csv")
    out_dir = tmp_path / "eval_out"
    summary_path, paired_path = evaluate_runs(runs_csv, out_dir)

    assert summary_path.is_file()
    assert paired_path.is_file()

    summary = pd.read_csv(summary_path)
    paired = pd.read_csv(paired_path)
    assert len(summary) == 4 * 3  # 4 budgets x 3 configs
    assert len(paired) == 4 * 2 * 5  # 4 budgets x 2 baselines x 5 metrics
    assert summary["macro_f1_mean"].notna().all()
    assert all(math.isfinite(x) for x in paired["mean_diff"])
    assert all(math.isfinite(x) for x in paired["ci95_low"])
    assert all(math.isfinite(x) for x in paired["t_pvalue"])

    # (a) Label efficiency plot
    eff_png = plot_label_efficiency(summary_path, tmp_path / "figures" / "label_efficiency.png")
    assert eff_png.is_file() and eff_png.stat().st_size > 1000

    # (b) Confusion matrix plot
    rng = np.random.default_rng(7)
    y_true = np.repeat(np.arange(6), 5)
    logits = rng.normal(0.0, 1.0, size=(30, 6))
    for i, y in enumerate(y_true):
        logits[i, y] += 2.0
    preds_npz = tmp_path / "preds.npz"
    np.savez(preds_npz, y_true=y_true, logits=logits)
    class_names = ["Cr", "In", "Pa", "PS", "RS", "Sc"]
    cm_png = plot_confusion_matrix(preds_npz, class_names, tmp_path / "figures" / "cm.png")
    assert cm_png.is_file() and cm_png.stat().st_size > 1000

    # (c) Token-Grid Grad-CAM grid
    model_a = build_model("vit_tiny", num_classes=6, stem_type="linear")
    model_b = build_model("vit_tiny", num_classes=6, stem_type="repwave")
    images = torch.randn(2, 3, 224, 224)
    cam_png = generate_gradcam_grid(
        model_a,
        model_b,
        images,
        tmp_path / "figures" / "gradcam.png",
    )
    assert cam_png.is_file() and cam_png.stat().st_size > 1000
