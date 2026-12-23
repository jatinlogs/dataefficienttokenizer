"""Publication-grade 300-DPI plots and Token-Grid Grad-CAM visualization."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.datasets import IMAGENET_MEAN, IMAGENET_STD


def _series_label(model: str, stem: str) -> str:
    if str(model).lower() == "vit_tiny":
        return f"ViT-Ti ({stem})"
    return str(model)


def plot_label_efficiency(
    summary_csv: str | Path,
    out_path: str | Path = "results/figures/label_efficiency.png",
    dataset: Optional[str] = None,
) -> Path:
    """Plot Macro-F1 and Accuracy vs. 10/25/50/100% label budgets with ± std error bars."""
    df = pd.read_csv(summary_csv)
    if dataset is not None:
        df = df[df["dataset"] == dataset]
    elif df["dataset"].nunique() > 1:
        dataset = str(sorted(df["dataset"].unique())[0])
        df = df[df["dataset"] == dataset]
    else:
        dataset = str(df["dataset"].iloc[0])

    df = df.copy()
    df["budget_pct"] = (df["budget"].astype(float) * 100.0).round().astype(int)
    df["label"] = [
        _series_label(m, s) for m, s in zip(df["model"].astype(str), df["stem"].astype(str))
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300, sharex=True)
    panels = [("macro_f1", "Macro-F1"), ("acc", "Top-1 Accuracy")]

    for ax, (metric, title) in zip(axes, panels):
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        for label, grp in df.groupby("label", sort=True):
            g = grp.sort_values("budget_pct")
            x = g["budget_pct"].to_numpy()
            y = g[mean_col].to_numpy(dtype=np.float64)
            e = g[std_col].fillna(0.0).to_numpy(dtype=np.float64)
            ax.errorbar(x, y, yerr=e, marker="o", linewidth=2.0, capsize=3.5, label=label)
        ax.set_title(f"{dataset.upper()} — {title}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Label Budget (%)", fontsize=10)
        ax.set_ylabel(title, fontsize=10)
        ax.set_xticks([10, 25, 50, 100])
        ax.grid(True, linestyle="--", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, max(1, len(labels))), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    preds_npz: str | Path,
    class_names: Sequence[str],
    out_path: str | Path = "results/figures/confusion_matrix.png",
) -> Path:
    """Plot a row-normalized confusion matrix from preds.npz (y_true, logits)."""
    data = np.load(preds_npz)
    y_true = np.asarray(data["y_true"], dtype=np.int64)
    logits = np.asarray(data["logits"], dtype=np.float64)
    y_pred = np.argmax(logits, axis=1)

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(5.5, 0.85 * n), max(4.8, 0.78 * n)), dpi=300)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title("Normalized Confusion Matrix", fontsize=11, fontweight="bold")

    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val * 100:.1f}%", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _denormalize(img_t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, device=img_t.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img_t.device).view(3, 1, 1)
    img = (img_t * std + mean).clamp(0.0, 1.0)
    return img.detach().cpu().permute(1, 2, 0).numpy()


def _token_grid_gradcam(model: nn.Module, img_batch: torch.Tensor) -> tuple[np.ndarray, int]:
    """Compute Token-Grid Grad-CAM for a single (1, 3, H, W) image from last Transformer block."""
    if not hasattr(model, "blocks") or len(model.blocks) == 0:
        raise ValueError("Model must expose a non-empty `.blocks` sequence for Token-Grid Grad-CAM.")

    store: dict[str, torch.Tensor] = {}

    def fwd_hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        out.retain_grad()
        store["acts"] = out

    target_block = model.blocks[-1]
    handle = target_block.register_forward_hook(fwd_hook)
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        x = img_batch.clone().detach().requires_grad_(True)
        logits = model(x)
        pred = int(logits.argmax(dim=1).item())
        score = logits[0, pred]
        score.backward()

        acts = store["acts"][0]  # (N, D)
        grads = store["acts"].grad[0]  # (N, D)
        n_tokens = acts.shape[0]
        grid = int(round(math.sqrt(n_tokens)))
        if grid * grid == n_tokens - 1:
            acts = acts[1:]
            grads = grads[1:]
            grid = int(round(math.sqrt(acts.shape[0])))
        if grid * grid != acts.shape[0]:
            raise ValueError(f"Cannot reshape {n_tokens} tokens into a square spatial grid.")

        weights = grads.mean(dim=0, keepdim=True)  # (1, D)
        cam = F.relu((acts * weights).sum(dim=-1))  # (N,)
        cam = cam.view(1, 1, grid, grid)
        cam = F.interpolate(cam, size=img_batch.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max > c_min:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, pred
    finally:
        handle.remove()


def generate_gradcam_grid(
    model_a: nn.Module,
    model_b: nn.Module,
    images: torch.Tensor,
    out_path: str | Path = "results/figures/gradcam_grid.png",
    title_a: str = "Vanilla ViT-Ti",
    title_b: str = "RepWave-ViT-Ti",
) -> Path:
    """Save side-by-side Token-Grid Grad-CAM comparing model_a vs model_b."""
    if images.ndim != 4 or images.size(0) == 0:
        raise ValueError(f"images must have shape (B, 3, H, W), got {tuple(images.shape)}.")

    device = next(model_a.parameters()).device
    b_device = next(model_b.parameters()).device
    n_imgs = images.size(0)
    fig, axes = plt.subplots(n_imgs, 3, figsize=(9.0, 3.0 * n_imgs), dpi=300, squeeze=False)

    for i in range(n_imgs):
        img_single = images[i : i + 1]
        base_rgb = _denormalize(images[i].to(device))
        cam_a, pred_a = _token_grid_gradcam(model_a, img_single.to(device))
        cam_b, pred_b = _token_grid_gradcam(model_b, img_single.to(b_device))

        axes[i, 0].imshow(base_rgb)
        axes[i, 0].set_title("Input" if i == 0 else "", fontsize=10, fontweight="bold")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(base_rgb)
        axes[i, 1].imshow(cam_a, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[i, 1].set_title(f"{title_a} (pred={pred_a})" if i == 0 else f"pred={pred_a}", fontsize=9.5, fontweight="bold" if i == 0 else "normal")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(base_rgb)
        axes[i, 2].imshow(cam_b, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[i, 2].set_title(f"{title_b} (pred={pred_b})" if i == 0 else f"pred={pred_b}", fontsize=9.5, fontweight="bold" if i == 0 else "normal")
        axes[i, 2].axis("off")

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
