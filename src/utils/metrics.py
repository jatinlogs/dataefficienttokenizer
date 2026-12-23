"""Classification, calibration, and robustness metrics for evaluation."""

from __future__ import annotations

from typing import Dict, Union

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute 15-bin Expected Calibration Error (ECE)."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(np.sum(mask))
        if count > 0:
            acc_bin = float(np.mean(correct[mask]))
            conf_bin = float(np.mean(conf[mask]))
            ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_metrics(
    y_true: ArrayLike,
    logits: ArrayLike,
    n_bins: int = 15,
) -> Dict[str, float]:
    """Return acc, macro_f1, macro_auroc (OvR), min_class_recall, and 15-bin ece."""
    yt = _to_numpy(y_true).astype(np.int64).reshape(-1)
    lg = _to_numpy(logits).astype(np.float64)
    if lg.ndim != 2 or lg.shape[0] != yt.shape[0]:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, logits={lg.shape}.")

    probs = _softmax(lg)
    preds = np.argmax(probs, axis=1)
    num_classes = lg.shape[1]

    acc = float(accuracy_score(yt, preds))
    macro_f1 = float(f1_score(yt, preds, average="macro", zero_division=0))

    present = np.unique(yt)
    recalls = recall_score(yt, preds, labels=present, average=None, zero_division=0)
    min_class_recall = float(np.min(recalls)) if len(recalls) > 0 else float("nan")

    # OvR macro-AUROC requires every class to appear in y_true (and >= 2 classes).
    macro_auroc = float("nan")
    if len(present) >= 2 and len(present) == num_classes:
        try:
            if num_classes == 2:
                macro_auroc = float(roc_auc_score(yt, probs[:, 1]))
            else:
                macro_auroc = float(
                    roc_auc_score(yt, probs, multi_class="ovr", average="macro", labels=np.arange(num_classes))
                )
        except ValueError:
            macro_auroc = float("nan")

    ece = _expected_calibration_error(probs, yt, n_bins=n_bins)
    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "macro_auroc": macro_auroc,
        "min_class_recall": min_class_recall,
        "ece": ece,
    }
