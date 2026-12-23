"""FP16-AMP-capable, step-equalized training CLI for RepWave-Stem ViT-Tiny."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data.datasets import (
    SUPPORTED_DATASETS,
    DefectImageDataset,
    build_dataset,
    build_transforms,
)
from src.data.splits import _budget_key
from src.models import STEM_TYPES, build_model
from src.utils.metrics import compute_metrics

MODEL_CHOICES = ("vit_tiny", "early_conv_vit", "swin_tiny", "convnext_tiny")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def merge_runs(out_dir: str | Path) -> Path:
    """Aggregate <out_dir>/runs/*.json into <out_dir>/runs.csv atomically."""
    out_path = Path(out_dir)
    runs_dir = out_path / "runs"
    csv_path = out_path / "runs.csv"
    rows: List[Dict] = []

    if runs_dir.exists():
        for jf in sorted(runs_dir.glob("*.json")):
            with jf.open("r", encoding="utf-8") as f:
                data = json.load(f)
            row: Dict = {"run_id": data.get("run_id", jf.stem)}
            for k, v in data.get("args", {}).items():
                row[k] = v
            for k, v in data.get("metrics", {}).items():
                row[k] = v
            row["best_step"] = data.get("best_step")
            row["total_steps"] = data.get("total_steps")
            row["train_sec"] = data.get("train_sec")
            row["peak_vram_mb"] = data.get("peak_vram_mb")
            row["num_params"] = data.get("num_params")
            rows.append(row)

    out_path.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.with_suffix(f".csv.tmp.{os.getpid()}")
    if rows:
        fieldnames: List[str] = []
        seen = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
        with tmp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        tmp_csv.write_text("", encoding="utf-8")
    os.replace(tmp_csv, csv_path)
    return csv_path


def _load_split_datasets(
    dataset: str,
    data_dir: str | Path,
    splits_json: str | Path,
    fold: int,
    budget: float,
    img_size: int,
) -> Tuple[Subset, Subset, int, str]:
    with Path(splits_json).open("r", encoding="utf-8") as f:
        meta = json.load(f)

    fold_key = f"fold_{fold}"
    if fold_key not in meta["folds"]:
        raise KeyError(f"Fold '{fold_key}' not found in {splits_json}.")
    fold_data = meta["folds"][fold_key]

    bkey = _budget_key(budget)
    if bkey not in fold_data["budgets"]:
        available = list(fold_data["budgets"].keys())
        raise KeyError(f"Budget '{bkey}' not found in {splits_json} {fold_key}. Available: {available}.")

    train_indices = fold_data["budgets"][bkey]
    val_indices = fold_data["val_indices"]
    num_classes = int(meta["num_classes"])
    classes = meta["classes"]
    split_name = meta.get("split", "all")

    if "samples" in meta and dataset in ("neu_det", "gc10_det"):
        root = Path(data_dir)
        paths = [root / rel for rel in meta["samples"]]
        missing = [p for p in paths[:5] if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Sample path from splits JSON not found under '{root}': {missing[0]}"
            )
        # Reconstruct integer labels from class folder or fallback to discover_image_samples.
        from src.data.datasets import discover_image_samples

        disc_paths, disc_labels, _ = discover_image_samples(root, dataset)
        label_map = {str(p.resolve()): y for p, y in zip(disc_paths, disc_labels)}
        labels = []
        for p in paths:
            rp = str(p.resolve())
            if rp not in label_map:
                raise FileNotFoundError(f"Path '{p}' from splits JSON not matched in dataset scan.")
            labels.append(label_map[rp])
        train_base = DefectImageDataset(
            paths=paths,
            labels=labels,
            classes=classes,
            transform=build_transforms(img_size=img_size, is_train=True),
        )
        val_base = DefectImageDataset(
            paths=paths,
            labels=labels,
            classes=classes,
            transform=build_transforms(img_size=img_size, is_train=False),
        )
    else:
        train_base = build_dataset(
            dataset=dataset,
            data_dir=data_dir,
            img_size=img_size,
            is_train=True,
            split=split_name,
        )
        val_base = build_dataset(
            dataset=dataset,
            data_dir=data_dir,
            img_size=img_size,
            is_train=False,
            split=split_name,
        )

    return Subset(train_base, train_indices), Subset(val_base, val_indices), num_classes, bkey


def _infinite_batches(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def _mixup_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    lam: float,
    perm: torch.Tensor,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    off = label_smoothing / num_classes
    on = 1.0 - label_smoothing + off
    y1 = torch.full((targets.size(0), num_classes), off, device=logits.device, dtype=logits.dtype)
    y1.scatter_(1, targets.unsqueeze(1), on)
    y2 = y1[perm]
    soft_targets = lam * y1 + (1.0 - lam) * y2
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_targets: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        all_targets.append(targets.numpy())
        all_logits.append(logits.float().cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    metrics = compute_metrics(y_true, logits_np)
    return metrics, y_true, logits_np


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(0.10 * total_steps))) if total_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _make_run_id(args: argparse.Namespace, bkey: str) -> str:
    stem_tag = args.stem if args.model == "vit_tiny" else "na"
    return f"{args.dataset}__{args.model}__{stem_tag}__f{args.fold}__b{bkey}__s{args.seed}"


def train_run(args: argparse.Namespace) -> Path:
    _seed_everything(args.seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    train_ds, val_ds, num_classes, bkey = _load_split_datasets(
        dataset=args.dataset,
        data_dir=args.data_dir,
        splits_json=args.splits_json,
        fold=args.fold,
        budget=args.budget,
        img_size=args.img_size,
    )

    drop_last = len(train_ds) >= args.batch_size
    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=False,
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.total_steps if args.total_steps > 0 else args.epochs * steps_per_epoch
    eval_every = args.eval_every if args.eval_every > 0 else (
        max(1, total_steps // 10) if args.total_steps > 0 else steps_per_epoch
    )

    model = build_model(
        model_name=args.model,
        num_classes=num_classes,
        stem_type=args.stem,
        img_size=args.img_size,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = _build_scheduler(optimizer, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    run_id = _make_run_id(args, bkey)
    out_dir = Path(args.out_dir)
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"
    preds_path = run_dir / "preds.npz"
    summary_path = out_dir / "runs" / f"{run_id}.json"

    start_step = 0
    best_macro_f1 = -1.0
    best_step = 0
    best_metrics: Dict[str, float] = {}
    elapsed_prior = 0.0

    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if use_cuda and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_macro_f1 = float(ckpt["best_macro_f1"])
        best_step = int(ckpt["best_step"])
        best_metrics = dict(ckpt.get("best_metrics", {}))
        elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))

    batch_iter = _infinite_batches(train_loader)
    t0 = time.perf_counter()

    for step in range(start_step + 1, total_steps + 1):
        model.train()
        images, targets = next(batch_iter)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        use_mixup = args.mixup > 0.0 and images.size(0) > 1

        with torch.amp.autocast("cuda", enabled=use_cuda):
            if use_mixup:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(images.size(0), device=device)
                mixed = lam * images + (1.0 - lam) * images[perm]
                logits = model(mixed)
                loss = _mixup_loss(logits, targets, num_classes, lam, perm, label_smoothing=0.1)
            else:
                logits = model(images)
                loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % eval_every == 0 or step == total_steps:
            val_metrics, y_true, val_logits = evaluate(model, val_loader, device, use_amp=use_cuda)
            if val_metrics["macro_f1"] >= best_macro_f1:
                best_macro_f1 = val_metrics["macro_f1"]
                best_step = step
                best_metrics = val_metrics
                torch.save(
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "metrics": val_metrics,
                        "args": vars(args),
                    },
                    best_ckpt,
                )
                np.savez(preds_path, y_true=y_true, logits=val_logits)

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "best_macro_f1": best_macro_f1,
                    "best_step": best_step,
                    "best_metrics": best_metrics,
                    "elapsed_sec": elapsed_prior + (time.perf_counter() - t0),
                },
                last_ckpt,
            )

    train_sec = elapsed_prior + (time.perf_counter() - t0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0

    summary = {
        "run_id": run_id,
        "args": vars(args),
        "metrics": best_metrics,
        "best_step": best_step,
        "total_steps": total_steps,
        "train_sec": round(train_sec, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "num_params": int(num_params),
        "best_ckpt": str(best_ckpt),
        "preds_path": str(preds_path),
    }
    _atomic_write_json(summary_path, summary)
    csv_path = merge_runs(out_dir)
    print(
        f"[DONE] {run_id} | steps={total_steps} best_step={best_step} "
        f"acc={best_metrics.get('acc', float('nan')):.4f} "
        f"f1={best_metrics.get('macro_f1', float('nan')):.4f} "
        f"ece={best_metrics.get('ece', float('nan')):.4f} "
        f"sec={train_sec:.2f} csv={csv_path}"
    )
    return summary_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RepWave-Stem ViT-Tiny or baselines.")
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--splits_json", default=None)
    parser.add_argument("--model", choices=MODEL_CHOICES, default="vit_tiny")
    parser.add_argument("--stem", choices=STEM_TYPES, default="repwave")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--total_steps", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge_runs", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.merge_runs and args.dataset is None:
        csv_path = merge_runs(args.out_dir)
        print(f"Merged runs into {csv_path}")
        return
    if not (args.dataset and args.data_dir and args.splits_json):
        raise ValueError("--dataset, --data_dir, and --splits_json are required for training.")
    train_run(args)


if __name__ == "__main__":
    main()
