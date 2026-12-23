"""Edge efficiency profiler: params, GFLOPs, peak VRAM, and single-image latency."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from thop import profile as thop_profile
import torch

from src.models import build_model, deploy_model


def _profile_one(
    label: str,
    model_name: str,
    stem_type: str,
    deploy: bool,
    num_classes: int,
    device: torch.device,
    warmup: int,
    iters: int,
) -> Dict:
    model = build_model(model_name, num_classes=num_classes, stem_type=stem_type, img_size=224)
    model.eval()
    if deploy:
        deploy_model(model)

    num_params = int(sum(p.numel() for p in model.parameters()))

    # Compute MACs/FLOPs on a deep copy so thop hooks/buffers never pollute latency runs.
    copy_model = copy.deepcopy(model).cpu().eval()
    dummy_cpu = torch.randn(1, 3, 224, 224)
    macs, _ = thop_profile(copy_model, inputs=(dummy_cpu,), verbose=False)
    gflops = float(2.0 * macs / 1e9)
    del copy_model, dummy_cpu

    model = model.to(device)
    x = torch.randn(1, 3, 224, 224, device=device)
    use_cuda = device.type == "cuda"

    with torch.no_grad():
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(x)
        if use_cuda:
            torch.cuda.synchronize(device)

        times_ms: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            if use_cuda:
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if use_cuda else 0.0
        )

    median_ms = float(np.median(times_ms))
    return {
        "model": label,
        "device": str(device),
        "params": num_params,
        "gmacs": round(float(macs / 1e9), 4),
        "gflops": round(gflops, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "latency_median_ms": round(median_ms, 3),
        "warmup": int(warmup),
        "iters": int(iters),
    }


def run_profile(
    device_str: str,
    out_csv: str | Path,
    num_classes: int = 6,
    warmup: int = 10,
    iters: int = 30,
) -> pd.DataFrame:
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for edge profiling, but no CUDA device is available.")
    device = torch.device(device_str)

    specs = [
        ("vit_tiny(linear)", "vit_tiny", "linear", False),
        ("vit_tiny(repwave)[train]", "vit_tiny", "repwave", False),
        ("vit_tiny(repwave)[deploy]", "vit_tiny", "repwave", True),
        ("early_conv_vit", "early_conv_vit", "linear", False),
        ("swin_tiny", "swin_tiny", "linear", False),
        ("convnext_tiny", "convnext_tiny", "linear", False),
    ]

    rows = [
        _profile_one(label, mname, stem, dep, num_classes, device, warmup, iters)
        for label, mname, stem, dep in specs
    ]
    df = pd.DataFrame(rows)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile model params, GFLOPs, VRAM, and latency.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_csv = args.out_csv or f"results/edge_profile_{args.device}.csv"
    df = run_profile(
        device_str=args.device,
        out_csv=out_csv,
        num_classes=args.num_classes,
        warmup=args.warmup,
        iters=args.iters,
    )
    print(df[["model", "params", "gflops", "peak_vram_mb", "latency_median_ms"]].to_string(index=False))
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
