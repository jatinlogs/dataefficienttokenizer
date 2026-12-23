"""CPU-safe unit tests for RepWave-Stem ablations, deploy fusion, and backbones."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from src.models import STEM_TYPES, RepDWBlock, build_model, build_stem, deploy_model

BACKBONES = ("vit_tiny", "early_conv_vit", "swin_tiny", "convnext_tiny")


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _randomize_bn_stats(model: nn.Module, seed: int = 123) -> None:
    """Populate non-trivial BN stats/params so fusion equivalence is rigorously tested."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                c = m.num_features
                m.running_mean.copy_(torch.randn(c, generator=g))
                m.running_var.copy_(torch.rand(c, generator=g) + 0.5)
                m.weight.copy_(torch.randn(c, generator=g) * 0.5 + 1.0)
                m.bias.copy_(torch.randn(c, generator=g) * 0.2)


def test_all_stems_output_shape_and_param_table() -> None:
    x = torch.randn(2, 3, 224, 224)
    print("\n--- Stem Parameter Counts (train vs deployed) ---")
    print(f"{'stem_type':<16} {'train_params':>12} {'deploy_params':>14}")
    for stem_type in STEM_TYPES:
        stem = build_stem(stem_type, in_chans=3, embed_dim=192)
        y = stem(x)
        assert tuple(y.shape) == (2, 196, 192), f"{stem_type} returned {tuple(y.shape)}"

        n_train = _count_params(stem)
        stem_dep = copy.deepcopy(stem)
        deploy_model(stem_dep)
        n_deploy = _count_params(stem_dep)
        print(f"{stem_type:<16} {n_train:>12,} {n_deploy:>14,}")


def test_all_backbones_forward_backward_and_param_table() -> None:
    x = torch.randn(2, 3, 224, 224)
    target = torch.tensor([0, 5], dtype=torch.long)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Backbone Parameter Counts (num_classes=6) ---")
    print(f"{'model_name':<16} {'params':>12}")
    for name in BACKBONES:
        model = build_model(name, num_classes=6, stem_type="repwave", img_size=224)
        model.train()
        out = model(x)
        assert tuple(out.shape) == (2, 6), f"{name} returned {tuple(out.shape)}"
        loss = criterion(out, target)
        loss.backward()

        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0, f"{name} produced no gradients"
        assert all(torch.isfinite(g).all() for g in grads), f"{name} has non-finite gradients"
        print(f"{name:<16} {_count_params(model):>12,}")


def test_repwave_deploy_equivalence() -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 3, 224, 224)

    # Stem equivalence
    stem = build_stem("repwave", in_chans=3, embed_dim=192)
    _randomize_bn_stats(stem, seed=11)
    stem.eval()
    with torch.no_grad():
        y_train = stem(x)
    deploy_model(stem)
    assert all(not hasattr(m, "conv3x3") for m in stem.modules() if isinstance(m, RepDWBlock))
    with torch.no_grad():
        y_deploy = stem(x)
    stem_diff = (y_train - y_deploy).abs().max().item()
    print(f"\n[deploy_diff] RepWaveStem max|diff| = {stem_diff:.3e}")
    assert stem_diff < 1e-5, f"RepWaveStem diff {stem_diff} >= 1e-5"

    # Full ViT-Tiny equivalence
    model = build_model("vit_tiny", num_classes=6, stem_type="repwave", img_size=224)
    _randomize_bn_stats(model, seed=29)
    model.eval()
    with torch.no_grad():
        y_train_m = model(x)
    deploy_model(model)
    with torch.no_grad():
        y_deploy_m = model(x)
    model_diff = (y_train_m - y_deploy_m).abs().max().item()
    print(f"[deploy_diff] vit_tiny(repwave) max|diff| = {model_diff:.3e}")
    assert model_diff < 1e-5, f"vit_tiny(repwave) diff {model_diff} >= 1e-5"
