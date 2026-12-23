"""ViT-Tiny (pluggable stems) and from-scratch baseline backbones."""

from __future__ import annotations

from typing import Optional

import timm
from timm.models.vision_transformer import Block
import torch
import torch.nn as nn

from .stem import RepDWBlock, build_stem


class EarlyConvStem(nn.Module):
    """Xiao et al.-style 4-stage stride-2 3x3 Conv+BN+GELU stem for early_conv_vit."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        widths = (24, 48, 96, embed_dim) if embed_dim == 192 else (
            embed_dim // 8,
            embed_dim // 4,
            embed_dim // 2,
            embed_dim,
        )
        stages = []
        c_in = in_chans
        for c_out in widths:
            stages.append(
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.GELU(),
                )
            )
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.stages(x))
        return x.flatten(2).transpose(1, 2)


class ViTTiny(nn.Module):
    """12-block ViT-Tiny (dim=192, heads=3, mlp_ratio=4.0) with GAP + LN + linear head."""

    def __init__(
        self,
        num_classes: int,
        stem: nn.Module,
        img_size: int = 224,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.stem = stem
        self.embed_dim = embed_dim
        self.num_tokens = (img_size // 16) ** 2

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.Sequential(
            *[
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(x)
        if tokens.shape[1] != self.pos_embed.shape[1]:
            raise ValueError(
                f"Expected {self.pos_embed.shape[1]} tokens from stem, got {tokens.shape[1]}."
            )
        tokens = tokens + self.pos_embed
        tokens = self.blocks(tokens)
        return self.norm(tokens.mean(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def deploy_model(model: nn.Module) -> nn.Module:
    """In-place fuse every RepDWBlock submodule for single-branch inference."""
    for module in model.modules():
        if isinstance(module, RepDWBlock):
            module.switch_to_deploy()
    return model


def build_model(
    model_name: str,
    num_classes: int,
    stem_type: str = "repwave",
    img_size: int = 224,
    in_chans: int = 3,
    drop_rate: float = 0.0,
) -> nn.Module:
    """Build from-scratch (pretrained=False) model by name."""
    name = model_name.lower()
    if name == "vit_tiny":
        stem = build_stem(stem_type=stem_type, in_chans=in_chans, embed_dim=192)
        return ViTTiny(
            num_classes=num_classes,
            stem=stem,
            img_size=img_size,
            embed_dim=192,
            depth=12,
            num_heads=3,
            mlp_ratio=4.0,
            drop_rate=drop_rate,
        )
    if name == "early_conv_vit":
        stem = EarlyConvStem(in_chans=in_chans, embed_dim=192)
        return ViTTiny(
            num_classes=num_classes,
            stem=stem,
            img_size=img_size,
            embed_dim=192,
            depth=12,
            num_heads=3,
            mlp_ratio=4.0,
            drop_rate=drop_rate,
        )
    if name == "swin_tiny":
        return timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=num_classes,
            in_chans=in_chans,
            drop_rate=drop_rate,
        )
    if name == "convnext_tiny":
        return timm.create_model(
            "convnext_tiny",
            pretrained=False,
            num_classes=num_classes,
            in_chans=in_chans,
            drop_rate=drop_rate,
        )
    raise ValueError(
        f"Unknown model_name '{model_name}'. Choose from "
        "('vit_tiny', 'early_conv_vit', 'swin_tiny', 'convnext_tiny')."
    )
