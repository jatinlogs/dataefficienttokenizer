"""RepWave-Stem and ablation stem modules for ViT-Tiny."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

STEM_TYPES = (
    "linear",
    "overlap_patch",
    "static_cnn",
    "wavelet_only",
    "repdw_only",
    "repwave",
)


def _stage_widths(embed_dim: int) -> Tuple[int, int, int, int]:
    if embed_dim == 192:
        return (24, 48, 96, 192)
    return (embed_dim // 8, embed_dim // 4, embed_dim // 2, embed_dim)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse a Conv2d (with or without bias) and BatchNorm2d in float64 precision."""
    w = conv.weight.detach().to(torch.float64)
    b = (
        conv.bias.detach().to(torch.float64)
        if conv.bias is not None
        else torch.zeros(w.shape[0], dtype=torch.float64, device=w.device)
    )
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)

    std = torch.sqrt(var + bn.eps)
    scale = gamma / std
    fused_w = w * scale.reshape(-1, 1, 1, 1)
    fused_b = (b - mean) * scale + beta
    return fused_w, fused_b


def _fuse_identity_bn(channels: int, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert an Identity + BatchNorm2d branch into an equivalent 3x3 depthwise conv."""
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)

    std = torch.sqrt(var + bn.eps)
    scale = gamma / std
    fused_w = torch.zeros((channels, 1, 3, 3), dtype=torch.float64, device=mean.device)
    fused_w[:, 0, 1, 1] = scale
    fused_b = beta - mean * scale
    return fused_w, fused_b


class HaarDWT2D(nn.Module):
    """Parameter-free 2D Haar DWT downsampling: (B, C, H, W) -> (B, 4C, H/2, W/2)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
            raise ValueError(f"HaarDWT2D requires even H and W, got {tuple(x.shape)}.")
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return torch.cat((ll, lh, hl, hh), dim=1)


class RepDWBlock(nn.Module):
    """Re-parameterizable stride-1 depthwise block (3x3 DW + 1x1 DW + Identity BN)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.deployed = False
        self.act = nn.GELU()

        self.conv3x3 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.identity = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act(self.reparam_conv(x))
        return self.act(self.conv3x3(x) + self.conv1x1(x) + self.identity(x))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Fuse parallel branches into a single 3x3 depthwise Conv2d with bias."""
        if self.deployed:
            return
        k3, b3 = _fuse_conv_bn(self.conv3x3[0], self.conv3x3[1])
        k1, b1 = _fuse_conv_bn(self.conv1x1[0], self.conv1x1[1])
        k1_pad = F.pad(k1, (1, 1, 1, 1))
        kid, bid = _fuse_identity_bn(self.channels, self.identity)

        target_dtype = self.conv3x3[0].weight.dtype
        target_device = self.conv3x3[0].weight.device

        reparam = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=self.channels,
            bias=True,
        ).to(device=target_device, dtype=target_dtype)
        reparam.weight.copy_((k3 + k1_pad + kid).to(target_dtype))
        reparam.bias.copy_((b3 + b1 + bid).to(target_dtype))

        self.reparam_conv = reparam
        del self.conv3x3
        del self.conv1x1
        del self.identity
        self.deployed = True


class ConditionalPosCue(nn.Module):
    """Residual 3x3 depthwise positional cue: x + DWConv3x3(x)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dwconv(x)


def _conv1x1_bn_gelu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.GELU(),
    )


class _FlattenTokens(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(2).transpose(1, 2)


class LinearPatchStem(nn.Module):
    """Standard 16x16 stride-16 patch projection."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=16, stride=16, padding=0)
        self.flatten = _FlattenTokens()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.proj(x))


class OverlapPatchStem(nn.Module):
    """Overlapping 20x20 stride-16 padding-2 patch projection (224 -> 14x14 = 196)."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=20, stride=16, padding=2)
        self.flatten = _FlattenTokens()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.proj(x))


class StaticCNNStem(nn.Module):
    """4-stage depthwise-separable stride-2 stem (no DWT, no RepDWBlock)."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        widths: Sequence[int] = _stage_widths(embed_dim)
        stages = []
        c_in = in_chans
        for c_out in widths:
            stages.append(
                nn.Sequential(
                    nn.Conv2d(c_in, c_in, kernel_size=3, stride=2, padding=1, groups=c_in, bias=False),
                    nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.GELU(),
                )
            )
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.flatten = _FlattenTokens()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.stages(x))


class WaveletOnlyStem(nn.Module):
    """4-stage HaarDWT2D -> Conv1x1+BN+GELU stem (no RepDWBlock, no ConditionalPosCue)."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        widths = _stage_widths(embed_dim)
        stages = []
        c_in = in_chans
        for c_out in widths:
            stages.append(nn.Sequential(HaarDWT2D(), _conv1x1_bn_gelu(4 * c_in, c_out)))
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.flatten = _FlattenTokens()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.stages(x))


class RepDWOnlyStem(nn.Module):
    """4-stage AvgPool2d(2) -> Conv1x1+BN+GELU -> RepDWBlock stem (no DWT, no PosCue)."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        widths = _stage_widths(embed_dim)
        stages = []
        c_in = in_chans
        for c_out in widths:
            stages.append(
                nn.Sequential(
                    nn.AvgPool2d(kernel_size=2, stride=2),
                    _conv1x1_bn_gelu(c_in, c_out),
                    RepDWBlock(c_out),
                )
            )
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.flatten = _FlattenTokens()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.stages(x))


class RepWaveStem(nn.Module):
    """Full RepWave-Stem: 4x (HaarDWT2D -> Conv1x1+BN+GELU -> RepDWBlock) + ConditionalPosCue."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        widths = _stage_widths(embed_dim)
        stages = []
        c_in = in_chans
        for c_out in widths:
            stages.append(
                nn.Sequential(
                    HaarDWT2D(),
                    _conv1x1_bn_gelu(4 * c_in, c_out),
                    RepDWBlock(c_out),
                )
            )
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.pos_cue = ConditionalPosCue(embed_dim)
        self.flatten = _FlattenTokens()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stages(x)
        x = self.pos_cue(x)
        return self.flatten(x)


def build_stem(stem_type: str, in_chans: int = 3, embed_dim: int = 192) -> nn.Module:
    """Factory returning a tokenizing stem outputting (B, 196, embed_dim) for 224x224 input."""
    key = stem_type.lower()
    registry = {
        "linear": LinearPatchStem,
        "overlap_patch": OverlapPatchStem,
        "static_cnn": StaticCNNStem,
        "wavelet_only": WaveletOnlyStem,
        "repdw_only": RepDWOnlyStem,
        "repwave": RepWaveStem,
    }
    if key not in registry:
        raise ValueError(f"Unknown stem_type '{stem_type}'. Choose from {STEM_TYPES}.")
    return registry[key](in_chans=in_chans, embed_dim=embed_dim)
