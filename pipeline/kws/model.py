"""RomanianKWSNet: 1D Depthwise-Separable Conv + SE + 4-Head Temporal Attention Pooling.

Designed for 1,000 ms right-aligned `[B, 40, 98]` Log-Mel inputs and single-threaded
`onnxruntime-web` WASM SIMD128 execution (~0.8-1.3 ms per window in browser CPU).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import CLASSES, N_MELS


class SqueezeExcite1d(nn.Module):
    """Channel attention using explicit `mean(dim=-1)` for clean ONNX `ReduceMean` export."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU()
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=-1, keepdim=True)
        scale = self.gate(self.fc2(self.act(self.fc1(scale))))
        return x * scale


class ResDSConvSEBlock(nn.Module):
    """Residual Depthwise-Separable 1D Conv block with dilation and Squeeze-and-Excitation."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        se_reduction: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm1d(channels)
        self.act = nn.SiLU()
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm1d(channels)
        self.se = SqueezeExcite1d(channels, reduction=se_reduction)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.dw_bn(self.dw_conv(x)))
        out = self.pw_bn(self.pw_conv(out))
        out = self.se(out)
        out = self.drop(out)
        return self.act(out + residual)


class TemporalAttentionPooling(nn.Module):
    """Multi-head temporal attention pooling (4 heads) preserving onset + coda syllables.

    Single-head pooling collapses disyllabic Romanian words onto the loud stressed final
    syllable (confusing `mân-CAT` / `căl-CAT` with `cul-CAT`). Four independent temporal
    attention heads let separate heads lock onto the initial consonant/vowel (`cul-`),
    medial cluster (`-lc-`), and final stressed syllable (`-cat`).
    """

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.attn_proj = nn.Conv1d(channels, num_heads, kernel_size=1)
        self.out_proj = nn.Sequential(
            nn.Linear(channels * num_heads, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> weights: [B, H, T]
        scores = self.attn_proj(x)
        weights = torch.softmax(scores, dim=-1)
        # [B, H, T] @ [B, T, C] -> [B, H, C]
        multi_pooled = torch.matmul(weights, x.transpose(-1, -2))
        flat = multi_pooled.reshape(x.shape[0], -1)
        return self.out_proj(flat)


class RomanianKWSNet(nn.Module):
    """Compact 7-class Romanian Keyword Spotting network (~149K params / 592 KB FP32 ONNX at width=96)."""

    def __init__(
        self,
        n_mels: int = N_MELS,
        width: int = 96,
        num_classes: int = len(CLASSES),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.width = width
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, width, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
        )

        kernels = (7, 7, 9, 9, 11, 11)
        dilations = (1, 1, 2, 2, 3, 3)
        self.blocks = nn.ModuleList(
            [
                ResDSConvSEBlock(
                    channels=width,
                    kernel_size=k,
                    dilation=d,
                    se_reduction=4,
                    dropout=dropout * 0.5,
                )
                for k, d in zip(kernels, dilations)
            ]
        )

        self.pool = TemporalAttentionPooling(width)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(width, num_classes),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Map `[B, 40, 98]` normalized Log-Mel spectrogram to `[B, 7]` class logits."""
        h = self.stem(log_mel)
        for block in self.blocks:
            h = block(h)
        pooled = self.pool(h)
        return self.head(pooled)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
