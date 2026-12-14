"""Strictly minimal CNN models for S1 ordinal representation screening."""

from __future__ import annotations

import torch
import torch.nn as nn


EMBEDDING_DIM = 48


class LightweightFrameStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(6, 24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, EMBEDDING_DIM, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, EMBEDDING_DIM),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5 or clips.shape[1:] != (16, 1, 64, 64):
            raise ValueError("clips must have shape [B,16,1,64,64]")
        batch = clips.shape[0]
        frame_features = self.layers(clips.reshape(batch * 16, 1, 64, 64)).flatten(1)
        return frame_features.reshape(batch, 16, EMBEDDING_DIM).mean(dim=1)


class SingleBranchOrdinalS1(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = LightweightFrameStem()
        self.classifier = nn.Linear(EMBEDDING_DIM, 2)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.stem(clips))


class DualBranchOrdinalS1(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_a = LightweightFrameStem()
        self.stem_b = LightweightFrameStem()
        self.classifier = nn.Linear(2 * EMBEDDING_DIM, 2)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat((self.stem_a(first), self.stem_b(second)), dim=1))


def model_for_configuration(configuration: str) -> nn.Module:
    if configuration in {"m0_raw", "m1_ordinal", "m1_shuffle"}:
        return SingleBranchOrdinalS1()
    if configuration in {"m2_raw_ordinal", "m2p_raw_raw"}:
        return DualBranchOrdinalS1()
    raise ValueError(f"unknown S1 configuration: {configuration}")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
