"""Frozen P4-2 model family for the accuracy--efficiency comparison."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from ordinal_s1_model_v1 import EMBEDDING_DIM, SingleBranchOrdinalS1


CONFIGURATIONS = ("m0_light_mean", "m1_light_gru", "m2_resnet18_mean", "m3_resnet18_lstm")
IMAGENET_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def _check_clips(clips: torch.Tensor) -> int:
    if clips.ndim != 5 or clips.shape[1:] != (16, 1, 64, 64):
        raise ValueError("clips must have shape [B,16,1,64,64]")
    return clips.shape[0]


class LightGRU(nn.Module):
    def __init__(self, frame_layers: nn.Module):
        super().__init__()
        self.frame_layers = copy.deepcopy(frame_layers)
        self.temporal = nn.GRU(EMBEDDING_DIM, EMBEDDING_DIM, batch_first=True)
        self.classifier = nn.Linear(EMBEDDING_DIM, 2)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        batch = _check_clips(clips)
        features = self.frame_layers(clips.reshape(batch * 16, 1, 64, 64)).flatten(1)
        features = features.reshape(batch, 16, EMBEDDING_DIM)
        _, hidden = self.temporal(features)
        return self.classifier(hidden[-1])


class ResNet18FrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        network = resnet18(weights=IMAGENET_WEIGHTS)
        network.fc = nn.Identity()
        self.network = network
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        batch = _check_clips(clips)
        frames = clips.reshape(batch * 16, 1, 64, 64).expand(-1, 3, -1, -1)
        frames = (frames - self.mean) / self.std
        return self.network(frames).reshape(batch, 16, 512)


class ResNet18Mean(nn.Module):
    def __init__(self, encoder: ResNet18FrameEncoder | None = None):
        super().__init__()
        self.encoder = copy.deepcopy(encoder) if encoder is not None else ResNet18FrameEncoder()
        self.classifier = nn.Linear(512, 2)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(clips).mean(dim=1))


class ResNet18LSTM(nn.Module):
    def __init__(self, encoder: ResNet18FrameEncoder | None = None):
        super().__init__()
        self.encoder = copy.deepcopy(encoder) if encoder is not None else ResNet18FrameEncoder()
        self.temporal = nn.LSTM(512, 128, batch_first=True)
        self.classifier = nn.Linear(128, 2)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.temporal(self.encoder(clips))
        return self.classifier(hidden[-1])


def frozen_initial_models() -> dict[str, nn.Module]:
    """Construct paired model initializations under the already-seeded RNG."""
    m0 = SingleBranchOrdinalS1()
    m1 = LightGRU(m0.stem.layers)
    shared_resnet = ResNet18FrameEncoder()
    m2 = ResNet18Mean(shared_resnet)
    m3 = ResNet18LSTM(shared_resnet)
    return dict(zip(CONFIGURATIONS, (m0, m1, m2, m3)))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
