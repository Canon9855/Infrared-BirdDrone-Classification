"""ImageNet-pretrained lightweight frame encoders with Temporal Mean."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ShuffleNet_V2_X1_0_Weights,
    mobilenet_v3_small,
    shufflenet_v2_x1_0,
)


CONFIGURATIONS = ("l1_mobilenet_v3_small", "l2_shufflenet_v2_x1_0")
WEIGHT_IDENTITIES = {
    "l1_mobilenet_v3_small": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
    "l2_shufflenet_v2_x1_0": "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1",
}


class PretrainedTemporalMean(nn.Module):
    def __init__(self, configuration: str):
        super().__init__()
        if configuration == "l1_mobilenet_v3_small":
            network = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            network.classifier = nn.Identity(); embedding_dim = 576
        elif configuration == "l2_shufflenet_v2_x1_0":
            network = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
            network.fc = nn.Identity(); embedding_dim = 1024
        else:
            raise ValueError(f"unknown P5-1 configuration: {configuration}")
        self.configuration = configuration; self.encoder = network; self.embedding_dim = embedding_dim
        self.classifier = nn.Linear(embedding_dim, 2)
        self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5 or clips.shape[1:] != (16, 1, 64, 64):
            raise ValueError("clips must have shape [B,16,1,64,64]")
        batch = clips.shape[0]
        frames = clips.reshape(batch * 16, 1, 64, 64).expand(-1, 3, -1, -1)
        frames = (frames - self.imagenet_mean) / self.imagenet_std
        embeddings = self.encoder(frames).reshape(batch, 16, self.embedding_dim)
        return self.classifier(embeddings.mean(dim=1))


def model_for_configuration(configuration: str) -> PretrainedTemporalMean:
    return PretrainedTemporalMean(configuration)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
