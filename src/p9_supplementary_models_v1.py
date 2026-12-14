"""Frozen P9 supplemental model definitions."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ShuffleNet_V2_X1_0_Weights, shufflenet_v2_x1_0
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


ROOT = Path(__file__).resolve().parents[1]
YOLO26_WEIGHTS = ROOT / "artifacts/pretrained/yolo26n-cls.pt"


class VariableFrameShuffleNetMean(nn.Module):
    """The frozen P5 ShuffleNet frame encoder with a variable temporal length."""

    def __init__(self):
        super().__init__()
        network = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
        network.fc = nn.Identity()
        self.encoder = network
        self.classifier = nn.Linear(1024, 2)
        self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5 or clips.shape[2:] != (1, 64, 64) or clips.shape[1] not in {1, 8, 16, 32}:
            raise ValueError("clips must be [B,T,1,64,64] with T in {1,8,16,32}")
        batch, frames = clips.shape[:2]
        images = clips.reshape(batch * frames, 1, 64, 64).expand(-1, 3, -1, -1)
        images = (images - self.imagenet_mean) / self.imagenet_std
        features = self.encoder(images).reshape(batch, frames, 1024)
        return self.classifier(features.mean(1))


class R2Plus1D18TargetClip(nn.Module):
    """Kinetics-400 R(2+1)D-18 adapted to the frozen target-only clip."""

    def __init__(self):
        super().__init__()
        self.encoder = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
        in_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.classifier = nn.Linear(in_features, 2)
        self.register_buffer("kinetics_mean", torch.tensor((0.43216, 0.394666, 0.37645)).view(1, 3, 1, 1))
        self.register_buffer("kinetics_std", torch.tensor((0.22803, 0.22145, 0.216989)).view(1, 3, 1, 1))

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5 or clips.shape[1:] != (16, 1, 64, 64):
            raise ValueError("R(2+1)D clips must be [B,16,1,64,64]")
        batch = clips.shape[0]
        images = clips.reshape(batch * 16, 1, 64, 64).expand(-1, 3, -1, -1)
        images = F.interpolate(images, size=(112, 112), mode="bilinear", align_corners=False)
        images = (images - self.kinetics_mean) / self.kinetics_std
        videos = images.reshape(batch, 16, 3, 112, 112).permute(0, 2, 1, 3, 4).contiguous()
        return self.classifier(self.encoder(videos))


class YOLO26nTemporalMean(nn.Module):
    """Official YOLO26n-cls frame encoder followed by frozen Temporal Mean."""

    def __init__(self, weights_path: Path = YOLO26_WEIGHTS):
        super().__init__()
        if not weights_path.is_file():
            raise FileNotFoundError(weights_path)
        from ultralytics import YOLO

        network = YOLO(str(weights_path)).model
        # Ultralytics freezes checkpoint parameters on load for inference.
        # P9 is a fine-tuning baseline, so explicitly restore trainability.
        for parameter in network.parameters():
            parameter.requires_grad_(True)
        head = network.model[-1]
        if not hasattr(head, "linear") or head.linear.in_features != 1280:
            raise RuntimeError("unexpected YOLO26n-cls head identity")
        head.linear = nn.Identity()
        self.encoder = network
        self.classifier = nn.Linear(1280, 2)

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        output = self.encoder(images)
        return output[1] if isinstance(output, tuple) else output

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5 or clips.shape[1:] != (16, 1, 64, 64):
            raise ValueError("YOLO26 clips must be [B,16,1,64,64]")
        batch = clips.shape[0]
        images = clips.reshape(batch * 16, 1, 64, 64).expand(-1, 3, -1, -1)
        images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        # Bound activation memory while retaining one optimizer step per S0 batch.
        features = torch.cat([self._encode(images[start:start + 32]) for start in range(0, len(images), 32)], 0)
        return self.classifier(features.reshape(batch, 16, 1280).mean(1))


def strong_baseline(configuration: str) -> nn.Module:
    if configuration == "r2plus1d18":
        return R2Plus1D18TargetClip()
    if configuration == "yolo26n_cls_mean":
        return YOLO26nTemporalMean()
    raise ValueError(configuration)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
