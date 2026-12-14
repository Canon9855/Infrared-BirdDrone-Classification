"""Frozen P6 deployment wrappers for three already-trained Temporal-Mean models."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ordinal_s1_model_v1 import SingleBranchOrdinalS1
from p4_2_models_v1 import ResNet18Mean
from p5_1_mature_light_models_v1 import model_for_configuration as p5_model


ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = ("m0_tiny_mean", "m2_resnet18_mean", "l2_shufflenet_v2_mean")
CHECKPOINTS = {
    "m0_tiny_mean": ROOT / "experiments/stage17_p4_lite_v1/p4_1_sampler_screening_seed42_v1/s0_pooled_class_balanced/best_model.pth",
    "m2_resnet18_mean": ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1/m2_resnet18_mean/best_model.pth",
    "l2_shufflenet_v2_mean": ROOT / "experiments/stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1/l2_shufflenet_v2_x1_0/best_model.pth",
}
EXPECTED_CHECKPOINT_SHA256 = {
    "m0_tiny_mean": "4D307962FA662993B1AE76CAC9C77337DD45FB1F601971DDCF610EA5924EF5B6",
    "m2_resnet18_mean": "96AC1AE2FCA9DFC56602ECE45B2D08553601BE8F72F669BDC29D87C80FC5DE9A",
    "l2_shufflenet_v2_mean": "22E7CB7E0DECACC7A1EA12BF13874255D51C07F37123F9AFBAE37D3BA4A54ACB",
}


def construct_model(configuration: str) -> nn.Module:
    if configuration == "m0_tiny_mean":
        return SingleBranchOrdinalS1()
    if configuration == "m2_resnet18_mean":
        return ResNet18Mean()
    if configuration == "l2_shufflenet_v2_mean":
        return p5_model("l2_shufflenet_v2_x1_0")
    raise ValueError(f"unknown P6 configuration: {configuration}")


def load_frozen_model(configuration: str) -> nn.Module:
    model = construct_model(configuration)
    payload = torch.load(CHECKPOINTS[configuration], map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model


def encode_frames(model: nn.Module, configuration: str, frames: torch.Tensor) -> torch.Tensor:
    """Encode N grayscale 64x64 frames without temporal aggregation."""
    if frames.ndim != 4 or frames.shape[1:] != (1, 64, 64):
        raise ValueError("frames must have shape [N,1,64,64]")
    if configuration == "m0_tiny_mean":
        return model.stem.layers(frames).flatten(1)
    rgb = frames.expand(-1, 3, -1, -1)
    if configuration == "m2_resnet18_mean":
        normalized = (rgb - model.encoder.mean) / model.encoder.std
        return model.encoder.network(normalized)
    if configuration == "l2_shufflenet_v2_mean":
        normalized = (rgb - model.imagenet_mean) / model.imagenet_std
        return model.encoder(normalized)
    raise ValueError(f"unknown P6 configuration: {configuration}")


def classify_mean(model: nn.Module, configuration: str, features: torch.Tensor) -> torch.Tensor:
    if features.ndim == 2:
        pooled = features.mean(dim=0, keepdim=True)
    elif features.ndim == 1:
        pooled = features.unsqueeze(0)
    else:
        raise ValueError("features must be [T,D] or [D]")
    return model.classifier(pooled)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
