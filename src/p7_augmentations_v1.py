"""Frozen, label-blind P7 training-only augmentation policies."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from run_p6_2_robustness_v1 import jpeg_batch


CONFIGURATIONS = ("p7_b1_noise_scale", "p7_b2_multi_degradation")
FAMILIES = {
    "p7_b1_noise_scale": ("gaussian_noise", "target_scale"),
    "p7_b2_multi_degradation": ("gaussian_noise", "target_scale", "low_contrast", "motion_blur", "jpeg"),
}
CLEAN_PROBABILITY = 0.30


def deterministic_seed(configuration: str, epoch: int, record_id: str) -> int:
    payload = f"P7|42|{configuration}|{epoch}|{record_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def _scale_window(window: torch.Tensor, scale: float) -> torch.Tensor:
    size = int(round(64 * scale))
    small = F.interpolate(window, size=(size, size), mode="bilinear", align_corners=False)
    top = (64 - size) // 2
    output = torch.full_like(window, 0.5)
    output[:, :, top:top + size, top:top + size] = small
    return output


def _blur_window(window: torch.Tensor, kernel_size: int) -> torch.Tensor:
    kernel = torch.full((1, 1, 1, kernel_size), 1.0 / kernel_size, device=window.device, dtype=window.dtype)
    padded = F.pad(window, (kernel_size // 2, kernel_size // 2, 0, 0), mode="reflect")
    return F.conv2d(padded, kernel)


def augment_batch(inputs: torch.Tensor, record_ids: list[str], configuration: str, epoch: int) -> tuple[torch.Tensor, list[dict]]:
    if configuration not in CONFIGURATIONS or len(inputs) != len(record_ids):
        raise ValueError("invalid P7 augmentation request")
    output = inputs.clone()
    audit = []
    families = FAMILIES[configuration]
    for index, record_id in enumerate(record_ids):
        seed = deterministic_seed(configuration, epoch, record_id)
        rng = np.random.default_rng(seed)
        selector = float(rng.random())
        if selector < CLEAN_PROBABILITY:
            audit.append({"record_id": record_id, "family": "clean", "value": 0.0, "seed": seed})
            continue
        family = families[min(int((selector - CLEAN_PROBABILITY) / (1.0 - CLEAN_PROBABILITY) * len(families)), len(families) - 1)]
        window = output[index]
        if family == "gaussian_noise":
            value = float(rng.uniform(0.01, 0.06))
            generator = torch.Generator(device=inputs.device).manual_seed(seed % (2**63 - 1))
            # A full [16,1,64,64] draw makes the noise independent across frames and pixels.
            window = (window + value * torch.randn(window.shape, generator=generator, device=window.device, dtype=window.dtype)).clamp(0, 1)
        elif family == "target_scale":
            value = float(rng.uniform(0.65, 1.0))
            window = _scale_window(window, value)
        elif family == "low_contrast":
            value = float(rng.uniform(0.5, 1.0))
            center = window.mean(dim=(-2, -1), keepdim=True)
            window = ((window - center) * value + center).clamp(0, 1)
        elif family == "motion_blur":
            value = int((3, 5)[int(rng.integers(0, 2))])
            window = _blur_window(window, value)
        elif family == "jpeg":
            value = int(rng.integers(40, 81))
            window = jpeg_batch(window.unsqueeze(0), value)[0]
        else:
            raise RuntimeError(f"unknown augmentation family: {family}")
        output[index] = window
        audit.append({"record_id": record_id, "family": family, "value": value, "seed": seed})
    return output, audit


def smoke_test() -> dict:
    sample = torch.linspace(0, 1, 32 * 16 * 64 * 64).reshape(32, 16, 1, 64, 64)
    record_ids = [f"SMOKE_{index:03d}" for index in range(32)]
    results = {}
    for configuration in CONFIGURATIONS:
        first, audit_first = augment_batch(sample, record_ids, configuration, 1)
        second, audit_second = augment_batch(sample, record_ids, configuration, 1)
        if not torch.equal(first, second) or audit_first != audit_second:
            raise RuntimeError("P7 augmentation is not reproducible")
        if first.shape != sample.shape or first.min() < 0 or first.max() > 1 or not torch.isfinite(first).all():
            raise RuntimeError("P7 augmentation violates its tensor contract")
        counts = {family: sum(item["family"] == family for item in audit_first) for family in ("clean", *FAMILIES[configuration])}
        results[configuration] = {"shape": list(first.shape), "range": [float(first.min()), float(first.max())],
                                  "deterministic": True, "label_argument_used": False, "family_counts_in_smoke_batch": counts}
    # Positive center-consistency check for the geometric operator.
    impulse = torch.zeros(16, 1, 64, 64); impulse[:, :, 31:33, 31:33] = 1
    scaled = _scale_window(impulse, 0.65)
    maxima = scaled.reshape(16, -1).argmax(dim=1)
    ys, xs = torch.div(maxima, 64, rounding_mode="floor"), maxima.remainder(64)
    center_consistent = bool(torch.all((ys >= 30) & (ys <= 33) & (xs >= 30) & (xs <= 33)))
    if not center_consistent:
        raise RuntimeError("target scaling lost centered target support")
    return {"status": "PASS_P7_AUGMENTATION_SMOKE_TEST", "configurations": results,
            "target_scale_temporally_consistent_and_centered": True, "maximum_stacked_augmentations": 1}
