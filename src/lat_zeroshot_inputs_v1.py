"""Frozen Z0/Z1/Z2 input operators for LAT-to-external zero-shot V1."""

from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from external_baseline_v1 import raw_full_frame, target_only_frame
from ordinal_s1_model_v1 import SingleBranchOrdinalS1, parameter_count


CONFIGURATIONS = (
    "z0_lat_raw_full_frame",
    "z1_lat_ordinal_full_frame",
    "z2_lat_target_only",
)
FRAMES = 16
INPUT_SIZE = 64


def grayscale(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy array")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"unsupported image shape: {image.shape}")
    if gray.dtype != np.uint8:
        raise ValueError("input image must be uint8")
    return gray


def _valid_box(box, image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    if len(box) != 4:
        return None
    height, width = map(int, image_shape)
    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) for value in values):
        return None
    x1, y1, x2, y2 = values
    xa = max(0, min(width, int(math.floor(x1))))
    ya = max(0, min(height, int(math.floor(y1))))
    xb = max(0, min(width, int(math.ceil(x2))))
    yb = max(0, min(height, int(math.ceil(y2))))
    return None if xb <= xa or yb <= ya else (xa, ya, xb, yb)


def select_primary_box(boxes: Iterable[Iterable[float]], image_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Select the largest valid box; lexicographic xyxy breaks exact-area ties."""
    valid = [value for box in boxes if (value := _valid_box(tuple(box), image_shape)) is not None]
    if not valid:
        raise ValueError("frame has no valid bbox")
    return sorted(valid, key=lambda box: (-((box[2] - box[0]) * (box[3] - box[1])), box))[0]


def z0_raw_full_frame(image: np.ndarray) -> np.ndarray:
    """Exact External-E0 canonicalization: BGR->gray, then whole-frame 64x64 resize."""
    return raw_full_frame(grayscale(image))


def ordinal_exact_batch_uint8(frames: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Device-invariant exact-rational form of the frozen 3x3/5x5 ordinal formula."""
    if frames.ndim != 3 or frames.shape[1:] != (INPUT_SIZE, INPUT_SIZE) or frames.dtype != np.uint8:
        raise ValueError("frames must be uint8 [N,64,64]")
    values = torch.from_numpy(np.asarray(frames, dtype=np.int16)[:, None]).to(device)
    numerators = []
    with torch.no_grad():
        for kernel in (3, 5):
            radius = kernel // 2
            neighborhoods = F.unfold(
                F.pad(values.to(torch.float32), (radius, radius, radius, radius), mode="reflect"),
                kernel_size=kernel,
            ).to(torch.int16).reshape(values.shape[0], kernel * kernel, INPUT_SIZE, INPUT_SIZE)
            less = (neighborhoods < values).sum(dim=1, keepdim=True, dtype=torch.int64)
            equal = (neighborhoods == values).sum(dim=1, keepdim=True, dtype=torch.int64)
            numerators.append(2 * less + equal)
        # mean(q3/18, q5/50) * 255 == (50*q3 + 18*q5)*255/1800.
        dividend = (50 * numerators[0] + 18 * numerators[1]) * 255
        quotient = torch.div(dividend, 1800, rounding_mode="floor")
        remainder = dividend - quotient * 1800
        increment = (2 * remainder > 1800) | ((2 * remainder == 1800) & (quotient.remainder(2) == 1))
        output = (quotient + increment.to(torch.int64)).clamp(0, 255).to(torch.uint8)
    return output.squeeze(1).cpu().numpy()


def z1_ordinal_full_frame_from_z0(z0: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Exact frozen ordinal formula applied to the already-materialized Z0 tensor."""
    if z0.shape != (INPUT_SIZE, INPUT_SIZE) or z0.dtype != np.uint8:
        raise ValueError("Z0 frame must be uint8 64x64")
    return ordinal_exact_batch_uint8(z0[None], device=device)[0]


def z2_target_only(image: np.ndarray, boxes: Iterable[Iterable[float]]) -> np.ndarray:
    """Crop only the frozen primary bbox and erase geometry by fixed 64x64 resize."""
    gray = grayscale(image)
    x1, y1, x2, y2 = select_primary_box(boxes, gray.shape)
    return target_only_frame(gray, (x1, y1, x2 - x1, y2 - y1))


def prepare_z0_z2(image: np.ndarray, boxes: Iterable[Iterable[float]]) -> tuple[np.ndarray, np.ndarray]:
    return z0_raw_full_frame(image), z2_target_only(image, boxes)


def model_for_configuration(configuration: str):
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"unknown zero-shot configuration: {configuration}")
    return SingleBranchOrdinalS1()


def model_parameter_count() -> int:
    return parameter_count(SingleBranchOrdinalS1())
