"""Frozen operators and model contract for Route-1 E0/E1/E2 baselines."""

from __future__ import annotations

import cv2
import numpy as np

from ordinal_s1_model_v1 import SingleBranchOrdinalS1, parameter_count
from ordinal_s1_operators_v1 import ROI_SIZE, ordinal_relational_batch_uint8


CONFIGURATIONS = ("e0_raw", "e1_ordinal", "e2_target_only")
FRAMES = 16


def raw_full_frame(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("gray frame must be uint8 HxW")
    return cv2.resize(gray, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)


def target_only_frame(gray: np.ndarray, bbox) -> np.ndarray:
    """Crop bbox support, clamp to image, and erase coordinates by fixed resize."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("gray frame must be uint8 HxW")
    x, y, width, height = (float(value) for value in bbox)
    if width <= 0 or height <= 0:
        raise ValueError("bbox must have positive extent")
    x1 = max(0, int(np.floor(x)))
    y1 = max(0, int(np.floor(y)))
    x2 = min(gray.shape[1], int(np.ceil(x + width)))
    y2 = min(gray.shape[0], int(np.ceil(y + height)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox has no in-frame support")
    return cv2.resize(gray[y1:y2, x1:x2], (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)


def ordinal_from_raw(raw_frames: np.ndarray, device="cpu") -> np.ndarray:
    if raw_frames.ndim != 3 or raw_frames.shape[1:] != (ROI_SIZE, ROI_SIZE):
        raise ValueError("raw frames must have shape [N,64,64]")
    return ordinal_relational_batch_uint8(raw_frames, device=device)


def model_for_configuration(configuration: str):
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"unknown configuration: {configuration}")
    return SingleBranchOrdinalS1()


def model_parameter_count() -> int:
    return parameter_count(SingleBranchOrdinalS1())
