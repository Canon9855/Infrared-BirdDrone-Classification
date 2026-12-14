"""Frozen representation operators for S1 ordinal screening."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ROI_SIZE = 64
ORDINAL_KERNELS = (3, 5)
CONFIGURATIONS = ("m0_raw", "m1_ordinal", "m1_shuffle", "m2_raw_ordinal", "m2p_raw_raw")


def resize_clean_roi(clean: np.ndarray) -> np.ndarray:
    """Convert the frozen target-centred clean crop to a 64x64 grayscale ROI."""
    if clean.shape != (224, 224, 3) or clean.dtype != np.uint8:
        raise ValueError("clean crop must be uint8 224x224x3")
    if not (np.array_equal(clean[:, :, 0], clean[:, :, 1]) and np.array_equal(clean[:, :, 1], clean[:, :, 2])):
        raise ValueError("clean crop must be canonical grayscale replicated to three channels")
    return cv2.resize(clean[:, :, 0], (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)


def _local_rank_torch(frames: torch.Tensor, kernel: int) -> torch.Tensor:
    if frames.ndim != 4 or frames.shape[1:] != (1, ROI_SIZE, ROI_SIZE):
        raise ValueError("frames must have shape [N,1,64,64]")
    if kernel not in ORDINAL_KERNELS:
        raise ValueError("kernel must be one of the frozen ordinal scales")
    radius = kernel // 2
    padded = F.pad(frames, (radius, radius, radius, radius), mode="reflect")
    neighborhoods = F.unfold(padded, kernel_size=kernel).reshape(
        frames.shape[0], kernel * kernel, ROI_SIZE, ROI_SIZE
    )
    center = frames
    less = (neighborhoods < center).sum(dim=1, keepdim=True)
    equal = (neighborhoods == center).sum(dim=1, keepdim=True)
    return (less + 0.5 * equal) / float(kernel * kernel)


def ordinal_relational_batch_uint8(frames: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Multiscale local-rank relational approximation with exact uint8 output."""
    if frames.ndim != 3 or frames.shape[1:] != (ROI_SIZE, ROI_SIZE) or frames.dtype != np.uint8:
        raise ValueError("frames must be uint8 [N,64,64]")
    tensor = torch.from_numpy(np.asarray(frames, dtype=np.float32)[:, None]).to(device)
    with torch.no_grad():
        ordinal = sum(_local_rank_torch(tensor, kernel) for kernel in ORDINAL_KERNELS) / len(ORDINAL_KERNELS)
        output = torch.round(ordinal.clamp(0, 1) * 255).to(torch.uint8).squeeze(1).cpu().numpy()
    return output


def ordinal_relational_uint8(frame: np.ndarray) -> np.ndarray:
    if frame.shape != (ROI_SIZE, ROI_SIZE) or frame.dtype != np.uint8:
        raise ValueError("frame must be uint8 64x64")
    return ordinal_relational_batch_uint8(frame[None])[0]


def shuffle_seed(window_id: str, frame_offset: int) -> int:
    payload = f"{window_id}\0{frame_offset}\0ordinal_s1_spatial_shuffle_v1".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def deterministic_spatial_shuffle(frame: np.ndarray, window_id: str, frame_offset: int) -> np.ndarray:
    """Destroy spatial arrangement while preserving the exact per-frame marginal."""
    if frame.shape != (ROI_SIZE, ROI_SIZE) or frame.dtype != np.uint8:
        raise ValueError("ordinal frame must be uint8 64x64")
    permutation = np.random.default_rng(shuffle_seed(window_id, frame_offset)).permutation(frame.size)
    return frame.reshape(-1)[permutation].reshape(frame.shape)


def configuration_inputs(configuration: str, raw: torch.Tensor, ordinal: torch.Tensor, shuffled: torch.Tensor):
    """Return the one or two frozen branch inputs without modifying their values."""
    if configuration == "m0_raw":
        return (raw,)
    if configuration == "m1_ordinal":
        return (ordinal,)
    if configuration == "m1_shuffle":
        return (shuffled,)
    if configuration == "m2_raw_ordinal":
        return raw, ordinal
    if configuration == "m2p_raw_raw":
        return raw, raw
    raise ValueError(f"unknown S1 configuration: {configuration}")
