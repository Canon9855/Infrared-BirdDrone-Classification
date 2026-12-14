"""Frozen, model-agnostic 16-frame interface for the external dataset."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


WINDOW_FRAMES = 16
REFERENCE_FPS = 25.0


def temporal_indices(
    start: int,
    source_fps: float,
    frames: int = WINDOW_FRAMES,
    reference_fps: float = REFERENCE_FPS,
) -> tuple[int, ...]:
    """Return deterministic indices sampled at the LAT 25-fps time interval."""
    if start < 0 or source_fps <= 0 or frames <= 0 or reference_fps <= 0:
        raise ValueError("invalid temporal sampling arguments")
    indices = tuple(start + round(step * source_fps / reference_fps) for step in range(frames))
    if any(right <= left for left, right in zip(indices, indices[1:])):
        raise ValueError("source FPS is too low for unique reference-time samples")
    return indices


def annotated_windows(
    bboxes: Sequence[object | None],
    source_fps: float,
    frames: int = WINDOW_FRAMES,
    reference_fps: float = REFERENCE_FPS,
) -> list[tuple[int, ...]]:
    """Create non-overlapping time-matched windows with a bbox at every sample."""
    output: list[tuple[int, ...]] = []
    start = 0
    while start < len(bboxes):
        indices = temporal_indices(start, source_fps, frames, reference_fps)
        if indices[-1] >= len(bboxes):
            break
        if all(bboxes[index] is not None for index in indices):
            output.append(indices)
            start = indices[-1] + 1
        else:
            start += 1
    return output


def target_size_stratum(area_fraction: float) -> str:
    """Fixed, dataset-independent bbox-area strata."""
    if not math.isfinite(area_fraction) or area_fraction < 0:
        return "UNKNOWN"
    if area_fraction < 0.001:
        return "TINY_LT_0P1_PERCENT"
    if area_fraction < 0.01:
        return "SMALL_0P1_TO_1_PERCENT"
    return "LARGE_GE_1_PERCENT"


def normalized_bbox_area(bbox: Iterable[float], width: int, height: int) -> float:
    values = tuple(float(value) for value in bbox)
    if len(values) != 4 or width <= 0 or height <= 0:
        raise ValueError("invalid bbox or frame geometry")
    _, _, box_width, box_height = values
    if box_width < 0 or box_height < 0:
        raise ValueError("negative bbox size")
    return box_width * box_height / (width * height)
