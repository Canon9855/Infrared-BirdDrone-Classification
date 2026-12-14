"""Frozen CTCI V1.1 view, fold, and donor-mapping operators."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import cv2
import numpy as np


CANVAS_SIZE = 256
MODEL_SIZE = 224
CONTEXT_MARGIN = 1.3
FOLD_PROTOCOL_TEXT = "ctci_context_robust_ir_microtarget_classification_v1_1"
GROUP_SEED_TEXT = "ctci_v1_1_context_donor_group"
WINDOW_SEED_TEXT = "ctci_v1_1_context_donor_window"


def digest_integer(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big", signed=False)


def canonicalize_frame(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy array")
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 1:
        bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        bgr = image
    else:
        raise ValueError(f"unsupported image shape: {image.shape}")
    resized = cv2.resize(bgr, (CANVAS_SIZE, CANVAS_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0, 1.0)
    quantized = ((gray >> 2) << 2).astype(np.uint8)
    return np.repeat(quantized[:, :, None], 3, axis=2)


def project_boxes_to_canvas(boxes, source_shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    source_h, source_w = map(int, source_shape)
    if source_h <= 0 or source_w <= 0:
        raise ValueError("source dimensions must be positive")
    projected = []
    for box in boxes:
        if len(box) != 4:
            raise ValueError("boxes must be xyxy")
        x1, y1, x2, y2 = map(float, box)
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            continue
        xa = max(0, min(CANVAS_SIZE, math.floor(x1 * CANVAS_SIZE / source_w)))
        xb = max(0, min(CANVAS_SIZE, math.ceil(x2 * CANVAS_SIZE / source_w)))
        ya = max(0, min(CANVAS_SIZE, math.floor(y1 * CANVAS_SIZE / source_h)))
        yb = max(0, min(CANVAS_SIZE, math.ceil(y2 * CANVAS_SIZE / source_h)))
        if xb > xa and yb > ya:
            projected.append((xa, ya, xb, yb))
    if not projected:
        raise ValueError("no valid box after canonical projection")
    return projected


def context_crop_bounds(target_box, margin: float = CONTEXT_MARGIN) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(float, target_box)
    if x2 <= x1 or y2 <= y1 or margin < 1.0:
        raise ValueError("invalid target box or context margin")
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width, height = (x2 - x1) * margin, (y2 - y1) * margin
    xa = max(0, min(CANVAS_SIZE - 1, math.floor(cx - width / 2.0)))
    xb = max(xa + 1, min(CANVAS_SIZE, math.ceil(cx + width / 2.0)))
    ya = max(0, min(CANVAS_SIZE - 1, math.floor(cy - height / 2.0)))
    yb = max(ya + 1, min(CANVAS_SIZE, math.ceil(cy + height / 2.0)))
    return xa, ya, xb, yb


def project_boxes_to_crop(boxes, crop_bounds) -> list[tuple[int, int, int, int]]:
    crop_x1, crop_y1, crop_x2, crop_y2 = map(int, crop_bounds)
    crop_w, crop_h = crop_x2 - crop_x1, crop_y2 - crop_y1
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("empty crop")
    projected = []
    for x1, y1, x2, y2 in boxes:
        ix1, iy1 = max(x1, crop_x1), max(y1, crop_y1)
        ix2, iy2 = min(x2, crop_x2), min(y2, crop_y2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        xa = max(0, min(MODEL_SIZE, math.floor((ix1 - crop_x1) * MODEL_SIZE / crop_w)))
        xb = max(0, min(MODEL_SIZE, math.ceil((ix2 - crop_x1) * MODEL_SIZE / crop_w)))
        ya = max(0, min(MODEL_SIZE, math.floor((iy1 - crop_y1) * MODEL_SIZE / crop_h)))
        yb = max(0, min(MODEL_SIZE, math.ceil((iy2 - crop_y1) * MODEL_SIZE / crop_h)))
        if xb > xa and yb > ya:
            projected.append((xa, ya, xb, yb))
    return projected


def prepare_clean_crop(image: np.ndarray, boxes) -> tuple[np.ndarray, list[tuple[int, int, int, int]], tuple[int, int, int, int]]:
    canonical = canonicalize_frame(image)
    canonical_boxes = project_boxes_to_canvas(boxes, image.shape[:2])
    bounds = context_crop_bounds(canonical_boxes[0])
    x1, y1, x2, y2 = bounds
    clean = cv2.resize(canonical[y1:y2, x1:x2], (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)
    crop_boxes = project_boxes_to_crop(canonical_boxes, bounds)
    if not crop_boxes:
        raise ValueError("recipient target disappeared in crop projection")
    return clean, crop_boxes, bounds


def scalar_median_uint8(values: np.ndarray) -> int:
    if values.size == 0:
        raise ValueError("cannot take median of empty values")
    return int(math.floor(float(np.median(values))))


def target_preserved_context_suppressed(clean: np.ndarray, target_box) -> tuple[np.ndarray, int]:
    if clean.shape != (MODEL_SIZE, MODEL_SIZE, 3) or clean.dtype != np.uint8:
        raise ValueError("clean crop must be uint8 224x224x3")
    x1, y1, x2, y2 = map(int, target_box)
    if not (0 <= x1 < x2 <= MODEL_SIZE and 0 <= y1 < y2 <= MODEL_SIZE):
        raise ValueError("invalid target crop box")
    fill = scalar_median_uint8(clean)
    output = np.full_like(clean, fill)
    output[y1:y2, x1:x2] = clean[y1:y2, x1:x2]
    return output, fill


def scrub_donor_targets(donor_clean: np.ndarray, donor_boxes) -> tuple[np.ndarray, int, np.ndarray]:
    if donor_clean.shape != (MODEL_SIZE, MODEL_SIZE, 3) or donor_clean.dtype != np.uint8:
        raise ValueError("donor crop must be uint8 224x224x3")
    mask = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=bool)
    for x1, y1, x2, y2 in donor_boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(MODEL_SIZE, int(x2)), min(MODEL_SIZE, int(y2))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    outside = donor_clean[~mask]
    fill = scalar_median_uint8(outside if outside.size else donor_clean)
    scrubbed = donor_clean.copy()
    scrubbed[mask] = fill
    return scrubbed, fill, mask


def counterfactual_context(recipient_clean: np.ndarray, recipient_target_box, donor_clean: np.ndarray, donor_boxes):
    scrubbed, donor_fill, donor_mask = scrub_donor_targets(donor_clean, donor_boxes)
    x1, y1, x2, y2 = map(int, recipient_target_box)
    output = scrubbed.copy()
    output[y1:y2, x1:x2] = recipient_clean[y1:y2, x1:x2]
    return output, donor_fill, donor_mask, scrubbed


def make_views(recipient_image, recipient_boxes, donor_image, donor_boxes) -> dict:
    clean, recipient_crop_boxes, recipient_bounds = prepare_clean_crop(recipient_image, recipient_boxes)
    donor_clean, donor_crop_boxes, donor_bounds = prepare_clean_crop(donor_image, donor_boxes)
    suppressed, recipient_fill = target_preserved_context_suppressed(clean, recipient_crop_boxes[0])
    counterfactual, donor_fill, donor_mask, scrubbed = counterfactual_context(
        clean, recipient_crop_boxes[0], donor_clean, donor_crop_boxes
    )
    return {
        "clean": clean,
        "target_preserved_context_suppressed": suppressed,
        "counterfactual_context": counterfactual,
        "recipient_crop_boxes": recipient_crop_boxes,
        "donor_crop_boxes": donor_crop_boxes,
        "recipient_crop_bounds": recipient_bounds,
        "donor_crop_bounds": donor_bounds,
        "recipient_fill": recipient_fill,
        "donor_fill": donor_fill,
        "donor_scrub_mask": donor_mask,
        "donor_scrubbed": scrubbed,
    }


def assign_source_group_folds(windows: list[dict], folds: int = 5) -> dict[tuple[str, str], int]:
    if folds != 5:
        raise ValueError("CTCI V1.1 fixes exactly five folds")
    group_classes = {}
    for row in windows:
        key = row["source_group"]
        class_name = row["class"]
        if key in group_classes and group_classes[key] != class_name:
            raise ValueError(f"source group crosses classes: {key}")
        group_classes[key] = class_name
    assignments = {}
    for class_name in sorted(set(group_classes.values())):
        groups = [group for group, value in group_classes.items() if value == class_name]
        groups.sort(key=lambda group: (
            hashlib.sha256(f"{class_name}\0{group}\0{FOLD_PROTOCOL_TEXT}".encode("utf-8")).hexdigest(),
            group,
        ))
        for index, group in enumerate(groups):
            assignments[(class_name, group)] = index % folds
    return assignments


def donor_index(partition_windows: list[dict]) -> dict[str, list[str]]:
    by_group = defaultdict(list)
    for row in partition_windows:
        by_group[row["source_group"]].append(row["window_id"])
    return {group: sorted(window_ids) for group, window_ids in by_group.items()}


def select_donor_indexed(recipient_window_id: str, recipient_group: str, frame_index: int, fold_id: int, by_group: dict[str, list[str]]) -> tuple[str, str]:
    groups = sorted(group for group in by_group if group != recipient_group)
    if len(groups) < 1:
        raise ValueError("donor partition has no different source group")
    group_payload = f"{recipient_window_id}\0{frame_index}\0{fold_id}\0{GROUP_SEED_TEXT}"
    donor_group = groups[digest_integer(group_payload) % len(groups)]
    windows = by_group[donor_group]
    window_payload = f"{recipient_window_id}\0{frame_index}\0{fold_id}\0{donor_group}\0{WINDOW_SEED_TEXT}"
    donor_window = windows[digest_integer(window_payload) % len(windows)]
    return donor_group, donor_window


def select_donor(recipient_window_id: str, recipient_group: str, frame_index: int, fold_id: int, partition_windows: list[dict]) -> tuple[str, str]:
    return select_donor_indexed(
        recipient_window_id, recipient_group, frame_index, fold_id,
        donor_index(partition_windows),
    )


def iter_donor_mapping(windows: list[dict], assignments: dict[tuple[str, str], int], role: str):
    if role not in {"training", "outer_diagnostic"}:
        raise ValueError("role must be training or outer_diagnostic")
    ordered = sorted(windows, key=lambda row: row["window_id"])
    for fold_id in range(5):
        if role == "training":
            partition = [row for row in ordered if assignments[(row["class"], row["source_group"])] != fold_id]
        else:
            partition = [row for row in ordered if assignments[(row["class"], row["source_group"])] == fold_id]
        if len({row["source_group"] for row in partition}) < 2:
            raise ValueError(f"fold {fold_id} {role} has fewer than two source groups")
        by_group = donor_index(partition)
        for recipient in partition:
            for frame_index in range(16):
                donor_group, donor_window = select_donor_indexed(
                    recipient["window_id"], recipient["source_group"], frame_index, fold_id, by_group
                )
                yield {
                    "fold_id": fold_id,
                    "role": role,
                    "recipient_window_id": recipient["window_id"],
                    "recipient_source_group": recipient["source_group"],
                    "frame_index": frame_index,
                    "donor_source_group": donor_group,
                    "donor_window_id": donor_window,
                    "donor_frame_index": frame_index,
                }
