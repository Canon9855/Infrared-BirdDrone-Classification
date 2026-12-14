"""Sparse optical-flow descriptors used by the video experiments.

All D-series methods operate in original-image coordinates.  This is
intentional: computing flow after a frame-dependent crop/resize introduces
artificial translation and scale changes.
"""

from __future__ import annotations

import os

import cv2
import numpy as np


# Frozen formal target-context geometry shared by dataset and robustness code.
FORMAL_CROP_MARGIN = 1.3


def crop_target_context(image, bbox, margin=FORMAL_CROP_MARGIN):
    """Return a square target crop using the formal dataset semantics."""
    if bbox is None:
        return image
    x1, y1, x2, y2 = bbox
    height, width = image.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = x1 + bw // 2, y1 + bh // 2
    crop_w = int(bw * margin)
    crop_h = int(bh * margin)
    crop_size = max(crop_w, crop_h)
    x1_c = max(0, cx - crop_size // 2)
    y1_c = max(0, cy - crop_size // 2)
    x2_c = min(width, x1_c + crop_size)
    y2_c = min(height, y1_c + crop_size)
    if x2_c <= x1_c or y2_c <= y1_c or crop_size <= 0:
        return image
    cropped = image[y1_c:y2_c, x1_c:x2_c]
    return cropped if cropped.size else image


LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
)


def parse_yolo_labels(txt_path, img_shape):
    """Return every valid YOLO box as ``(class_id, x1, y1, x2, y2)``."""
    if not txt_path or not os.path.exists(txt_path):
        return []
    img_h, img_w = img_shape[:2]
    boxes = []
    with open(txt_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(float(parts[0]))
                x_c, y_c, width, height = map(float, parts[1:5])
            except ValueError:
                continue
            x1 = max(0, int(round((x_c - width / 2) * img_w)))
            y1 = max(0, int(round((y_c - height / 2) * img_h)))
            x2 = min(img_w, int(round((x_c + width / 2) * img_w)))
            y2 = min(img_h, int(round((y_c + height / 2) * img_h)))
            if x2 > x1 and y2 > y1:
                boxes.append((class_id, x1, y1, x2, y2))
    return boxes


def parse_yolo_label(txt_path, img_shape):
    """Backward-compatible single-target label reader."""
    boxes = parse_yolo_labels(txt_path, img_shape)
    if not boxes:
        return None, None
    class_id, x1, y1, x2, y2 = boxes[0]
    return (x1, y1, x2, y2), class_id


def _points_in_box(points, box):
    x1, y1, x2, y2 = box
    return ((points[:, 0] >= x1) & (points[:, 0] < x2) &
            (points[:, 1] >= y1) & (points[:, 1] < y2))


def _scaled_box(box, factor, image_shape):
    x1, y1, x2, y2 = box
    height, width = image_shape[:2]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w, half_h = (x2 - x1) * factor / 2.0, (y2 - y1) * factor / 2.0
    return (max(0, int(cx - half_w)), max(0, int(cy - half_h)),
            min(width, int(np.ceil(cx + half_w))),
            min(height, int(np.ceil(cy + half_h))))


def _lk_tracks(prev_gray, curr_gray, mask, max_corners):
    corners = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=max_corners, qualityLevel=0.01,
        minDistance=5, mask=mask,
    )
    if corners is None:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, corners, None, **LK_PARAMS
    )
    if next_points is None or status is None:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    keep = status.reshape(-1) == 1
    return corners.reshape(-1, 2)[keep], next_points.reshape(-1, 2)[keep]


def summarize_displacements(displacement, feat_dim=17):
    """Convert 2-D displacement vectors into the existing 17-D descriptor."""
    if displacement is None or len(displacement) == 0:
        return np.zeros(feat_dim, dtype=np.float32)
    displacement = np.asarray(displacement, dtype=np.float32)
    finite = np.isfinite(displacement).all(axis=1)
    displacement = displacement[finite]
    if not len(displacement):
        return np.zeros(feat_dim, dtype=np.float32)
    magnitudes = np.linalg.norm(displacement, axis=1)
    angles = np.arctan2(displacement[:, 1], displacement[:, 0])
    magnitude_stats = [
        np.mean(magnitudes), np.std(magnitudes), np.median(magnitudes),
        np.percentile(magnitudes, 25), np.percentile(magnitudes, 75),
    ]
    if len(angles) >= 2 and np.ptp(angles) > 1e-6:
        entropy_hist, _ = np.histogram(
            angles, bins=4, range=(-np.pi, np.pi), weights=magnitudes
        )
        entropy_hist = entropy_hist / (entropy_hist.sum() + 1e-6)
        entropy = -np.sum(entropy_hist * np.log(entropy_hist + 1e-6))
    else:
        entropy = 0.0
    direction_hist, _ = np.histogram(
        angles, bins=8, range=(-np.pi, np.pi), weights=magnitudes
    )
    mean_sin = float(np.mean(np.sin(angles)))
    mean_cos = float(np.mean(np.cos(angles)))
    circular_mean = np.arctan2(mean_sin, mean_cos)
    resultant_length = np.hypot(mean_sin, mean_cos)
    circular_variance = 1.0 - resultant_length
    feature = np.concatenate([
        magnitude_stats,
        [circular_mean, circular_variance, resultant_length, entropy],
        direction_hist,
    ]).astype(np.float32)
    if len(feature) < feat_dim:
        feature = np.pad(feature, (0, feat_dim - len(feature)))
    return feature[:feat_dim]


def compute_lk_optical_flow(prev_gray, curr_gray, bbox, feat_dim=17):
    """Legacy C2 descriptor calculated inside an already cropped frame."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return np.zeros(feat_dim, dtype=np.float32)
    previous = prev_gray[y1:y2, x1:x2]
    current = curr_gray[y1:y2, x1:x2]
    mask = np.full(previous.shape, 255, dtype=np.uint8)
    old, new = _lk_tracks(previous, current, mask, 50)
    return summarize_displacements(new - old, feat_dim)


def compute_target_residual_flow(prev_bgr, curr_bgr, prev_bbox, curr_bbox,
                                 all_prev_boxes=(), method="d1", feat_dim=17,
                                 inner_scale=1.5, outer_scale=3.0,
                                 diagnostics=None, quality=None):
    """Compute D1/D2a/D2b/D3 motion in original-image coordinates.

    D1 uses target-region LK. D2a subtracts median background translation.
    D2b subtracts a RANSAC affine background model. D3 additionally divides
    residual displacement by the mean target-box diagonal of the frame pair.
    """
    if quality is not None:
        quality.clear()
        quality.update({
            "bbox_valid": 0.0,
            "target_support": 0.0,
            "background_support": 0.0,
            "ransac_inlier_ratio": 0.0,
            "residual_consistency": 0.0,
            "model_success": 0.0,
            "feature_nonzero": 0.0,
        })
    if diagnostics is not None:
        diagnostics["pairs"] = diagnostics.get("pairs", 0) + 1
    if prev_bbox is None or curr_bbox is None:
        if diagnostics is not None:
            diagnostics["zero_target_pairs"] = diagnostics.get("zero_target_pairs", 0) + 1
            diagnostics["zero_feature_pairs"] = diagnostics.get("zero_feature_pairs", 0) + 1
        return np.zeros(feat_dim, dtype=np.float32)
    if quality is not None:
        quality["bbox_valid"] = 1.0
    previous = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    current = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    target_mask = np.zeros(previous.shape, dtype=np.uint8)
    x1, y1, x2, y2 = prev_bbox
    target_mask[y1:y2, x1:x2] = 255
    target_old, target_new = _lk_tracks(previous, current, target_mask, 100)
    if diagnostics is not None:
        diagnostics["target_points"] = diagnostics.get("target_points", 0) + len(target_old)
    if quality is not None:
        quality["target_support"] = min(1.0, len(target_old) / 20.0)
    if not len(target_old):
        if diagnostics is not None:
            diagnostics["zero_target_pairs"] = diagnostics.get("zero_target_pairs", 0) + 1
            diagnostics["zero_feature_pairs"] = diagnostics.get("zero_feature_pairs", 0) + 1
        return np.zeros(feat_dim, dtype=np.float32)
    residual = target_new - target_old

    if method in {"d2a", "d2b", "d3", "d4"}:
        inner = _scaled_box(prev_bbox, inner_scale, previous.shape)
        outer = _scaled_box(prev_bbox, outer_scale, previous.shape)
        background_mask = np.zeros(previous.shape, dtype=np.uint8)
        ox1, oy1, ox2, oy2 = outer
        background_mask[oy1:oy2, ox1:ox2] = 255
        ix1, iy1, ix2, iy2 = inner
        background_mask[iy1:iy2, ix1:ix2] = 0
        # Exclude all annotated objects and a safety margin around each one.
        for box in all_prev_boxes:
            excluded = _scaled_box(box, inner_scale, previous.shape)
            ex1, ey1, ex2, ey2 = excluded
            background_mask[ey1:ey2, ex1:ex2] = 0
        bg_old, bg_new = _lk_tracks(previous, current, background_mask, 250)
        if diagnostics is not None:
            diagnostics["background_points"] = diagnostics.get("background_points", 0) + len(bg_old)
        if quality is not None:
            quality["background_support"] = min(1.0, len(bg_old) / 50.0)
        bg_delta = bg_new - bg_old
        if len(bg_delta):
            if method == "d2a":
                residual = residual - np.median(bg_delta, axis=0)
                if quality is not None:
                    quality["model_success"] = 1.0
            else:
                affine = None
                inliers = None
                if len(bg_old) >= 3:
                    if diagnostics is not None:
                        diagnostics["ransac_attempts"] = diagnostics.get("ransac_attempts", 0) + 1
                    affine, inliers = cv2.estimateAffinePartial2D(
                        bg_old, bg_new, method=cv2.RANSAC,
                        ransacReprojThreshold=2.0, maxIters=1000,
                        confidence=0.99,
                    )
                if affine is not None:
                    if diagnostics is not None:
                        diagnostics["ransac_successes"] = diagnostics.get("ransac_successes", 0) + 1
                    predicted = cv2.transform(
                        target_old.reshape(1, -1, 2), affine
                    ).reshape(-1, 2)
                    residual = target_new - predicted
                    if quality is not None:
                        quality["model_success"] = 1.0
                        if inliers is not None and len(inliers):
                            quality["ransac_inlier_ratio"] = float(np.mean(inliers))
                else:
                    if diagnostics is not None:
                        diagnostics["translation_fallbacks"] = diagnostics.get("translation_fallbacks", 0) + 1
                    residual = residual - np.median(bg_delta, axis=0)
        elif diagnostics is not None:
            diagnostics["zero_background_pairs"] = diagnostics.get("zero_background_pairs", 0) + 1
            diagnostics["uncompensated_pairs"] = diagnostics.get("uncompensated_pairs", 0) + 1

    if method in {"d3", "d4"}:
        def diagonal(box):
            return np.hypot(box[2] - box[0], box[3] - box[1])
        scale = max(2.0, (diagonal(prev_bbox) + diagonal(curr_bbox)) / 2.0)
        residual = residual / scale
    if quality is not None and len(residual):
        magnitudes = np.linalg.norm(residual, axis=1)
        median = float(np.median(magnitudes))
        mad = float(np.median(np.abs(magnitudes - median)))
        quality["residual_consistency"] = 1.0 / (1.0 + mad)
    feature = summarize_displacements(residual, feat_dim)
    if quality is not None:
        quality["feature_nonzero"] = float(bool(np.any(feature)))
    if diagnostics is not None and not np.any(feature):
        diagnostics["zero_feature_pairs"] = diagnostics.get("zero_feature_pairs", 0) + 1
    return feature
