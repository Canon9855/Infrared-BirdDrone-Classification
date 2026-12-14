"""Run the train-only, model-free CTCI V1.1 operator preexecution audit."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from config import video_config
from ctci_operators_v1_1 import (
    CANVAS_SIZE,
    assign_source_group_folds,
    canonicalize_frame,
    iter_donor_mapping,
    make_views,
    prepare_clean_crop,
    select_donor,
)
from split_utils import natural_key
from utils_optical import parse_yolo_labels


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "experiments/stage7_ctci_v1_1"
SPEC = STAGE / "CTCI_OPERATOR_SPEC_V1_1.json"
AUTHORITY = STAGE / "CTCI_IMPLEMENTATION_AND_OPERATOR_AUTHORITY_V1_1.json"
PROTOCOL = STAGE / "CTCI_RESEARCH_PREREGISTRATION_V1_1.json"
ACTIVE = STAGE / "CTCI_ACTIVE_IR_TRAIN_VAL_V1_1.csv"
WINDOWS = ROOT / "data/audit_working/07_verified_manifest/screening_train_val_only/verified_windows_train_val_only.csv"
MANIFEST = ROOT / "data/audit_working/07_verified_manifest/screening_train_val_only/verified_screening_train_val_only_v1.json"
OUTPUT = STAGE / "operator_preexecution_v1_1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"refusing empty table: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_contract() -> tuple[dict, dict, dict, list[dict], dict]:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    authority = json.loads(AUTHORITY.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if spec.get("status") != "FROZEN_BEFORE_OPERATOR_IMPLEMENTATION_AND_CTCI_OUTCOMES":
        raise RuntimeError("operator specification is not frozen")
    if authority.get("status") != "AUTHORIZED_IMPLEMENTATION_AND_PREEXECUTION_AUDIT_ONLY":
        raise RuntimeError("implementation authority is not active")
    if sha256(PROTOCOL) != spec["parent_protocol"]["sha256"]:
        raise RuntimeError("parent protocol hash mismatch")
    if sha256(SPEC) != authority["operator_spec"]["sha256"]:
        raise RuntimeError("operator spec hash mismatch")
    if sha256(ACTIVE) != spec["data_scope"]["active_ir_manifest_sha256"] or sha256(WINDOWS) != spec["data_scope"]["window_manifest_sha256"]:
        raise RuntimeError("frozen data identity mismatch")
    active = read_csv(ACTIVE)
    active_by_key = {(row["class"], row["sequence"]): row for row in active}
    if any(row["modality"] != "IR_CONFIRMED" for row in active):
        raise RuntimeError("non-IR sequence in active manifest")
    windows = [row for row in read_csv(WINDOWS) if row["split"] == "train"]
    if len(windows) != 5986 or any((row["class"], row["sequence"]) not in active_by_key for row in windows):
        raise RuntimeError("train window identity mismatch")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if set(manifest["metadata"].get("sealed_splits", [])) != {"train", "val"}:
        raise RuntimeError("train/validation manifest is not physically sealed")
    return spec, authority, protocol, windows, manifest


def reference_canonicalize(image: np.ndarray) -> np.ndarray:
    resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0, 1.0)
    quantized = ((gray >> 2) << 2).astype(np.uint8)
    return np.stack([quantized, quantized, quantized], axis=-1)


class WindowAssets:
    def __init__(self, windows: list[dict], manifest: dict):
        self.rows = {row["window_id"]: row for row in windows}
        self.label_root = Path(manifest["metadata"]["verified_label_root"])
        self.roots = {"bird": Path(video_config.bird_root), "drone": Path(video_config.drone_root)}
        self.names = {}
        for class_name, sequence in sorted({(row["class"], row["sequence"]) for row in windows}):
            directory = self.roots[class_name] / "images" / sequence
            names = sorted(
                [path.name for path in directory.iterdir() if path.suffix.lower() in {".jpg", ".png"}],
                key=natural_key,
            )
            self.names[(class_name, sequence)] = names

    def frame(self, window_id: str, offset: int):
        row = self.rows[window_id]
        class_name, sequence = row["class"], row["sequence"]
        index = int(row["start_index"]) + int(offset)
        name = self.names[(class_name, sequence)][index]
        image_path = self.roots[class_name] / "images" / sequence / name
        label_path = self.label_root / class_name / sequence / f"{Path(name).stem}.txt"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or not label_path.is_file():
            raise RuntimeError(f"missing train-only frame asset: {window_id}/{offset}")
        parsed = parse_yolo_labels(str(label_path), image.shape)
        boxes = [tuple(item[1:]) for item in parsed]
        if not boxes:
            raise RuntimeError(f"missing verified bbox: {window_id}/{offset}")
        return image, boxes, image_path, label_path


def mapping_row_text(row: dict) -> bytes:
    fields = ("fold_id", "role", "recipient_window_id", "recipient_source_group", "frame_index", "donor_source_group", "donor_window_id", "donor_frame_index")
    return ("\0".join(str(row[key]) for key in fields) + "\n").encode("utf-8")


def write_and_verify_mapping(windows: list[dict], assignments: dict) -> tuple[int, str]:
    path = OUTPUT / "donor_mapping.csv.gz"
    fields = ["fold_id", "role", "recipient_window_id", "recipient_source_group", "frame_index", "donor_source_group", "donor_window_id", "donor_frame_index"]
    digest_one, row_count = hashlib.sha256(), 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for role in ("training", "outer_diagnostic"):
            for row in iter_donor_mapping(windows, assignments, role):
                if row["recipient_source_group"] == row["donor_source_group"] or row["recipient_window_id"] == row["donor_window_id"]:
                    raise RuntimeError("invalid same-source donor mapping")
                writer.writerow(row)
                digest_one.update(mapping_row_text(row))
                row_count += 1
    digest_two = hashlib.sha256()
    repeated_count = 0
    for role in ("training", "outer_diagnostic"):
        for row in iter_donor_mapping(windows, assignments, role):
            digest_two.update(mapping_row_text(row))
            repeated_count += 1
    if repeated_count != row_count or digest_two.digest() != digest_one.digest():
        raise RuntimeError("donor mapping is not deterministic")
    return row_count, digest_one.hexdigest().upper()


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    scores = []
    for class_id in (0, 1):
        tp = int(np.sum((labels == class_id) & (predictions == class_id)))
        fp = int(np.sum((labels != class_id) & (predictions == class_id)))
        fn = int(np.sum((labels == class_id) & (predictions != class_id)))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(scores))


def fill_only_probe(feature_rows: list[dict]) -> dict:
    feature_names = ("fill_mean", "fill_std", "fill_min", "fill_max", "fill_q25", "fill_q50", "fill_q75")
    labels, predictions, fold_metrics = [], [], []
    for fold in range(5):
        train = [row for row in feature_rows if int(row["fold_id"]) != fold]
        held = [row for row in feature_rows if int(row["fold_id"]) == fold]
        x_train = np.asarray([[float(row[key]) for key in feature_names] for row in train], dtype=np.float64)
        y_train = np.asarray([int(row["label"]) for row in train])
        x_held = np.asarray([[float(row[key]) for key in feature_names] for row in held], dtype=np.float64)
        y_held = np.asarray([int(row["label"]) for row in held])
        mean, scale = x_train.mean(axis=0), x_train.std(axis=0)
        scale[scale < 1e-12] = 1.0
        x_train, x_held = (x_train - mean) / scale, (x_held - mean) / scale
        centroids = np.stack([x_train[y_train == class_id].mean(axis=0) for class_id in (0, 1)])
        distances = ((x_held[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        predicted = distances.argmin(axis=1)
        fold_metrics.append({"fold_id": fold, "windows": len(held), "macro_f1": macro_f1(y_held, predicted)})
        labels.extend(y_held.tolist())
        predictions.extend(predicted.tolist())
    score = macro_f1(np.asarray(labels), np.asarray(predictions))
    maximum_fold_score = max(item["macro_f1"] for item in fold_metrics)
    passes = score < 0.60 and maximum_fold_score < 0.60
    return {
        "status": "PASS_FILL_ONLY_SHORTCUT_GATE" if passes else "REVIEW_REQUIRED_FILL_ONLY_SHORTCUT_GATE",
        "classifier": "deterministic_z_scored_nearest_class_centroid",
        "feature_names": list(feature_names),
        "split": "train_only_five_fold_source_group_disjoint",
        "window_count": len(feature_rows),
        "pooled_macro_f1": score,
        "maximum_fold_macro_f1": maximum_fold_score,
        "threshold_strictly_less_than": 0.60,
        "parent_rule": "pooled and every held-out fold Macro-F1 must each be strictly below 0.60",
        "folds": fold_metrics,
        "ctci_training_blocked": not passes,
        "classification_checkpoint_accessed": False,
        "validation_accessed": False,
        "test_accessed": False,
    }


def run() -> dict:
    if OUTPUT.exists():
        raise RuntimeError(f"immutable preexecution output already exists: {OUTPUT}")
    spec, authority, protocol, windows, manifest = load_contract()
    OUTPUT.mkdir(parents=True)
    started = time.time()
    write_json(OUTPUT / "status.json", {
        "status": "RUNNING", "started_unix": started, "stage": "fold_and_mapping_audit",
        "ctci_training_started": False, "classification_checkpoint_accessed": False,
        "validation_accessed": False, "test_accessed": False,
    })
    try:
        assignments = assign_source_group_folds(windows)
        fold_rows = [
            {"class": key[0], "source_group": key[1], "fold_id": fold}
            for key, fold in sorted(assignments.items())
        ]
        write_csv(OUTPUT / "fold_assignments.csv", fold_rows)
        mapping_count, mapping_identity = write_and_verify_mapping(windows, assignments)
        if mapping_count != spec["preexecution_audit"]["expected_total_mapping_rows"]:
            raise RuntimeError(f"mapping row count mismatch: {mapping_count}")

        write_json(OUTPUT / "status.json", {
            "status": "RUNNING", "started_unix": started, "stage": "train_only_fill_and_physical_audit",
            "mapping_rows": mapping_count, "ctci_training_started": False,
            "classification_checkpoint_accessed": False, "validation_accessed": False, "test_accessed": False,
        })
        assets = WindowAssets(windows, manifest)
        def compute_fill_row(row):
            fills = []
            for offset in range(16):
                image, boxes, _, _ = assets.frame(row["window_id"], offset)
                clean, _, _ = prepare_clean_crop(image, boxes)
                fills.append(int(np.floor(float(np.median(clean)))))
            values = np.asarray(fills, dtype=np.float64)
            return {
                "window_id": row["window_id"], "class": row["class"], "label": row["label"],
                "source_group": row["source_group"], "fold_id": assignments[(row["class"], row["source_group"])],
                "fill_mean": float(values.mean()), "fill_std": float(values.std()),
                "fill_min": float(values.min()), "fill_max": float(values.max()),
                "fill_q25": float(np.percentile(values, 25)), "fill_q50": float(np.percentile(values, 50)),
                "fill_q75": float(np.percentile(values, 75)),
            }

        ordered_windows = sorted(windows, key=lambda item: item["window_id"])
        fill_rows = []
        workers = min(8, max(1, os.cpu_count() or 1))
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for number, feature_row in enumerate(executor.map(compute_fill_row, ordered_windows), 1):
                fill_rows.append(feature_row)
                if number % 250 == 0:
                    write_json(OUTPUT / "status.json", {
                        "status": "RUNNING", "started_unix": started, "stage": "train_only_fill_and_physical_audit",
                        "fill_windows_complete": number, "fill_windows_total": len(windows), "fill_workers": workers,
                        "mapping_rows": mapping_count, "ctci_training_started": False,
                        "classification_checkpoint_accessed": False, "validation_accessed": False, "test_accessed": False,
                    })
        write_csv(OUTPUT / "fill_only_features.csv", fill_rows)
        fill_probe = fill_only_probe(fill_rows)
        write_json(OUTPUT / "fill_only_probe.json", fill_probe)

        by_group = defaultdict(list)
        for row in windows:
            by_group[(row["class"], row["source_group"])].append(row)
        physical_windows = []
        for key, rows in sorted(by_group.items()):
            ranked = sorted(rows, key=lambda row: hashlib.sha256(
                f"{row['window_id']}\0ctci_v1_1_physical_audit".encode("utf-8")
            ).hexdigest())
            physical_windows.extend(ranked[:3])
        physical_rows, failures = [], []
        window_by_id = {row["window_id"]: row for row in windows}
        for recipient in physical_windows:
            own_fold = assignments[(recipient["class"], recipient["source_group"])]
            audit_fold = (own_fold + 1) % 5
            partition = [row for row in windows if assignments[(row["class"], row["source_group"])] != audit_fold]
            for offset in (0, 7, 15):
                donor_group, donor_window_id = select_donor(
                    recipient["window_id"], recipient["source_group"], offset, audit_fold, partition
                )
                donor = window_by_id[donor_window_id]
                recipient_image, recipient_boxes, recipient_path, _ = assets.frame(recipient["window_id"], offset)
                donor_image, donor_boxes, donor_path, _ = assets.frame(donor_window_id, offset)
                views = make_views(recipient_image, recipient_boxes, donor_image, donor_boxes)
                target = views["recipient_crop_boxes"][0]
                x1, y1, x2, y2 = target
                target_mask = np.zeros((224, 224), dtype=bool)
                target_mask[y1:y2, x1:x2] = True
                checks = {
                    "canonical_reference_identity": bool(np.array_equal(canonicalize_frame(recipient_image), reference_canonicalize(recipient_image))),
                    "recipient_target_suppressed_identity": bool(np.array_equal(views["clean"][target_mask], views["target_preserved_context_suppressed"][target_mask])),
                    "recipient_target_counterfactual_identity": bool(np.array_equal(views["clean"][target_mask], views["counterfactual_context"][target_mask])),
                    "suppressed_outside_fill_identity": bool(np.all(views["target_preserved_context_suppressed"][~target_mask] == views["recipient_fill"])),
                    "donor_scrub_identity": bool(np.all(views["donor_scrubbed"][views["donor_scrub_mask"]] == views["donor_fill"])),
                    "counterfactual_outside_identity": bool(np.array_equal(views["counterfactual_context"][~target_mask], views["donor_scrubbed"][~target_mask])),
                    "different_source_group": donor_group != recipient["source_group"],
                    "different_window": donor_window_id != recipient["window_id"],
                    "train_only": recipient["split"] == "train" and donor["split"] == "train",
                }
                passed = all(checks.values())
                if not passed:
                    failures.append({"window_id": recipient["window_id"], "frame_index": offset, "checks": checks})
                physical_rows.append({
                    "recipient_window_id": recipient["window_id"], "recipient_source_group": recipient["source_group"],
                    "audit_fold": audit_fold, "frame_index": offset, "donor_window_id": donor_window_id,
                    "donor_source_group": donor_group, "recipient_image_sha256": sha256(recipient_path),
                    "donor_image_sha256": sha256(donor_path), "recipient_fill": views["recipient_fill"],
                    "donor_fill": views["donor_fill"], "donor_box_count": len(views["donor_crop_boxes"]),
                    **{key: str(value).lower() for key, value in checks.items()}, "passed": str(passed).lower(),
                })
        write_csv(OUTPUT / "physical_diagnostics.csv", physical_rows)
        implementation_pass = not failures and mapping_count == 478880
        overall_pass = implementation_pass and fill_probe["status"] == "PASS_FILL_ONLY_SHORTCUT_GATE"
        review_required = implementation_pass and not overall_pass
        aggregate = {
            "status": (
                "PASS_CTCI_OPERATOR_PREEXECUTION" if overall_pass else
                "IMPLEMENTATION_PASS_FILL_SHORTCUT_REVIEW_REQUIRED" if review_required else
                "FAIL_CTCI_OPERATOR_PREEXECUTION"
            ),
            "operator_implementation_status": "PASS" if implementation_pass else "FAIL",
            "fill_only_gate_status": fill_probe["status"],
            "ctci_training_blocked": not overall_pass,
            "train_windows": len(windows),
            "train_source_groups": len(assignments),
            "fold_source_group_counts": dict(sorted(Counter(assignments.values()).items())),
            "mapping_rows": mapping_count,
            "mapping_identity_sha256": mapping_identity,
            "mapping_repeat_identity": True,
            "physical_sample_windows": len(physical_windows),
            "physical_sample_frames": len(physical_rows),
            "physical_failure_count": len(failures),
            "fill_only_pooled_macro_f1": fill_probe["pooled_macro_f1"],
            "fill_only_maximum_fold_macro_f1": fill_probe["maximum_fold_macro_f1"],
            "fill_only_threshold": 0.60,
            "classification_checkpoint_accessed": False,
            "ctci_model_forward_executed": False,
            "ctci_training_started": False,
            "validation_accessed": False,
            "test_accessed": False,
        }
        write_json(OUTPUT / "aggregate_operator_audit.json", aggregate)
        completion = {
            "status": (
                "PASS_PREEXECUTION_COMPLETE_AWAITING_EXTERNAL_REVIEW" if overall_pass else
                "COMPLETE_FILL_SHORTCUT_REVIEW_REQUIRED_CTCI_TRAINING_BLOCKED" if review_required else
                "FAIL_PREEXECUTION_CTCI_TRAINING_BLOCKED"
            ),
            "completed_unix": time.time(), "elapsed_seconds": time.time() - started,
            "output_hashes": {path.name: sha256(path) for path in sorted(OUTPUT.iterdir()) if path.is_file() and path.name not in {"status.json", "completion.json"}},
            "next_action": "external review then separate screening execution gate" if overall_pass else "independent review of fold-specific fill shortcut; no CTCI training authority",
            "screening_execution_authorized": False, "training_authorized": False,
            "validation_confirmation_authorized": False, "final_test_authorized": False,
            "test_accessed": False,
        }
        write_json(OUTPUT / "completion.json", completion)
        write_json(OUTPUT / "status.json", {
            "status": "COMPLETE", "outcome": aggregate["status"], "completed_unix": time.time(),
            "ctci_training_started": False, "classification_checkpoint_accessed": False,
            "validation_accessed": False, "test_accessed": False,
        })
        return {"aggregate": aggregate, "completion": completion}
    except Exception as exc:
        write_json(OUTPUT / "status.json", {
            "status": "FAILED", "error": str(exc), "failed_unix": time.time(),
            "ctci_training_started": False, "classification_checkpoint_accessed": False,
            "validation_accessed": False, "test_accessed": False,
        })
        raise


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
