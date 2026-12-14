"""Single-use P8 E4 held-out runner.

No sealed sample is opened until a separately issued project-owner authority has
passed every binding check and an irreversible execution record has been made.
Development rehearsal is the only operation available without that authority.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import scipy
import torch
import torchvision

from external_16frame_interface_v1 import annotated_windows
from external_baseline_v1 import target_only_frame
from p8_e4_frozen_interface_v1 import (
    CHECKPOINTS,
    MODEL_CONFIGURATIONS,
    OUTPUT_COLUMNS,
    SEEDS,
    condition_identity_sha256,
    load_frozen_model,
)
from p8_e4_statistics_v1 import condition_metrics, paired_source_group_bootstrap
from run_p4_1_sampler_screening_v1 import JointCache, ROOT
from run_p6_2_robustness_v1 import CONDITIONS, apply_condition


FREEZE = ROOT / "experiments/stage23_p8_e4_freeze_v1"
RUNNER_STAGE = ROOT / "experiments/stage24_p8_e4_runner_v1_2"
GATE = RUNNER_STAGE / "P8_E4_RUNNER_GATE_CANDIDATE_V1.json"
CHECKPOINT_MANIFEST = FREEZE / "P8_E4_CHECKPOINT_IDENTITY_MANIFEST_V1.json"
TEST_IDENTITY = FREEZE / "P8_E4_TEST_SOURCE_IDENTITY_FREEZE_V1.json"
STATISTICS_FREEZE = FREEZE / "P8_E4_INFERENCE_STATISTICS_FREEZE_V1.json"
OUTPUT_SCHEMA = FREEZE / "P8_E4_OUTPUT_SCHEMA_V1.json"
EXTERNAL_MANIFEST = ROOT / "experiments/stage11_route1_p0_p1_v1/p1/external_dataset_manifest.csv"
LAT_SPLIT = ROOT / "data/audit_working/07_verified_manifest/verified_conservative_split_seed20260716_v2.json"
FINAL_OUTPUT = ROOT / "experiments/stage24_p8_e4_final_test_single_use_v1"
BATCH_SIZE = 64


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def canonical_sha256(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError("refusing to write empty E4 predictions")
    if tuple(rows[0]) != OUTPUT_COLUMNS or any(tuple(row) != OUTPUT_COLUMNS for row in rows):
        raise RuntimeError("E4 prediction schema differs from the frozen 14-column order")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, path)


def read_prediction_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
            raise RuntimeError(f"sealed prediction schema mismatch: {path.name}")
        rows = list(reader)
    for row in rows:
        row["seed"] = int(row["seed"]); row["label"] = int(row["label"])
        row["prediction"] = int(row["prediction"])
        row["bird_probability"] = float(row["bird_probability"])
        row["drone_probability"] = float(row["drone_probability"])
    return rows


def _verify_file(item: dict) -> None:
    path = ROOT / item["path"]
    if not path.is_file() or path.stat().st_size != int(item["size_bytes"]) or sha256(path) != item["sha256"]:
        raise RuntimeError(f"bound file identity mismatch: {item['path']}")


def verify_gate_bindings() -> tuple[dict, dict]:
    """Verify code, manifests, checkpoints and environment without test data access."""
    gate = read_json(GATE)
    if gate.get("status") != "PASS_E4_RUNNER_REVIEW_CANDIDATE_EXECUTION_NOT_AUTHORIZED":
        raise RuntimeError("E4 runner gate is not the frozen review candidate")
    if gate.get("execution_authorized") is not False:
        raise RuntimeError("candidate gate must not grant owner authority")
    for item in gate.get("bound_files", []):
        _verify_file(item)
    decoder = gate.get("external_annotation_decoder", {})
    if importlib.metadata.version("mcos-decoder") != decoder.get("version"):
        raise RuntimeError("external annotation decoder version mismatch")
    for item in decoder.get("module_files", []):
        path = Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"external annotation decoder identity mismatch: {path.name}")
    runner = Path(__file__).resolve()
    if sha256(runner) != gate["runner"]["sha256"] or runner.stat().st_size != gate["runner"]["size_bytes"]:
        raise RuntimeError("runner self-identity mismatch")
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": scipy.__version__,
        "mcos-decoder": importlib.metadata.version("mcos-decoder"),
    }
    if environment != gate.get("runtime_environment"):
        raise RuntimeError("bound runtime dependency environment mismatch")
    checkpoint_hashes = _checkpoint_hashes()
    report = {
        "status": "PASS_E4_GATE_BINDINGS_AND_ENVIRONMENT_IDENTITY",
        "bound_file_count": len(gate.get("bound_files", [])),
        "checkpoint_count": len(checkpoint_hashes),
        "mcos_decoder_module_count": len(decoder.get("module_files", [])),
        "runtime_environment": environment,
        "runner_sha256": gate["runner"]["sha256"],
        "candidate_gate_sha256": sha256(GATE),
        "test_samples_or_labels_opened": False,
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
        "new_training_runs": 0,
    }
    return gate, report


def verify_gate_and_authority(authority_path: Path) -> tuple[dict, dict]:
    """Identity-only preflight. This function must run before any test loader."""
    if FINAL_OUTPUT.exists():
        raise RuntimeError("single-use E4 output already exists; authority cannot be reused")
    gate, _ = verify_gate_bindings()
    authority = read_json(authority_path)
    required = {
        "status": "AUTHORIZED_P8_E4_SINGLE_USE_FINAL_TEST_V1",
        "execution_authorized": True,
        "authorized_runs": 1,
        "single_use": True,
        "external_test_authorized": True,
        "lat_test_authorized": True,
        "lat_validation_authorized": False,
        "training_authorized": False,
        "post_hoc_rescue_authorized": False,
    }
    for key, expected in required.items():
        if authority.get(key) != expected:
            raise RuntimeError(f"authority field mismatch: {key}")
    if not authority.get("authorization_id") or str(authority["authorization_id"]).startswith("<"):
        raise RuntimeError("authority requires a non-placeholder authorization_id")
    if not authority.get("approved_by_project_owner") or str(authority["approved_by_project_owner"]).startswith("<"):
        raise RuntimeError("authority requires explicit project-owner approval identity")
    if authority.get("candidate_gate_sha256") != sha256(GATE):
        raise RuntimeError("authority does not bind this runner candidate gate")
    if authority.get("runner_sha256") != gate["runner"]["sha256"]:
        raise RuntimeError("authority does not bind this runner")
    if authority.get("scientific_protocol_sha256") != sha256(STATISTICS_FREEZE):
        raise RuntimeError("authority does not bind the frozen scientific protocol")
    return gate, authority


def validate_prediction_matrix(
    rows: list[dict],
    *,
    expected_model: str,
    expected_seed: int,
    expected_dataset: str,
    expected_split: str,
    expected_checkpoint_sha256: str,
    expected_records: list[dict],
    frozen_source_groups: set[str],
) -> dict:
    """Fail closed on an incomplete, duplicated or identity-inconsistent matrix."""
    condition_names = tuple(item["name"] for item in CONDITIONS)
    if len(condition_names) != 11 or len(set(condition_names)) != len(condition_names):
        raise RuntimeError("frozen condition identity is invalid")
    if not rows or any(tuple(row) != OUTPUT_COLUMNS for row in rows):
        raise RuntimeError("prediction matrix does not use the exact frozen 14-column schema")
    expected = {}
    for item in expected_records:
        record_id = str(item["record_id"])
        if record_id in expected:
            raise RuntimeError("expected record identity is duplicated")
        expected[record_id] = {
            "window_id": str(item["window_id"]), "source_group": str(item["source_group"]),
            "video_id": str(item["video_id"]), "label": int(item["label"]),
        }
    expected_groups = {item["source_group"] for item in expected.values()}
    if expected_groups != set(frozen_source_groups):
        raise RuntimeError("expected source groups differ from the frozen identity")
    if len(rows) != len(expected) * len(condition_names):
        raise RuntimeError("prediction matrix cardinality mismatch")
    seen, by_condition = set(), {name: set() for name in condition_names}
    for row in rows:
        if row["dataset"] != expected_dataset or row["split"] != expected_split:
            raise RuntimeError("prediction dataset/split identity mismatch")
        if row["model"] != expected_model or int(row["seed"]) != int(expected_seed):
            raise RuntimeError("prediction model/seed identity mismatch")
        if row["checkpoint_sha256"] != expected_checkpoint_sha256:
            raise RuntimeError("prediction checkpoint identity mismatch")
        condition, record_id = row["condition"], row["record_id"]
        if condition not in by_condition:
            raise RuntimeError("unknown or modified corruption condition")
        key = (condition, record_id)
        if key in seen:
            raise RuntimeError("duplicate prediction record")
        seen.add(key); by_condition[condition].add(record_id)
        if record_id not in expected:
            raise RuntimeError("unexpected prediction record identity")
        identity = expected[record_id]
        if any(str(row[field]) != str(identity[field]) for field in ("window_id", "source_group", "video_id")):
            raise RuntimeError("window/source/video identity mismatch")
        if int(row["label"]) != identity["label"] or int(row["label"]) not in (0, 1):
            raise RuntimeError("prediction label differs from the frozen record identity")
        bird, drone = float(row["bird_probability"]), float(row["drone_probability"])
        if not np.isfinite(bird) or not np.isfinite(drone) or bird < 0 or drone < 0 or bird > 1 or drone > 1:
            raise RuntimeError("prediction probabilities are not finite values in [0,1]")
        if not np.isclose(bird + drone, 1.0, atol=1e-6, rtol=0):
            raise RuntimeError("prediction probabilities are not normalized")
        prediction = int(row["prediction"])
        if prediction not in (0, 1) or prediction != (0 if bird >= drone else 1):
            raise RuntimeError("prediction is inconsistent with probability argmax")
    expected_ids = set(expected)
    if any(by_condition[name] != expected_ids for name in condition_names):
        raise RuntimeError("a condition has missing or substituted window identities")
    if {row["source_group"] for row in rows} != set(frozen_source_groups):
        raise RuntimeError("prediction source groups differ from the frozen identity")
    return {
        "status": "PASS_STRICT_E4_PREDICTION_MATRIX",
        "model": expected_model, "seed": int(expected_seed), "dataset": expected_dataset,
        "records_per_condition": len(expected), "conditions": len(condition_names), "rows": len(rows),
        "source_groups": len(frozen_source_groups), "duplicates": 0,
    }


def _execution_state(status: str, authority_path: Path, authority: dict, **extra) -> dict:
    return {
        "status": status,
        "authorization_id": authority["authorization_id"],
        "authority_path": str(authority_path.resolve()),
        "authority_sha256": sha256(authority_path),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "single_use": True,
        "lat_validation_accessed": False,
        "new_training_runs": 0,
        **extra,
    }


def _checkpoint_hashes() -> dict[tuple[str, int], str]:
    manifest = read_json(CHECKPOINT_MANIFEST)
    output = {(item["configuration"], int(item["seed"])): item["sha256"] for item in manifest["checkpoints"]}
    if set(output) != set(CHECKPOINTS):
        raise RuntimeError("six-checkpoint matrix mismatch")
    for key, expected in output.items():
        path = CHECKPOINTS[key]
        if path.stat().st_size != next(int(row["size_bytes"]) for row in manifest["checkpoints"] if (row["configuration"], int(row["seed"])) == key) or sha256(path) != expected:
            raise RuntimeError(f"checkpoint identity mismatch: {key}")
    return output


def development_rehearsal(device_name: str | None = None) -> dict:
    """Exercise the exact 14-column/11-condition/statistics path on Development only."""
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_hashes = _checkpoint_hashes()
    cache = JointCache()
    selected = []
    used = set()
    for row in cache.development:
        cell = (row["dataset"], row["class"])
        if cell not in used:
            selected.append(row); used.add(cell)
    if used != {(dataset, class_name) for dataset in ("LAT", "External") for class_name in ("bird", "drone")}:
        raise RuntimeError("Development rehearsal lacks a dataset/class cell")
    inputs, labels = cache.batch([row["record_id"] for row in selected], device)
    all_rows = []
    for configuration in MODEL_CONFIGURATIONS:
        for model_seed in SEEDS:
            model = load_frozen_model(configuration, model_seed, checkpoint_hashes[(configuration, model_seed)]).to(device)
            for condition_index, condition in enumerate(CONDITIONS):
                generator = torch.Generator(device=device).manual_seed(420000 + condition_index) if condition["family"] == "gaussian_noise" else None
                transformed = apply_condition(inputs, condition, generator)
                with torch.inference_mode():
                    probabilities = torch.softmax(model(transformed), dim=1).cpu().numpy()
                for source, label, probability in zip(selected, labels.cpu().tolist(), probabilities):
                    all_rows.append(dict(zip(OUTPUT_COLUMNS, (
                        source["dataset"], "development", source["record_id"], source["window_id"],
                        source["native_source_group"], source["native_source_group"], configuration,
                        model_seed, checkpoint_hashes[(configuration, model_seed)], condition["name"], int(label),
                        float(probability[0]), float(probability[1]), int(np.argmax(probability)),
                    ))))
            del model
    matrix_checks = []
    for configuration in MODEL_CONFIGURATIONS:
        for model_seed in SEEDS:
            for dataset in ("External", "LAT"):
                expected_records = [
                    {"record_id": row["record_id"], "window_id": row["window_id"],
                     "source_group": row["native_source_group"], "video_id": row["native_source_group"],
                     "label": int(row["label"])}
                    for row in selected if row["dataset"] == dataset
                ]
                current = [row for row in all_rows if row["model"] == configuration and row["seed"] == model_seed and row["dataset"] == dataset]
                matrix_checks.append(validate_prediction_matrix(
                    current, expected_model=configuration, expected_seed=model_seed,
                    expected_dataset=dataset, expected_split="development",
                    expected_checkpoint_sha256=checkpoint_hashes[(configuration, model_seed)],
                    expected_records=expected_records,
                    frozen_source_groups={row["source_group"] for row in expected_records},
                ))
    output = RUNNER_STAGE / "development_rehearsal"
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "development_predictions_14_columns.csv"
    write_csv(predictions, all_rows)
    # Full interface exercise. Values are diagnostic-only and never used for selection.
    metrics = {}
    bootstraps = {}
    for condition in CONDITIONS:
        name = condition["name"]
        metrics[name] = {}
        by_model_seed = {}
        for configuration in MODEL_CONFIGURATIONS:
            by_model_seed[configuration] = {}
            for model_seed in SEEDS:
                current = [row for row in all_rows if row["condition"] == name and row["model"] == configuration and row["seed"] == model_seed]
                metrics[name][f"{configuration}/seed_{model_seed}"] = condition_metrics(current)
                by_model_seed[configuration][model_seed] = current
        bootstraps[name] = paired_source_group_bootstrap(
            by_model_seed["m2_resnet18_mean"], by_model_seed["l2_shufflenet_v2_mean"]
        )
    metrics_path = output / "development_statistics_interface.json"
    atomic_json(metrics_path, {"metrics": metrics, "paired_bootstrap": bootstraps})
    result = {
        "status": "PASS_E4_RUNNER_DEVELOPMENT_REHEARSAL",
        "purpose": "interface verification only; no model selection",
        "development_records": len(selected),
        "prediction_rows": len(all_rows),
        "columns": list(OUTPUT_COLUMNS),
        "column_count": len(OUTPUT_COLUMNS),
        "conditions": [item["name"] for item in CONDITIONS],
        "condition_count": len(CONDITIONS),
        "condition_identity_sha256": condition_identity_sha256(),
        "models": list(MODEL_CONFIGURATIONS),
        "seeds": list(SEEDS),
        "source_group_interface_checked": True,
        "strict_prediction_matrix_checks": matrix_checks,
        "bootstrap_iterations": 10000,
        "bootstrap_unit": "source_group_stratified_by_dataset_and_class",
        "predictions": {"path": predictions.relative_to(ROOT).as_posix(), "size_bytes": predictions.stat().st_size, "sha256": sha256(predictions)},
        "statistics": {"path": metrics_path.relative_to(ROOT).as_posix(), "size_bytes": metrics_path.stat().st_size, "sha256": sha256(metrics_path)},
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
        "model_selection_performed": False,
        "new_training_runs": 0,
    }
    atomic_json(output / "completion.json", result)
    return result


def _materialize_external_test(destination: Path) -> tuple[np.ndarray, list[dict]]:
    """Called only after the authority has been marked in progress."""
    from mcos_decoder import load_groundtruth

    identity = read_json(TEST_IDENTITY)["External_Test"]
    with EXTERNAL_MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test" and row["primary_ir_baseline_eligible"] == "1"]
    source_ids = sorted(row["source_id"] for row in rows)
    if source_ids != identity["source_ids"] or canonical_sha256(source_ids) != identity["canonical_source_identity_sha256"]:
        raise RuntimeError("External Test source identity mismatch")
    index, windows_by_source = [], []
    for row in rows:
        video, labels = Path(row["video_path"]), Path(row["label_path"])
        if sha256(video) != row["video_sha256"] or sha256(labels) != row["label_sha256"]:
            raise RuntimeError(f"External Test raw file mismatch: {row['source_id']}")
        boxes = load_groundtruth(labels)[: int(row["usable_overlap_frame_count"])]
        windows = annotated_windows(boxes, float(row["fps"]))
        if len(windows) != int(row["eligible_16frame_windows"]):
            raise RuntimeError(f"External Test window count mismatch: {row['source_id']}")
        windows_by_source.append((row, boxes, windows))
        for ordinal, indices in enumerate(windows):
            index.append({
                "dataset": "External", "split": "test", "record_id": f"External::{row['source_id']}::{ordinal:04d}",
                "window_id": f"EXT_{row['source_id']}_{ordinal:04d}", "source_group": row["source_id"],
                "video_id": row["source_id"], "label": 0 if row["class"] == "bird" else 1,
                "frame_indices": indices,
            })
    array = np.lib.format.open_memmap(destination, mode="w+", dtype=np.uint8, shape=(len(index), 16, 64, 64))
    offset = 0
    for row, boxes, windows in windows_by_source:
        wanted = {}
        for local, indices in enumerate(windows):
            for frame_offset, frame_index in enumerate(indices):
                wanted.setdefault(frame_index, []).append((offset + local, frame_offset))
        capture = cv2.VideoCapture(row["video_path"]); frame_number = -1
        maximum = max(wanted) if wanted else -1
        while frame_number < maximum:
            ok, frame = capture.read(); frame_number += 1
            if not ok:
                capture.release(); raise RuntimeError(f"External Test decode ended early: {row['source_id']}/{frame_number}")
            if frame_number in wanted:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                transformed = target_only_frame(gray, boxes[frame_number])
                for array_index, frame_offset in wanted[frame_number]:
                    array[array_index, frame_offset] = transformed
        capture.release(); offset += len(windows)
    array.flush()
    return array, index


def _materialize_lat_test(destination: Path) -> tuple[np.ndarray, list[dict]]:
    """Called only after the authority has been marked in progress; never reads LAT val."""
    from audit_ctci_operators_v1_1 import WindowAssets
    from lat_zeroshot_inputs_v1 import z2_target_only

    split = read_json(LAT_SPLIT)
    window_path = Path(split["metadata"]["window_manifest"])
    if sha256(window_path) != split["metadata"]["window_manifest_sha256"]:
        raise RuntimeError("LAT frozen window manifest mismatch")
    with window_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    identity = read_json(TEST_IDENTITY)["LAT_Test"]
    pairs = sorted({(row["sequence"], row["source_group"]) for row in rows})
    expected_pairs = sorted((row["sequence"], row["source_group"]) for row in identity["sequence_identities"])
    if pairs != expected_pairs:
        raise RuntimeError("LAT Test sequence/source identity mismatch")
    if any(row["split"] != "test" for row in rows):
        raise RuntimeError("LAT Validation is forbidden")
    assets = WindowAssets(rows, split)
    array = np.lib.format.open_memmap(destination, mode="w+", dtype=np.uint8, shape=(len(rows), 16, 64, 64))
    index = []
    for array_index, row in enumerate(rows):
        for frame_offset in range(16):
            image, boxes, _, _ = assets.frame(row["window_id"], frame_offset)
            array[array_index, frame_offset] = z2_target_only(image, boxes)
        index.append({
            "dataset": "LAT", "split": "test", "record_id": f"LAT::{row['window_id']}",
            "window_id": row["window_id"], "source_group": row["source_group"],
            "video_id": row["sequence"], "label": int(row["label"]),
        })
    array.flush()
    return array, index


def _infer_one(model, model_name: str, model_seed: int, checkpoint_hash: str, dataset: str, array: np.ndarray, index: list[dict], frozen_source_groups: set[str], device: torch.device) -> list[dict]:
    rows = []
    for condition_index, condition in enumerate(CONDITIONS):
        generator = torch.Generator(device=device).manual_seed(420000 + condition_index) if condition["family"] == "gaussian_noise" else None
        for start in range(0, len(index), BATCH_SIZE):
            selected = index[start:start + BATCH_SIZE]
            inputs = torch.from_numpy(np.asarray(array[start:start + len(selected)], dtype=np.float32) / 255.0).unsqueeze(2).to(device)
            transformed = apply_condition(inputs, condition, generator)
            with torch.inference_mode():
                probabilities = torch.softmax(model(transformed), dim=1).cpu().numpy()
            for source, probability in zip(selected, probabilities):
                rows.append(dict(zip(OUTPUT_COLUMNS, (
                    dataset, "test", source["record_id"], source["window_id"], source["source_group"],
                    source["video_id"], model_name, model_seed, checkpoint_hash, condition["name"],
                    source["label"], float(probability[0]), float(probability[1]), int(np.argmax(probability)),
                ))))
    expected = len(index) * len(CONDITIONS)
    if len(rows) != expected or Counter(row["condition"] for row in rows) != {item["name"]: len(index) for item in CONDITIONS}:
        raise RuntimeError("incomplete E4 inference matrix")
    validate_prediction_matrix(
        rows, expected_model=model_name, expected_seed=model_seed,
        expected_dataset=dataset, expected_split="test",
        expected_checkpoint_sha256=checkpoint_hash,
        expected_records=index, frozen_source_groups=frozen_source_groups,
    )
    return rows


def _seal_predictions(prediction_dir: Path) -> dict:
    files = []
    for path in sorted(prediction_dir.glob("*.csv")):
        files.append({"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    if len(files) != 12:
        raise RuntimeError("E4 requires exactly 12 prediction files")
    manifest = {
        "status": "SEALED_ALL_E4_PREDICTIONS_BEFORE_METRICS",
        "prediction_files": files,
        "file_count": len(files),
        "metrics_computed": False,
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(FINAL_OUTPUT / "PREDICTION_SEAL_MANIFEST.json", manifest)
    return manifest


def _compute_metrics_from_seal(seal: dict) -> dict:
    if seal.get("status") != "SEALED_ALL_E4_PREDICTIONS_BEFORE_METRICS" or seal.get("metrics_computed") is not False:
        raise RuntimeError("predictions are not sealed for metric computation")
    tables = {}
    for item in seal["prediction_files"]:
        path = ROOT / item["path"]
        if path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError("prediction changed after seal")
        rows = read_prediction_csv(path)
        key = (rows[0]["model"], rows[0]["seed"], rows[0]["dataset"])
        if any((row["model"], row["seed"], row["dataset"]) != key for row in rows):
            raise RuntimeError("mixed identity in prediction file")
        tables[key] = rows
    identity = read_json(TEST_IDENTITY)
    frozen_groups = {
        "External": set(identity["External_Test"]["source_ids"]),
        "LAT": set(identity["LAT_Test"]["source_groups"]),
    }
    checkpoint_hashes = _checkpoint_hashes()
    matrix_checks = []
    for dataset in ("External", "LAT"):
        # All 12 files were already checked against the authorized materialized index
        # before sealing. Reconstruct the canonical record identity from the first
        # sealed table and require every other model/seed table to match it exactly.
        reference = tables[(MODEL_CONFIGURATIONS[0], SEEDS[0], dataset)]
        clean = [row for row in reference if row["condition"] == "clean"]
        expected_records = [
            {"record_id": row["record_id"], "window_id": row["window_id"],
             "source_group": row["source_group"], "video_id": row["video_id"], "label": row["label"]}
            for row in clean
        ]
        for model in MODEL_CONFIGURATIONS:
            for model_seed in SEEDS:
                matrix_checks.append(validate_prediction_matrix(
                    tables[(model, model_seed, dataset)], expected_model=model, expected_seed=model_seed,
                    expected_dataset=dataset, expected_split="test",
                    expected_checkpoint_sha256=checkpoint_hashes[(model, model_seed)],
                    expected_records=expected_records, frozen_source_groups=frozen_groups[dataset],
                ))
    summaries, bootstraps = {}, {}
    for condition in CONDITIONS:
        name = condition["name"]; summaries[name] = {}
        by_model_seed = {model: {} for model in MODEL_CONFIGURATIONS}
        for model in MODEL_CONFIGURATIONS:
            seed_scores = []
            for model_seed in SEEDS:
                current = [row for dataset in ("External", "LAT") for row in tables[(model, model_seed, dataset)] if row["condition"] == name]
                metric = condition_metrics(current)
                summaries[name][f"{model}/seed_{model_seed}"] = metric
                by_model_seed[model][model_seed] = current
                seed_scores.append(metric["equal_dataset_mean_macro_f1"])
            summaries[name][f"{model}/three_seed"] = {
                "mean_equal_dataset_macro_f1": float(np.mean(seed_scores)),
                "sample_sd_equal_dataset_macro_f1": float(np.std(seed_scores, ddof=1)),
            }
        bootstraps[name] = paired_source_group_bootstrap(
            by_model_seed["m2_resnet18_mean"], by_model_seed["l2_shufflenet_v2_mean"]
        )
    return {
        "status": "COMPLETE_E4_METRICS_FROM_PREVIOUSLY_SEALED_PREDICTIONS",
        "primary_condition": "clean",
        "synthetic_corruptions_role": "secondary",
        "metrics": summaries,
        "paired_source_group_bootstrap": bootstraps,
        "strict_prediction_matrix_checks": matrix_checks,
        "bootstrap_iterations": 10000,
        "bootstrap_seed": 20261013,
        "seeds_are_not_independent_units": True,
    }


def execute(authority_path: Path, device_name: str | None = None) -> dict:
    gate, authority = verify_gate_and_authority(authority_path)
    # From this point forward the authority is non-reusable even if execution fails.
    FINAL_OUTPUT.mkdir(parents=False)
    state_path = FINAL_OUTPUT / "authority_consumption.json"
    atomic_json(state_path, _execution_state(
        "AUTHORIZED_RUNNING_NONREUSABLE", authority_path, authority,
        external_test_accessed=False, lat_test_accessed=False, predictions_sealed=False,
    ))
    external_accessed = lat_accessed = False
    try:
        checkpoint_hashes = _checkpoint_hashes()
        cache_dir = FINAL_OUTPUT / "temporary_authorized_test_cache"; cache_dir.mkdir()
        external_accessed = True
        external, external_index = _materialize_external_test(cache_dir / "external_test_target_only_uint8.npy")
        lat_accessed = True
        lat, lat_index = _materialize_lat_test(cache_dir / "lat_test_target_only_uint8.npy")
        atomic_json(state_path, _execution_state(
            "AUTHORIZED_RUNNING_NONREUSABLE", authority_path, authority,
            external_test_accessed=True, lat_test_accessed=True, predictions_sealed=False,
            materialized_windows={"External": len(external_index), "LAT": len(lat_index)},
        ))
        device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        test_identity = read_json(TEST_IDENTITY)
        frozen_groups = {
            "External": set(test_identity["External_Test"]["source_ids"]),
            "LAT": set(test_identity["LAT_Test"]["source_groups"]),
        }
        prediction_dir = FINAL_OUTPUT / "predictions_staging"; prediction_dir.mkdir()
        for configuration in MODEL_CONFIGURATIONS:
            for model_seed in SEEDS:
                model = load_frozen_model(configuration, model_seed, checkpoint_hashes[(configuration, model_seed)]).to(device)
                for dataset, array, index in (("External", external, external_index), ("LAT", lat, lat_index)):
                    rows = _infer_one(model, configuration, model_seed, checkpoint_hashes[(configuration, model_seed)], dataset, array, index, frozen_groups[dataset], device)
                    write_csv(prediction_dir / f"{dataset}__{configuration}__seed_{model_seed}.csv", rows)
                del model
        seal = _seal_predictions(prediction_dir)
        atomic_json(state_path, _execution_state(
            "PREDICTIONS_SEALED_METRICS_PENDING_NONREUSABLE", authority_path, authority,
            external_test_accessed=True, lat_test_accessed=True, predictions_sealed=True,
            prediction_seal_sha256=sha256(FINAL_OUTPUT / "PREDICTION_SEAL_MANIFEST.json"),
        ))
        # Test input pixels are no longer needed once all predictions are sealed.
        del external, lat
        if cache_dir.resolve().parent != FINAL_OUTPUT.resolve():
            raise RuntimeError("unsafe temporary test-cache deletion target")
        shutil.rmtree(cache_dir)
        metrics = _compute_metrics_from_seal(seal)
        atomic_json(FINAL_OUTPUT / "metrics.json", metrics)
        completion = _execution_state(
            "COMPLETE_E4_SINGLE_USE_AUTHORITY_CONSUMED", authority_path, authority,
            external_test_accessed=True, lat_test_accessed=True, predictions_sealed=True,
            metrics_path="metrics.json", metrics_sha256=sha256(FINAL_OUTPUT / "metrics.json"),
            authority_consumed=True, runner_gate_sha256=sha256(GATE), runner_sha256=gate["runner"]["sha256"],
        )
        atomic_json(state_path, completion); atomic_json(FINAL_OUTPUT / "completion.json", completion)
        return {key: completion[key] for key in ("status", "authorization_id", "authority_consumed", "predictions_sealed", "lat_validation_accessed", "new_training_runs")}
    except Exception as error:
        atomic_json(state_path, _execution_state(
            "FAILED_AFTER_AUTHORITY_CONSUMPTION_NONREUSABLE", authority_path, authority,
            external_test_accessed=external_accessed, lat_test_accessed=lat_accessed,
            predictions_sealed=(FINAL_OUTPUT / "PREDICTION_SEAL_MANIFEST.json").is_file(),
            authority_consumed=True, error=f"{type(error).__name__}: {error}",
        ))
        raise


def dry_run() -> dict:
    return {
        "status": "READY_FOR_OWNER_SINGLE_USE_AUTHORITY_REVIEW_EXECUTION_BLOCKED",
        "candidate_gate_present": GATE.is_file(),
        "formal_execution_authorized": False,
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
        "new_training_runs": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--development-rehearsal", action="store_true")
    group.add_argument("--verify-bindings", action="store_true")
    group.add_argument("--execute", action="store_true")
    parser.add_argument("--authority", type=Path)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.execute:
        if args.authority is None:
            raise RuntimeError("formal E4 execution requires --authority")
        result = execute(args.authority, args.device)
    elif args.development_rehearsal:
        if args.authority is not None:
            raise RuntimeError("Development rehearsal must not receive test authority")
        result = development_rehearsal(args.device)
    elif args.verify_bindings:
        if args.authority is not None:
            raise RuntimeError("binding verification does not accept an authority")
        _, result = verify_gate_bindings()
        atomic_json(RUNNER_STAGE / "P8_E4_GATE_BINDING_ENVIRONMENT_CHECK_V1.json", result)
    else:
        result = dry_run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
