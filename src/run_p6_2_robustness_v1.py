"""Run the frozen P6-2 paired robustness evaluation; no training."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from p6_edge_models_v1 import CHECKPOINTS, CONFIGURATIONS, EXPECTED_CHECKPOINT_SHA256, load_frozen_model
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, read_json, sha256, source_equal_metrics, write_json


STAGE = ROOT / "experiments/stage20_p6_cpu_edge_v1"
PROTOCOL = STAGE / "P6_2_ROBUSTNESS_PROTOCOL_V1.json"
OUTPUT = STAGE / "p6_2_robustness_v1"
BATCH_SIZE = 64
CONDITIONS = (
    {"name": "clean", "family": "clean", "severity": "clean", "value": 0.0},
    {"name": "low_contrast_alpha_0p7", "family": "low_contrast", "severity": "mild", "value": 0.7},
    {"name": "low_contrast_alpha_0p4", "family": "low_contrast", "severity": "severe", "value": 0.4},
    {"name": "gaussian_noise_sigma_0p04", "family": "gaussian_noise", "severity": "mild", "value": 0.04},
    {"name": "gaussian_noise_sigma_0p08", "family": "gaussian_noise", "severity": "severe", "value": 0.08},
    {"name": "motion_blur_kernel_3", "family": "motion_blur", "severity": "mild", "value": 3},
    {"name": "motion_blur_kernel_7", "family": "motion_blur", "severity": "severe", "value": 7},
    {"name": "jpeg_quality_50", "family": "jpeg", "severity": "mild", "value": 50},
    {"name": "jpeg_quality_25", "family": "jpeg", "severity": "severe", "value": 25},
    {"name": "target_scale_0p75", "family": "target_scale", "severity": "mild", "value": 0.75},
    {"name": "target_scale_0p5", "family": "target_scale", "severity": "severe", "value": 0.5},
)


def write_csv_gz(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError("refusing to write an empty prediction table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def jpeg_batch(inputs: torch.Tensor, quality: int) -> torch.Tensor:
    arrays = torch.round(inputs.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).numpy()
    output = np.empty_like(arrays)
    parameters = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    for batch in range(arrays.shape[0]):
        for frame in range(arrays.shape[1]):
            ok, encoded = cv2.imencode(".jpg", arrays[batch, frame, 0], parameters)
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
            if decoded is None or decoded.shape != (64, 64):
                raise RuntimeError("JPEG decoding failed")
            output[batch, frame, 0] = decoded
    return torch.from_numpy(output.astype(np.float32) / 255.0).to(inputs.device)


def apply_condition(inputs: torch.Tensor, condition: dict, generator: torch.Generator | None = None) -> torch.Tensor:
    family, value = condition["family"], condition["value"]
    if family == "clean":
        return inputs
    if family == "low_contrast":
        center = inputs.mean(dim=(-2, -1), keepdim=True)
        return ((inputs - center) * float(value) + center).clamp(0, 1)
    if family == "gaussian_noise":
        if generator is None:
            raise ValueError("gaussian noise requires a frozen generator")
        noise = torch.randn(inputs.shape, device=inputs.device, dtype=inputs.dtype, generator=generator)
        return (inputs + float(value) * noise).clamp(0, 1)
    if family == "motion_blur":
        kernel_size = int(value)
        kernel = torch.full((1, 1, 1, kernel_size), 1.0 / kernel_size, device=inputs.device, dtype=inputs.dtype)
        flat = inputs.reshape(-1, 1, 64, 64)
        padded = F.pad(flat, (kernel_size // 2, kernel_size // 2, 0, 0), mode="reflect")
        return F.conv2d(padded, kernel).reshape_as(inputs)
    if family == "jpeg":
        return jpeg_batch(inputs, int(value))
    if family == "target_scale":
        size = int(round(64 * float(value)))
        flat = inputs.reshape(-1, 1, 64, 64)
        small = F.interpolate(flat, size=(size, size), mode="bilinear", align_corners=False)
        top = (64 - size) // 2
        canvas = torch.full_like(flat, 0.5)
        canvas[:, :, top:top + size, top:top + size] = small
        return canvas.reshape_as(inputs)
    raise ValueError(f"unknown condition family: {family}")


def metrics_for(rows: list[dict]) -> dict:
    domains = {
        dataset: source_equal_metrics([row for row in rows if row["dataset"] == dataset])
        for dataset in ("LAT", "External")
    }
    cell_recalls = {}
    for dataset in ("LAT", "External"):
        for class_name in ("bird", "drone"):
            selected = [row for row in rows if row["dataset"] == dataset and row["class"] == class_name]
            cell_recalls[f"{dataset}_{class_name}_recall"] = float(np.mean([row["prediction"] == row["label"] for row in selected]))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["source_group"])].append(row)
    per_group = {
        f"{dataset}::{group}": {
            "dataset": dataset,
            "source_group": group,
            "class": selected[0]["class"],
            "windows": len(selected),
            "recall": float(np.mean([row["prediction"] == row["label"] for row in selected])),
        }
        for (dataset, group), selected in sorted(groups.items())
    }
    return {
        "joint_source_video_equal_macro_f1": float(np.mean([domains["LAT"]["source_video_equal_macro_f1"], domains["External"]["source_video_equal_macro_f1"]])),
        "domain_metrics": domains,
        "dataset_class_recalls": cell_recalls,
        "worst_source_group_recall": min(item["recall"] for item in per_group.values()),
        "per_source_group": per_group,
        "windows": len(rows),
    }


def expected_clean_predictions() -> dict[str, list[dict]]:
    paths = {
        "m0_tiny_mean": ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1/m0_light_mean/development_predictions.csv",
        "m2_resnet18_mean": ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1/m2_resnet18_mean/development_predictions.csv",
        "l2_shufflenet_v2_mean": ROOT / "experiments/stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1/l2_shufflenet_v2_x1_0/development_predictions.csv",
    }
    return {configuration: read_csv(path) for configuration, path in paths.items()}


def clean_identity(rows: list[dict], expected: list[dict]) -> dict:
    if len(rows) != len(expected) or [row["record_id"] for row in rows] != [row["record_id"] for row in expected]:
        raise RuntimeError("clean prediction record identity mismatch")
    prediction_matches = sum(int(row["prediction"]) == int(reference["prediction"]) for row, reference in zip(rows, expected))
    maximum_probability_error = max(abs(float(row["drone_probability"]) - float(reference["drone_probability"])) for row, reference in zip(rows, expected))
    probability_tolerance = 2e-4
    if prediction_matches != len(rows) or maximum_probability_error > probability_tolerance:
        raise RuntimeError("clean predictions do not reproduce the frozen checkpoint result")
    return {"rows": len(rows), "prediction_matches": prediction_matches,
            "max_probability_error": maximum_probability_error,
            "probability_tolerance": probability_tolerance, "pass": True}


def execute(device_name: str | None = None) -> dict:
    if OUTPUT.exists():
        raise RuntimeError("immutable P6-2 output already exists")
    protocol = read_json(PROTOCOL)
    if protocol["status"] != "FROZEN_P6_2_ROBUSTNESS_EVALUATION_NO_TRAINING":
        raise RuntimeError("P6-2 protocol is not frozen")
    if any(protocol["lifecycle"][key] for key in ("external_test_authorized", "lat_validation_authorized", "lat_test_authorized", "new_training_authorized", "post_hoc_rescue_authorized")):
        raise RuntimeError("P6-2 forbidden lifecycle state")
    for configuration in CONFIGURATIONS:
        if sha256(CHECKPOINTS[configuration]) != EXPECTED_CHECKPOINT_SHA256[configuration]:
            raise RuntimeError(f"checkpoint identity mismatch: {configuration}")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache = JointCache()
    rows = cache.development
    if len(rows) != 2661 or Counter(row["dataset"] for row in rows) != {"LAT": 2147, "External": 514}:
        raise RuntimeError("P6-2 development data identity mismatch")
    models = {configuration: load_frozen_model(configuration).to(device) for configuration in CONFIGURATIONS}
    OUTPUT.mkdir(parents=True)
    predictions = {configuration: [] for configuration in CONFIGURATIONS}
    metrics = {configuration: {} for configuration in CONFIGURATIONS}
    clean_references = expected_clean_predictions()
    identities = {}
    started = time.time()
    for condition_index, condition in enumerate(CONDITIONS):
        condition_rows = {configuration: [] for configuration in CONFIGURATIONS}
        generator = None
        if condition["family"] == "gaussian_noise":
            generator = torch.Generator(device=device).manual_seed(420000 + condition_index)
        for start in range(0, len(rows), BATCH_SIZE):
            selected = rows[start:start + BATCH_SIZE]
            inputs, labels = cache.batch([row["record_id"] for row in selected], device)
            corrupted = apply_condition(inputs, condition, generator)
            for configuration, model in models.items():
                with torch.inference_mode():
                    logits = model(corrupted)
                    probabilities = torch.softmax(logits, dim=1)[:, 1]
                    predicted = logits.argmax(dim=1)
                for row, label, prediction, probability in zip(selected, labels.cpu().tolist(), predicted.cpu().tolist(), probabilities.cpu().tolist()):
                    condition_rows[configuration].append({
                        "record_id": row["record_id"], "window_id": row["window_id"], "dataset": row["dataset"],
                        "class": row["class"], "label": int(label), "source_group": row["source_group"],
                        "condition": condition["name"], "family": condition["family"], "severity": condition["severity"],
                        "value": condition["value"], "prediction": int(prediction), "drone_probability": float(probability),
                    })
        for configuration in CONFIGURATIONS:
            current = condition_rows[configuration]
            if len(current) != 2661:
                raise RuntimeError("incomplete P6-2 predictions")
            metrics[configuration][condition["name"]] = metrics_for(current)
            predictions[configuration].extend(current)
            if condition["family"] == "clean":
                identities[configuration] = clean_identity(current, clean_references[configuration])
        write_json(OUTPUT / "status.json", {
            "status": "RUNNING", "completed_conditions": condition_index + 1, "total_conditions": len(CONDITIONS),
            "current": condition["name"], "models": len(CONFIGURATIONS), "windows_per_model_condition": len(rows),
            "new_training_runs": 0, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False,
        })
    for configuration in CONFIGURATIONS:
        clean = metrics[configuration]["clean"]["joint_source_video_equal_macro_f1"]
        for condition in CONDITIONS:
            item = metrics[configuration][condition["name"]]
            item["degradation_from_clean"] = clean - item["joint_source_video_equal_macro_f1"]
        run_dir = OUTPUT / configuration
        write_json(run_dir / "metrics.json", metrics[configuration])
        write_csv_gz(run_dir / "predictions.csv.gz", predictions[configuration])

    severe_names = [condition["name"] for condition in CONDITIONS if condition["severity"] == "severe"]
    corruption_names = [condition["name"] for condition in CONDITIONS if condition["family"] != "clean"]
    shuffle = metrics["l2_shufflenet_v2_mean"]
    resnet = metrics["m2_resnet18_mean"]
    shuffle_mean_degradation = float(np.mean([shuffle[name]["degradation_from_clean"] for name in corruption_names]))
    resnet_mean_degradation = float(np.mean([resnet[name]["degradation_from_clean"] for name in corruption_names]))
    gates = {
        "all_severe_joint_macro_f1_at_least_0p60": all(shuffle[name]["joint_source_video_equal_macro_f1"] >= 0.60 for name in severe_names),
        "all_severe_dataset_class_recalls_at_least_0p50": all(value >= 0.50 for name in severe_names for value in shuffle[name]["dataset_class_recalls"].values()),
        "mean_corruption_degradation_not_more_than_ResNet18_by_0p05": shuffle_mean_degradation <= resnet_mean_degradation + 0.05,
        "clean_prediction_identity_with_frozen_P5_1": identities["l2_shufflenet_v2_mean"]["pass"],
        "all_conditions_complete_and_paired": all(len(predictions[configuration]) == len(CONDITIONS) * 2661 for configuration in CONFIGURATIONS),
    }
    decision = "GO_P6_3_CPU_EDGE_FINALIZATION" if all(gates.values()) else "NO_GO_P6_3_CPU_EDGE_FINALIZATION"
    completion = {
        "status": "COMPLETE_P6_2_FROZEN_ROBUSTNESS_EVALUATION",
        "decision": decision,
        "device_used_for_frozen_inference": str(device),
        "models": list(CONFIGURATIONS),
        "conditions": list(CONDITIONS),
        "windows_per_model_condition": len(rows),
        "prediction_rows_per_model": len(CONDITIONS) * len(rows),
        "metrics": metrics,
        "clean_identity": identities,
        "shufflenet_engineering_robustness": {
            "severe_conditions": severe_names,
            "shuffle_mean_all_corruption_degradation": shuffle_mean_degradation,
            "resnet_mean_all_corruption_degradation": resnet_mean_degradation,
            "shuffle_minus_resnet_degradation": shuffle_mean_degradation - resnet_mean_degradation,
            "gates": gates,
            "all_gates_pass": all(gates.values()),
        },
        "new_training_runs": 0,
        "post_hoc_rescue_started": False,
        "p6_3_started": False,
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
        "strict_statistical_noninferiority_claimed": False,
        "universal_robustness_claimed": False,
        "elapsed_seconds": time.time() - started,
    }
    write_json(OUTPUT / "completion.json", completion)
    write_json(OUTPUT / "status.json", completion)
    return completion


def dry_run() -> dict:
    protocol = read_json(PROTOCOL)
    sample = torch.linspace(0, 1, 2 * 16 * 64 * 64).reshape(2, 16, 1, 64, 64)
    shapes, ranges = {}, {}
    for index, condition in enumerate(CONDITIONS):
        generator = torch.Generator().manual_seed(420000 + index) if condition["family"] == "gaussian_noise" else None
        output = apply_condition(sample, condition, generator)
        shapes[condition["name"]] = list(output.shape)
        ranges[condition["name"]] = [float(output.min()), float(output.max())]
        if output.shape != sample.shape or not torch.isfinite(output).all() or output.min() < 0 or output.max() > 1:
            raise RuntimeError(f"invalid corruption operator: {condition['name']}")
    return {
        "status": "PASS_P6_2_DRY_RUN_READY",
        "protocol_status": protocol["status"],
        "models": list(CONFIGURATIONS),
        "conditions": len(CONDITIONS),
        "operator_shapes": shapes,
        "operator_ranges": ranges,
        "new_training_runs": 0,
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args()
    result = execute(args.device) if args.execute else dry_run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
