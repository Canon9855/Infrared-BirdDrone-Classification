"""Execute the two-run P7 robust-training screen and frozen P6-2 evaluation."""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from p5_1_mature_light_models_v1 import model_for_configuration, parameter_count
from p7_augmentations_v1 import CONFIGURATIONS, augment_batch, smoke_test
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, read_json, set_seed, sha256, state_hash, write_json
from run_p4_2_architecture_comparison_v1 import load_s0_plans, paired_source_bootstrap
from run_p6_2_robustness_v1 import CONDITIONS, apply_condition, metrics_for, write_csv_gz


STAGE = ROOT / "experiments/stage21_p7_robust_training_v1"
PROTOCOL = STAGE / "P7_PROTOCOL_V1.json"
OUTPUT = STAGE / "p7_two_run_screening_v1"
P6_OUTPUT = ROOT / "experiments/stage20_p6_cpu_edge_v1/p6_2_robustness_v1"
B0_CHECKPOINT = ROOT / "experiments/stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1/l2_shufflenet_v2_x1_0/best_model.pth"
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 20, 4, 4
B0_CLEAN_FLOOR = 0.9393595336605019


def read_csv_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def optimizer_for(model: torch.nn.Module):
    return torch.optim.AdamW(({"params": model.encoder.parameters(), "lr": 1e-4},
                              {"params": model.classifier.parameters(), "lr": 1e-3}), weight_decay=1e-4)


def condition_by_name(name: str) -> tuple[int, dict]:
    for index, condition in enumerate(CONDITIONS):
        if condition["name"] == name:
            return index, condition
    raise KeyError(name)


@torch.no_grad()
def evaluate_condition(model, cache: JointCache, device: torch.device, condition_name: str) -> tuple[dict, list[dict]]:
    condition_index, condition = condition_by_name(condition_name)
    generator = torch.Generator(device=device).manual_seed(420000 + condition_index) if condition["family"] == "gaussian_noise" else None
    model.eval(); rows = []
    for start in range(0, len(cache.development), 64):
        selected = cache.development[start:start + 64]
        inputs, labels = cache.batch([row["record_id"] for row in selected], device)
        inputs = apply_condition(inputs, condition, generator)
        logits = model(inputs); probabilities = torch.softmax(logits, 1)[:, 1]; predicted = logits.argmax(1)
        for row, label, prediction, probability in zip(selected, labels.cpu().tolist(), predicted.cpu().tolist(), probabilities.cpu().tolist()):
            rows.append({"record_id": row["record_id"], "window_id": row["window_id"], "dataset": row["dataset"],
                         "class": row["class"], "label": int(label), "source_group": row["source_group"],
                         "condition": condition["name"], "family": condition["family"], "severity": condition["severity"],
                         "value": condition["value"], "prediction": int(prediction), "drone_probability": float(probability)})
    return metrics_for(rows), rows


def panel_evaluation(model, cache, device) -> dict:
    output = {}
    for name in ("clean", "gaussian_noise_sigma_0p08", "target_scale_0p5"):
        metrics, _ = evaluate_condition(model, cache, device, name)
        output[name] = {
            "joint_macro_f1": metrics["joint_source_video_equal_macro_f1"],
            "dataset_class_recalls": metrics["dataset_class_recalls"],
        }
    output["degraded_panel_mean"] = float(np.mean([output["gaussian_noise_sigma_0p08"]["joint_macro_f1"],
                                                    output["target_scale_0p5"]["joint_macro_f1"]]))
    return output


def eligible_panel(panel: dict, b0_clean_cells: dict) -> bool:
    return panel["clean"]["joint_macro_f1"] >= B0_CLEAN_FLOOR and all(
        panel["clean"]["dataset_class_recalls"][key] - value >= -0.05 for key, value in b0_clean_cells.items()
    )


def panel_rank(panel: dict, b0_clean_cells: dict, epoch: int) -> tuple:
    eligible = eligible_panel(panel, b0_clean_cells)
    if eligible:
        return (1, panel["degraded_panel_mean"], panel["clean"]["joint_macro_f1"], -epoch)
    return (0, panel["clean"]["joint_macro_f1"], panel["degraded_panel_mean"], -epoch)


def train_two_runs(device: torch.device, cache: JointCache, plans: dict, plan_identity: dict, b0_clean_cells: dict) -> tuple[dict, dict]:
    results, states = {}, {}
    initialization_hash = None
    for run_index, configuration in enumerate(CONFIGURATIONS):
        set_seed(); model = model_for_configuration("l2_shufflenet_v2_x1_0")
        current_initialization = state_hash(model)
        if initialization_hash is None: initialization_hash = current_initialization
        if current_initialization != initialization_hash: raise RuntimeError("P7 paired initialization mismatch")
        model.to(device); optimizer = optimizer_for(model); best_rank = None; best_state = None; best_epoch = 0; best_panel = None
        stale = 0; history = []; training_started = time.time()
        augmentation_counts = Counter(); augmentation_ranges = defaultdict(list)
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train(); losses = []; epoch_counts = Counter(); epoch_ranges = defaultdict(list)
            for ids in plans[str(epoch)]:
                if any(cache.by_id[item]["role"] != "gradient" for item in ids): raise RuntimeError("development leakage into P7 gradient path")
                inputs, labels = cache.batch(ids, device)
                augmented, audit = augment_batch(inputs, ids, configuration, epoch)
                for item in audit:
                    epoch_counts[item["family"]] += 1; augmentation_counts[item["family"]] += 1
                    if item["family"] != "clean": epoch_ranges[item["family"]].append(float(item["value"])); augmentation_ranges[item["family"]].append(float(item["value"]))
                optimizer.zero_grad(set_to_none=True); loss = F.cross_entropy(model(augmented), labels)
                loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
            panel = panel_evaluation(model, cache, device); rank = panel_rank(panel, b0_clean_cells, epoch)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "checkpoint_eligible": bool(rank[0]),
                            "clean_joint_macro_f1": panel["clean"]["joint_macro_f1"],
                            "noise_severe_macro_f1": panel["gaussian_noise_sigma_0p08"]["joint_macro_f1"],
                            "target_scale_severe_macro_f1": panel["target_scale_0p5"]["joint_macro_f1"],
                            "degraded_panel_mean": panel["degraded_panel_mean"], "augmentation_counts": dict(epoch_counts),
                            "augmentation_value_ranges": {key: [min(value), max(value)] for key, value in epoch_ranges.items()},
                            "plan_sha256": plan_identity["plan_sha256"]["s0_pooled_class_balanced"][str(epoch)]})
            if best_rank is None or rank > best_rank:
                best_rank, best_state, best_epoch, best_panel, stale = rank, copy.deepcopy(model.state_dict()), epoch, panel, 0
            else: stale += 1
            write_json(OUTPUT / "status.json", {"status": "TRAINING", "completed_runs": run_index, "total_runs": 2,
                       "current": configuration, "epoch": epoch, "best_epoch": best_epoch, "best_checkpoint_eligible": bool(best_rank[0]),
                       "new_training_runs_started": run_index + 1, "external_test_accessed": False,
                       "lat_validation_accessed": False, "lat_test_accessed": False})
            if epoch >= MIN_EPOCHS and stale >= PATIENCE: break
        run_dir = OUTPUT / configuration; run_dir.mkdir(parents=True)
        checkpoint = run_dir / "best_model.pth"
        torch.save({"model_state_dict": best_state, "configuration": configuration, "seed": 42,
                    "selected_epoch": best_epoch, "checkpoint_selection_panel": best_panel}, checkpoint)
        write_json(run_dir / "history.json", history)
        training = {"configuration": configuration, "selected_epoch": best_epoch, "selected_checkpoint_eligible": bool(best_rank[0]),
                    "selection_panel": best_panel, "initialization_sha256": initialization_hash,
                    "parameter_count": parameter_count(model), "training_seconds": time.time() - training_started,
                    "peak_training_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                    "epochs_completed": len(history), "augmentation_counts_all_epochs": dict(augmentation_counts),
                    "augmentation_value_ranges_all_epochs": {key: [min(value), max(value)] for key, value in augmentation_ranges.items()},
                    "checkpoint": {"path": checkpoint.relative_to(ROOT).as_posix(), "size_bytes": checkpoint.stat().st_size, "sha256": sha256(checkpoint)},
                    "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
        write_json(run_dir / "training_summary.json", training); results[configuration] = training; states[configuration] = best_state
        del model; torch.cuda.empty_cache()
    return results, states


def full_evaluation(device: torch.device, cache: JointCache, states: dict) -> tuple[dict, dict]:
    models = {}
    b0_model = model_for_configuration("l2_shufflenet_v2_x1_0")
    b0_model.load_state_dict(torch.load(B0_CHECKPOINT, map_location="cpu", weights_only=True)["model_state_dict"])
    models["p7_b0_frozen"] = b0_model.to(device).eval()
    for configuration in CONFIGURATIONS:
        model = model_for_configuration("l2_shufflenet_v2_x1_0"); model.load_state_dict(states[configuration]); models[configuration] = model.to(device).eval()
    all_rows = {configuration: [] for configuration in models}; metrics = {configuration: {} for configuration in models}
    for condition_index, condition in enumerate(CONDITIONS):
        generator = torch.Generator(device=device).manual_seed(420000 + condition_index) if condition["family"] == "gaussian_noise" else None
        condition_rows = {configuration: [] for configuration in models}
        for start in range(0, len(cache.development), 64):
            selected = cache.development[start:start + 64]; inputs, labels = cache.batch([row["record_id"] for row in selected], device)
            corrupted = apply_condition(inputs, condition, generator)
            for configuration, model in models.items():
                with torch.inference_mode():
                    logits = model(corrupted); probabilities = torch.softmax(logits, 1)[:, 1]; predicted = logits.argmax(1)
                for row, label, prediction, probability in zip(selected, labels.cpu().tolist(), predicted.cpu().tolist(), probabilities.cpu().tolist()):
                    condition_rows[configuration].append({"record_id": row["record_id"], "window_id": row["window_id"], "dataset": row["dataset"],
                        "class": row["class"], "label": int(label), "source_group": row["source_group"], "condition": condition["name"],
                        "family": condition["family"], "severity": condition["severity"], "value": condition["value"],
                        "prediction": int(prediction), "drone_probability": float(probability)})
        for configuration in models:
            metrics[configuration][condition["name"]] = metrics_for(condition_rows[configuration]); all_rows[configuration].extend(condition_rows[configuration])
    for configuration in models:
        clean = metrics[configuration]["clean"]["joint_source_video_equal_macro_f1"]
        for condition in CONDITIONS:
            metrics[configuration][condition["name"]]["degradation_from_clean"] = clean - metrics[configuration][condition["name"]]["joint_source_video_equal_macro_f1"]
        run_dir = OUTPUT / configuration; run_dir.mkdir(exist_ok=True)
        write_json(run_dir / "metrics.json", metrics[configuration]); write_csv_gz(run_dir / "predictions.csv.gz", all_rows[configuration])
    return metrics, all_rows


def cpu_worker(configuration: str, checkpoint: Path, destination: Path) -> dict:
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    process = psutil.Process(); before = process.memory_info().rss
    model = model_for_configuration("l2_shufflenet_v2_x1_0")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]); model.eval()
    after = process.memory_info().rss; cache = JointCache(); sample, _ = cache.batch([cache.development[0]["record_id"]], torch.device("cpu"))
    values = []
    with torch.inference_mode():
        for _ in range(30): torch.softmax(model(sample), 1)
        for _ in range(300):
            started = time.perf_counter_ns(); torch.softmax(model(sample), 1); values.append(time.perf_counter_ns() - started)
    milliseconds = np.asarray(values, dtype=np.float64) / 1e6
    result = {"configuration": configuration, "parameter_count": parameter_count(model), "checkpoint_sha256": sha256(checkpoint),
              "latency_ms_median": float(np.median(milliseconds)), "latency_ms_p95": float(np.percentile(milliseconds, 95)),
              "windows_per_second": float(1000 / np.median(milliseconds)), "model_resident_rss_delta_bytes": max(0, after - before),
              "threads": 1, "precision": "FP32", "batch_size": 1}
    write_json(destination, result); return result


def cpu_benchmarks(training: dict) -> dict:
    checkpoints = {"p7_b0_frozen": B0_CHECKPOINT, **{name: ROOT / training[name]["checkpoint"]["path"] for name in CONFIGURATIONS}}
    output = {}; environment = dict(os.environ); environment.update({"PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    for configuration, checkpoint in checkpoints.items():
        destination = OUTPUT / configuration / "cpu_efficiency.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--cpu-worker", configuration, "--checkpoint", str(checkpoint), "--worker-output", str(destination)]
        completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True)
        if completed.returncode or not destination.is_file(): raise RuntimeError(f"P7 CPU benchmark failed: {configuration}: {completed.stderr[-1000:]}")
        output[configuration] = read_json(destination)
    return output


def by_condition(rows: list[dict]) -> dict[str, list[dict]]:
    output = defaultdict(list)
    for row in rows: output[row["condition"]].append(row)
    return output


def analyze(metrics: dict, predictions: dict, efficiency: dict) -> tuple[dict, str | None]:
    b0 = metrics["p7_b0_frozen"]; b0_rows = by_condition(predictions["p7_b0_frozen"])
    corruptions = [item["name"] for item in CONDITIONS if item["family"] != "clean"]
    severe = [item["name"] for item in CONDITIONS if item["severity"] == "severe"]
    b0_mean_deg = float(np.mean([b0[name]["degradation_from_clean"] for name in corruptions])); analyses = {}
    for configuration in CONFIGURATIONS:
        current = metrics[configuration]; current_rows = by_condition(predictions[configuration])
        current_mean_deg = float(np.mean([current[name]["degradation_from_clean"] for name in corruptions]))
        clean_delta = current["clean"]["joint_source_video_equal_macro_f1"] - b0["clean"]["joint_source_video_equal_macro_f1"]
        robustness_improvement = b0_mean_deg - current_mean_deg
        clean_cell_deltas = {key: current["clean"]["dataset_class_recalls"][key] - value for key, value in b0["clean"]["dataset_class_recalls"].items()}
        severe_cell_deltas = {f"{name}/{key}": current[name]["dataset_class_recalls"][key] - value
                              for name in severe for key, value in b0[name]["dataset_class_recalls"].items()}
        latency_ratio = efficiency[configuration]["latency_ms_median"] / efficiency["p7_b0_frozen"]["latency_ms_median"]
        gates = {"clean_delta_at_least_minus_0p02": clean_delta >= -0.02,
                 "mean_degradation_reduction_at_least_0p05": robustness_improvement >= 0.05,
                 "noise_severe_strictly_improves": current["gaussian_noise_sigma_0p08"]["joint_source_video_equal_macro_f1"] > b0["gaussian_noise_sigma_0p08"]["joint_source_video_equal_macro_f1"],
                 "target_scale_severe_strictly_improves": current["target_scale_0p5"]["joint_source_video_equal_macro_f1"] > b0["target_scale_0p5"]["joint_source_video_equal_macro_f1"],
                 "clean_cell_recall_deltas_at_least_minus_0p05": all(value >= -0.05 for value in clean_cell_deltas.values()),
                 "severe_cell_recall_deltas_at_least_minus_0p05": all(value >= -0.05 for value in severe_cell_deltas.values()),
                 "parameter_count_unchanged": efficiency[configuration]["parameter_count"] == efficiency["p7_b0_frozen"]["parameter_count"],
                 "cpu_latency_ratio_at_most_1p10": latency_ratio <= 1.10}
        bootstraps = {name: paired_source_bootstrap(current_rows[name], b0_rows[name]) for name in ("clean", "gaussian_noise_sigma_0p08", "target_scale_0p5")}
        for name, value in bootstraps.items(): value["comparison"] = f"{configuration}_minus_B0/{name}"
        analyses[configuration] = {"clean_delta_vs_B0": clean_delta, "mean_ten_corruption_degradation": current_mean_deg,
            "B0_mean_ten_corruption_degradation": b0_mean_deg, "robustness_improvement_vs_B0": robustness_improvement,
            "noise_severe_macro_f1_delta": current["gaussian_noise_sigma_0p08"]["joint_source_video_equal_macro_f1"] - b0["gaussian_noise_sigma_0p08"]["joint_source_video_equal_macro_f1"],
            "target_scale_severe_macro_f1_delta": current["target_scale_0p5"]["joint_source_video_equal_macro_f1"] - b0["target_scale_0p5"]["joint_source_video_equal_macro_f1"],
            "clean_dataset_class_recall_deltas": clean_cell_deltas, "severe_dataset_class_recall_deltas": severe_cell_deltas,
            "cpu_latency_ratio_vs_B0": latency_ratio, "paired_source_video_bootstrap": bootstraps,
            "go_conditions": gates, "exploratory_go": all(gates.values())}
    passing = [name for name in CONFIGURATIONS if analyses[name]["exploratory_go"]]
    selected = max(passing, key=lambda name: (analyses[name]["robustness_improvement_vs_B0"], metrics[name]["clean"]["joint_source_video_equal_macro_f1"])) if passing else None
    return analyses, selected


def execute(device_name: str | None = None) -> dict:
    if OUTPUT.exists(): raise RuntimeError("immutable P7 output already exists")
    protocol = read_json(PROTOCOL)
    if protocol["status"] != "FROZEN_P7_TWO_RUN_ROBUST_TRAINING_PROTOCOL" or protocol["training"]["new_runs"] != 2: raise RuntimeError("P7 protocol mismatch")
    if any(protocol["lifecycle"][key] for key in ("external_test_authorized", "lat_validation_authorized", "lat_test_authorized", "third_training_configuration_authorized", "post_hoc_rescue_authorized")): raise RuntimeError("P7 forbidden lifecycle state")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu")); cache = JointCache(); plans, identity = load_s0_plans(cache)
    p6 = read_json(P6_OUTPUT / "completion.json"); b0_clean_cells = p6["metrics"]["l2_shufflenet_v2_mean"]["clean"]["dataset_class_recalls"]
    OUTPUT.mkdir(parents=True); write_json(OUTPUT / "augmentation_smoke_test.json", smoke_test()); started = time.time()
    training, states = train_two_runs(device, cache, plans, identity, b0_clean_cells)
    metrics, predictions = full_evaluation(device, cache, states)
    efficiency = cpu_benchmarks(training)
    analyses, selected = analyze(metrics, predictions, efficiency)
    decision = "P7_EXPLORATORY_GO" if selected else "P7_NO_GO"
    result = {"status": "COMPLETE_P7_TWO_RUN_ROBUST_TRAINING", "decision": decision, "selected_candidate": selected,
              "device_used_for_training_and_accuracy_evaluation": str(device), "training": training, "metrics": metrics,
              "efficiency": efficiency, "candidate_analyses": analyses, "new_training_runs_completed": 2,
              "B0_retrained": False, "third_configuration_started": False, "post_hoc_rescue_started": False,
              "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False,
              "final_paper_validation_started": False, "elapsed_seconds": time.time() - started}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result)
    return result


def dry_run() -> dict:
    cache = JointCache(); plans, identity = load_s0_plans(cache); smoke = smoke_test(); initializations = []
    for _ in CONFIGURATIONS:
        set_seed(); initializations.append(state_hash(model_for_configuration("l2_shufflenet_v2_x1_0")))
    if len(set(initializations)) != 1: raise RuntimeError("P7 paired initialization failed")
    return {"status": "PASS_P7_PREEXECUTION", "configurations": list(CONFIGURATIONS), "new_training_runs": 2,
            "gradient_windows": len(cache.gradient), "development_windows": len(cache.development),
            "s0_plan_sha256": identity["artifact_sha256"], "paired_initialization_sha256": initializations[0],
            "augmentation_smoke": smoke, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true"); parser.add_argument("--device")
    parser.add_argument("--cpu-worker", choices=("p7_b0_frozen", *CONFIGURATIONS)); parser.add_argument("--checkpoint", type=Path); parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.cpu_worker:
        if args.checkpoint is None or args.worker_output is None: raise RuntimeError("CPU worker requires checkpoint and output")
        result = cpu_worker(args.cpu_worker, args.checkpoint, args.worker_output)
    else: result = execute(args.device) if args.execute else dry_run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
