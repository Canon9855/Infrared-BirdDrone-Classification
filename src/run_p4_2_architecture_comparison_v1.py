"""Execute the frozen P4-2 four-model accuracy--efficiency comparison."""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import math
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from p4_2_models_v1 import CONFIGURATIONS, frozen_initial_models, parameter_count, trainable_parameter_count
from run_p4_1_sampler_screening_v1 import (
    JointCache, ROOT, evaluate as _unused_evaluate, read_json, set_seed, sha256, source_equal_metrics,
    state_hash, write_csv, write_json,
)


STAGE = ROOT / "experiments/stage17_p4_lite_v1"
PROTOCOL = STAGE / "P4_2_PROTOCOL_V1.json"
AUTHORITY = STAGE / "P4_2_EXECUTION_AUTHORITY_V1.json"
PLANS = STAGE / "p4_1_preexecution/p4_1_sampler_plans_v1.json.gz"
PLAN_IDENTITY = STAGE / "p4_1_preexecution/p4_1_sampler_plan_identity_v1.json"
P41_COMPLETION = STAGE / "p4_1_sampler_screening_seed42_v1/completion.json"
P41_M0 = STAGE / "p4_1_sampler_screening_seed42_v1/s0_pooled_class_balanced"
OUTPUT = STAGE / "p4_2_architecture_comparison_seed42_v1"
NEW_CONFIGURATIONS = CONFIGURATIONS[1:]
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 20, 4, 4


def _model_component_hash(module: torch.nn.Module) -> str:
    digest = __import__("hashlib").sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8")); digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest().upper()


def load_s0_plans(cache: JointCache) -> tuple[dict, dict]:
    identity = read_json(PLAN_IDENTITY)
    if sha256(PLANS) != identity["artifact_sha256"]:
        raise RuntimeError("frozen sampler artifact hash mismatch")
    with gzip.open(PLANS, "rt", encoding="utf-8") as stream:
        all_plans = json.load(stream)
    plans = all_plans["s0_pooled_class_balanced"]
    gradient_ids = {row["record_id"] for row in cache.gradient}
    for epoch in range(1, MAX_EPOCHS + 1):
        plan = plans[str(epoch)]
        if len(plan) != 150 or any(len(batch) != 16 for batch in plan):
            raise RuntimeError("S0 plan cardinality mismatch")
        if any(item not in gradient_ids for batch in plan for item in batch):
            raise RuntimeError("development record entered an S0 gradient plan")
        if __import__("p4_samplers_v1").plan_sha256(plan) != identity["plan_sha256"]["s0_pooled_class_balanced"][str(epoch)]:
            raise RuntimeError("S0 plan content hash mismatch")
    return plans, identity


def require_authority() -> dict:
    if not AUTHORITY.is_file():
        raise RuntimeError("P4-2 training blocked: execution authority is absent")
    authority = read_json(AUTHORITY)
    required = {
        "status": "AUTHORIZED_P4_2_THREE_NEW_RUNS_PLUS_FROZEN_M0",
        "training_authorized": True,
        "authorized_new_training_runs": 3,
        "comparison_models": 4,
        "selected_sampler": "s0_pooled_class_balanced",
    }
    if any(authority.get(key) != value for key, value in required.items()):
        raise RuntimeError("P4-2 training blocked: authority state mismatch")
    for item in authority.get("bound_files", []):
        path = ROOT / item["path"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"P4-2 training blocked: bound dependency mismatch: {item['path']}")
    for item in authority.get("external_bound_files", []):
        path = Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"P4-2 training blocked: external dependency mismatch: {item['path']}")
    if authority.get("external_test_authorized") or authority.get("lat_validation_authorized") or authority.get("lat_test_authorized"):
        raise RuntimeError("P4-2 training blocked: sealed-set authority mismatch")
    return authority


@torch.no_grad()
def evaluate(model: torch.nn.Module, cache: JointCache, device: torch.device) -> tuple[float, dict, list[dict]]:
    model.eval(); predictions = []
    for start in range(0, len(cache.development), 32):
        selected = cache.development[start:start + 32]; ids = [row["record_id"] for row in selected]
        inputs, labels = cache.batch(ids, device); logits = model(inputs); probabilities = torch.softmax(logits, 1)[:, 1]
        for row, label, prediction, probability in zip(selected, labels.cpu().numpy(), logits.argmax(1).cpu().numpy(), probabilities.cpu().numpy()):
            predictions.append({"record_id": row["record_id"], "window_id": row["window_id"], "dataset": row["dataset"],
                                "class": row["class"], "label": int(label), "source_group": row["source_group"],
                                "prediction": int(prediction), "drone_probability": float(probability)})
    domains = {dataset: source_equal_metrics([row for row in predictions if row["dataset"] == dataset]) for dataset in ("LAT", "External")}
    score = float(np.mean([domains[dataset]["source_video_equal_macro_f1"] for dataset in ("LAT", "External")]))
    return score, domains, predictions


def optimizer_for(configuration: str, model: torch.nn.Module) -> torch.optim.Optimizer:
    if configuration == "m1_light_gru":
        return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    encoder_ids = {id(parameter) for parameter in model.encoder.parameters()}
    backbone = [parameter for parameter in model.parameters() if id(parameter) in encoder_ids]
    head = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    return torch.optim.AdamW(({"params": backbone, "lr": 1e-4}, {"params": head, "lr": 1e-3}), weight_decay=1e-4)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def frozen_m0_result(models: dict[str, torch.nn.Module]) -> tuple[dict, list[dict], dict]:
    completion = read_json(P41_COMPLETION)
    if completion["selected_sampler"] != "s0_pooled_class_balanced":
        raise RuntimeError("P4-1 did not freeze S0")
    source = completion["results"]["s0_pooled_class_balanced"]
    checkpoint_item = next(item for item in completion["checkpoints"] if item["configuration"] == "s0_pooled_class_balanced")
    checkpoint = ROOT / checkpoint_item["path"]
    if sha256(checkpoint) != checkpoint_item["sha256"]:
        raise RuntimeError("frozen M0 checkpoint mismatch")
    if state_hash(models["m0_light_mean"]) != source["initialization_sha256"]:
        raise RuntimeError("M0 paired initialization cannot be reproduced")
    predictions = read_csv(P41_M0 / "development_predictions.csv")
    if len(predictions) != 2661:
        raise RuntimeError("frozen M0 prediction cardinality mismatch")
    metrics = copy.deepcopy(source)
    metrics.update({"configuration": "m0_light_mean", "provenance": "reused frozen P4-1 S0 run",
                    "checkpoint_sha256": checkpoint_item["sha256"], "trainable_parameter_count": parameter_count(models["m0_light_mean"])})
    return metrics, predictions, checkpoint_item


def _metric_from_sampled_groups(group_stats: dict, sampled: list[str]) -> float:
    class_f1 = []
    for class_id in (0, 1):
        tp = fp = fn = 0.0
        for group in sampled:
            stats = group_stats[group]; tp += stats[class_id][0]; fp += stats[class_id][1]; fn += stats[class_id][2]
        class_f1.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(class_f1))


def paired_source_bootstrap(first: list[dict], second: list[dict], iterations: int = 10_000) -> dict:
    if [row["record_id"] for row in first] != [row["record_id"] for row in second]:
        raise RuntimeError("paired bootstrap prediction identities differ")
    tables = []
    for rows in (first, second):
        by_group = defaultdict(list)
        for row in rows: by_group[(row["dataset"], row["class"], row["source_group"])].append(row)
        stats = {}
        for identity, group_rows in by_group.items():
            size = len(group_rows); values = {}
            for class_id in (0, 1):
                tp = sum(int(row["label"]) == class_id and int(row["prediction"]) == class_id for row in group_rows) / size
                fp = sum(int(row["label"]) != class_id and int(row["prediction"]) == class_id for row in group_rows) / size
                fn = sum(int(row["label"]) == class_id and int(row["prediction"]) != class_id for row in group_rows) / size
                values[class_id] = (tp, fp, fn)
            stats[identity] = values
        tables.append(stats)
    strata = defaultdict(list)
    for row in first:
        key = (row["dataset"], row["class"])
        identity = (row["dataset"], row["class"], row["source_group"])
        if identity not in strata[key]: strata[key].append(identity)
    rng = random.Random(42_240_002); deltas = []
    for _ in range(iterations):
        domain_scores = [[], []]
        for dataset in ("LAT", "External"):
            sampled = []
            for class_name in ("bird", "drone"):
                groups = sorted(strata[(dataset, class_name)])
                sampled.extend(groups[rng.randrange(len(groups))] for _ in groups)
            for index, table in enumerate(tables): domain_scores[index].append(_metric_from_sampled_groups(table, sampled))
        deltas.append(float(np.mean(domain_scores[0]) - np.mean(domain_scores[1])))
    values = np.asarray(deltas)
    return {"comparison": "M0_minus_M3", "iterations": iterations, "seed": 42_240_002,
            "mean": float(values.mean()), "ci95_lower": float(np.quantile(values, 0.025)),
            "ci95_upper": float(np.quantile(values, 0.975))}


def benchmark(model: torch.nn.Module, state: dict, sample: torch.Tensor, device: torch.device) -> dict:
    model.load_state_dict(state); model.eval()
    results = {}
    for name, target, warmup, repeats in (("gpu", device, 50, 500), ("cpu", torch.device("cpu"), 20, 200)):
        if name == "gpu" and target.type != "cuda": continue
        model.to(target); tensor = sample.to(target); values = []
        if target.type == "cuda": torch.cuda.reset_peak_memory_stats(target)
        with torch.inference_mode():
            for _ in range(warmup): model(tensor)
            if target.type == "cuda": torch.cuda.synchronize(target)
            for _ in range(repeats):
                if target.type == "cuda": torch.cuda.synchronize(target)
                started = time.perf_counter(); model(tensor)
                if target.type == "cuda": torch.cuda.synchronize(target)
                values.append((time.perf_counter() - started) * 1000.0)
        results[name] = {"warmup_windows": warmup, "timed_windows": repeats,
                         "latency_ms_median": float(np.median(values)), "latency_ms_p95": float(np.quantile(values, 0.95)),
                         "windows_per_second_from_median": 1000.0 / float(np.median(values)),
                         "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(target)) if target.type == "cuda" else 0}
        model.cpu()
    return results


def dry_run() -> dict:
    cache = JointCache(); plans, identity = load_s0_plans(cache); set_seed(); models = frozen_initial_models()
    counts = {name: parameter_count(model) for name, model in models.items()}
    if counts["m0_light_mean"] != 24674 or counts["m1_light_gru"] != 38786:
        raise RuntimeError("lightweight model parameter identity mismatch")
    if _model_component_hash(models["m0_light_mean"].stem.layers) != _model_component_hash(models["m1_light_gru"].frame_layers):
        raise RuntimeError("M0/M1 frame-stem initialization is not paired")
    if _model_component_hash(models["m2_resnet18_mean"].encoder) != _model_component_hash(models["m3_resnet18_lstm"].encoder):
        raise RuntimeError("M2/M3 ResNet initialization is not paired")
    with torch.inference_mode():
        shapes = {name: list(model(torch.zeros(1, 16, 1, 64, 64)).shape) for name, model in models.items()}
    if set(map(tuple, shapes.values())) != {(1, 2)}: raise RuntimeError("P4-2 output shape mismatch")
    return {"status": "PASS_P4_2_DRY_RUN", "comparison_models": list(CONFIGURATIONS), "new_training_runs": list(NEW_CONFIGURATIONS),
            "frozen_m0_reused": True, "selected_sampler": "s0_pooled_class_balanced", "parameter_counts": counts,
            "output_shapes": shapes, "gradient_windows": len(cache.gradient), "development_windows": len(cache.development),
            "s0_plan_artifact_sha256": identity["artifact_sha256"], "authority_present": AUTHORITY.is_file(),
            "training_started": False, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}


def execute(device_name: str | None = None) -> dict:
    authority = require_authority()
    if OUTPUT.exists(): raise RuntimeError("immutable P4-2 output already exists")
    cache = JointCache(); plans, identity = load_s0_plans(cache)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(); base_models = frozen_initial_models()
    light_stem_hash = _model_component_hash(base_models["m0_light_mean"].stem.layers)
    if light_stem_hash != _model_component_hash(base_models["m1_light_gru"].frame_layers): raise RuntimeError("light paired initialization failed")
    resnet_hash = _model_component_hash(base_models["m2_resnet18_mean"].encoder)
    if resnet_hash != _model_component_hash(base_models["m3_resnet18_lstm"].encoder): raise RuntimeError("ResNet paired initialization failed")
    initializations = {name: state_hash(model) for name, model in base_models.items()}
    base_states = {name: copy.deepcopy(model.state_dict()) for name, model in base_models.items()}
    results, predictions_by_model, checkpoints = {}, {}, []
    m0_metrics, m0_predictions, m0_checkpoint = frozen_m0_result(base_models)
    results["m0_light_mean"] = m0_metrics; predictions_by_model["m0_light_mean"] = m0_predictions
    checkpoints.append({"configuration": "m0_light_mean", "reused": True, **{key: m0_checkpoint[key] for key in ("path", "size_bytes", "sha256", "selected_epoch")}})
    OUTPUT.mkdir(parents=True); started_all = time.time()
    for run_index, configuration in enumerate(NEW_CONFIGURATIONS):
        set_seed(); model = base_models[configuration]; model.load_state_dict(copy.deepcopy(base_states[configuration])); model.to(device)
        optimizer = optimizer_for(configuration, model); best_score = -math.inf; best_epoch = 0
        best_state = best_predictions = best_domains = None; stale = 0; history = []; run_started = time.time()
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train(); losses = []
            for ids in plans[str(epoch)]:
                if any(cache.by_id[item]["role"] != "gradient" for item in ids): raise RuntimeError("development leakage into gradient path")
                inputs, labels = cache.batch(ids, device); optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(inputs), labels); loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
            score, domains, predictions = evaluate(model, cache, device)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "joint_development_score": score,
                            "LAT_macro_f1": domains["LAT"]["source_video_equal_macro_f1"],
                            "External_macro_f1": domains["External"]["source_video_equal_macro_f1"],
                            "plan_sha256": identity["plan_sha256"]["s0_pooled_class_balanced"][str(epoch)]})
            if score > best_score + 1e-12:
                best_score, best_epoch, best_state, best_predictions, best_domains, stale = score, epoch, copy.deepcopy(model.state_dict()), predictions, domains, 0
            else: stale += 1
            write_json(OUTPUT / "status.json", {"status": "RUNNING", "completed_new_runs": run_index, "total_new_runs": 3,
                       "comparison_models": 4, "current": configuration, "epoch": epoch, "best_epoch": best_epoch,
                       "external_validation_role": "development", "external_test_accessed": False,
                       "lat_validation_accessed": False, "lat_test_accessed": False})
            if epoch >= MIN_EPOCHS and stale >= PATIENCE: break
        training_seconds = time.time() - run_started
        peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        run_dir = OUTPUT / configuration; run_dir.mkdir(); checkpoint = run_dir / "best_model.pth"
        torch.save({"model_state_dict": best_state, "configuration": configuration, "seed": 42, "selected_epoch": best_epoch}, checkpoint)
        write_json(run_dir / "history.json", history); write_csv(run_dir / "development_predictions.csv", best_predictions)
        metrics = {"configuration": configuration, "provenance": "new P4-2 training", "selected_epoch": best_epoch,
                   "joint_development_score": best_score, "domain_metrics": best_domains,
                   "initialization_sha256": initializations[configuration], "shared_component_initialization_sha256": light_stem_hash if configuration == "m1_light_gru" else resnet_hash,
                   "parameter_count": parameter_count(model), "trainable_parameter_count": trainable_parameter_count(model),
                   "training_seconds": training_seconds, "peak_training_cuda_allocated_bytes": peak_memory,
                   "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
        write_json(run_dir / "metrics.json", metrics); results[configuration] = metrics; predictions_by_model[configuration] = best_predictions
        checkpoints.append({"configuration": configuration, "reused": False, "path": checkpoint.relative_to(ROOT).as_posix(),
                            "size_bytes": checkpoint.stat().st_size, "sha256": sha256(checkpoint), "selected_epoch": best_epoch})
        model.cpu(); torch.cuda.empty_cache()

    # Freeze a copy of the reused M0 predictions inside the P4-2 result tree.
    m0_dir = OUTPUT / "m0_light_mean"; m0_dir.mkdir(); write_csv(m0_dir / "development_predictions.csv", m0_predictions); write_json(m0_dir / "metrics.json", m0_metrics)
    sample, _ = cache.batch([cache.development[0]["record_id"]], torch.device("cpu")); efficiency = {}
    for configuration in CONFIGURATIONS:
        model = base_models[configuration]
        if configuration == "m0_light_mean":
            state = torch.load(ROOT / m0_checkpoint["path"], map_location="cpu", weights_only=True)["model_state_dict"]
        else:
            state = torch.load(ROOT / next(item["path"] for item in checkpoints if item["configuration"] == configuration), map_location="cpu", weights_only=True)["model_state_dict"]
        timings = benchmark(model, state, sample, device)
        efficiency[configuration] = {"parameter_count": parameter_count(model), "trainable_parameter_count": trainable_parameter_count(model),
                                     "checkpoint_size_bytes": next(item["size_bytes"] for item in checkpoints if item["configuration"] == configuration),
                                     "network_only_batch1_16_frame": timings}
        write_json(OUTPUT / configuration / "efficiency.json", efficiency[configuration])

    bootstrap = paired_source_bootstrap(predictions_by_model["m0_light_mean"], predictions_by_model["m3_resnet18_lstm"])
    deltas = {name: results[name]["joint_development_score"] - results["m0_light_mean"]["joint_development_score"] for name in CONFIGURATIONS[1:]}
    recall_deltas = {f"{dataset}_{key}": results["m0_light_mean"]["domain_metrics"][dataset][key] - results["m3_resnet18_lstm"]["domain_metrics"][dataset][key]
                     for dataset in ("LAT", "External") for key in ("bird_recall", "drone_recall")}
    point_noninferior = results["m0_light_mean"]["joint_development_score"] - results["m3_resnet18_lstm"]["joint_development_score"] >= -0.02
    recall_safe = all(value >= -0.10 for value in recall_deltas.values())
    ci_safe = bootstrap["ci95_lower"] >= -0.05
    gpu_speedup = efficiency["m3_resnet18_lstm"]["network_only_batch1_16_frame"]["gpu"]["latency_ms_median"] / efficiency["m0_light_mean"]["network_only_batch1_16_frame"]["gpu"]["latency_ms_median"] if device.type == "cuda" else None
    memory_factor = efficiency["m3_resnet18_lstm"]["network_only_batch1_16_frame"]["gpu"]["peak_cuda_allocated_bytes"] / efficiency["m0_light_mean"]["network_only_batch1_16_frame"]["gpu"]["peak_cuda_allocated_bytes"] if device.type == "cuda" else None
    resource_gate = device.type == "cuda" and (gpu_speedup >= 2.0 or memory_factor >= 2.0)
    result = {"status": "COMPLETE_P4_2_FOUR_MODEL_COMPARISON", "primary_comparison": "M0 versus M3 non-inferiority and resource trade-off",
              "secondary_comparisons": {"M1_minus_M0": "incremental temporal value under lightweight stem",
                                        "M3_minus_M2": "incremental temporal value under ResNet18",
                                        "M2_minus_M0": "practical system comparison confounded by ImageNet pretraining"},
              "frozen_sampler": "s0_pooled_class_balanced", "seed": 42, "new_training_runs_completed": 3,
              "frozen_m0_reused": True, "results": results, "joint_score_delta_vs_m0": deltas,
              "m0_minus_m3_recall_deltas": recall_deltas, "paired_source_video_bootstrap": bootstrap,
              "efficiency": efficiency, "primary_gates": {"point_noninferiority_margin_minus_0p02": point_noninferior,
                  "all_dataset_class_recall_deltas_at_least_minus_0p10": recall_safe,
                  "bootstrap_ci_lower_at_least_minus_0p05": ci_safe, "at_least_one_network_resource_advantage": resource_gate,
                  "network_latency_speedup_m3_over_m0": gpu_speedup, "peak_memory_reduction_factor_m3_over_m0": memory_factor,
                  "end_to_end_latency_gate_deferred_to_p4_3": True},
              "checkpoints": checkpoints, "paired_initialization": {"M0_M1_frame_stem_sha256": light_stem_hash, "M2_M3_resnet18_sha256": resnet_hash},
              "authority_sha256": sha256(AUTHORITY), "runtime": {"device": str(device), "platform": platform.platform(),
                  "torch": torch.__version__, "elapsed_seconds": time.time() - started_all},
              "external_validation_role": "development", "external_test_accessed": False,
              "lat_validation_accessed": False, "lat_test_accessed": False, "p4_3_started": False,
              "interpretation_boundary": "M0/M1 versus pretrained M2/M3 is a practical system trade-off, not a pure architecture causal ablation."}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result); return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true"); parser.add_argument("--device")
    args = parser.parse_args(); result = execute(args.device) if args.execute else dry_run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
