"""Run the two mature pretrained lightweight backbones for P5-1."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from p5_1_mature_light_models_v1 import CONFIGURATIONS, WEIGHT_IDENTITIES, model_for_configuration, parameter_count
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, read_json, set_seed, sha256, state_hash, write_csv, write_json
from run_p4_2_architecture_comparison_v1 import benchmark, evaluate, load_s0_plans, paired_source_bootstrap, read_csv


STAGE = ROOT / "experiments/stage19_p5_mature_light_v1"
PROTOCOL = STAGE / "P5_1_PROTOCOL_V1.json"
AUTHORITY = STAGE / "P5_1_EXECUTION_AUTHORITY_V1.json"
OUTPUT = STAGE / "p5_1_mature_light_screening_seed42_v1"
P42_OUTPUT = ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1"
P42_COMPLETION = P42_OUTPUT / "completion.json"
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 20, 4, 4


def require_authority() -> dict:
    if not AUTHORITY.is_file(): raise RuntimeError("P5-1 training blocked: authority absent")
    authority = read_json(AUTHORITY)
    required = {"status": "AUTHORIZED_P5_1_TWO_PRETRAINED_LIGHT_RUNS", "training_authorized": True,
                "authorized_new_training_runs": 2, "selected_sampler": "s0_pooled_class_balanced", "seed": 42}
    if any(authority.get(key) != value for key, value in required.items()): raise RuntimeError("P5-1 authority mismatch")
    for item in authority["bound_files"]:
        path = ROOT / item["path"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"P5-1 dependency mismatch: {item['path']}")
    for item in authority["external_bound_files"]:
        path = __import__("pathlib").Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"P5-1 pretrained-weight mismatch: {item['path']}")
    if any(authority.get(key) for key in ("kd_authorized", "multiseed_authorized", "external_test_authorized", "lat_validation_authorized", "lat_test_authorized")):
        raise RuntimeError("P5-1 forbidden authority state")
    return authority


def frozen_reference() -> tuple[dict, list[dict], dict]:
    result = read_json(P42_COMPLETION)
    reference = copy.deepcopy(result["results"]["m2_resnet18_mean"])
    predictions = read_csv(P42_OUTPUT / "m2_resnet18_mean/development_predictions.csv")
    efficiency = copy.deepcopy(result["efficiency"]["m2_resnet18_mean"])
    if len(predictions) != 2661: raise RuntimeError("frozen ResNet18 prediction identity mismatch")
    return reference, predictions, efficiency


def optimizer_for(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(({"params": model.encoder.parameters(), "lr": 1e-4},
                              {"params": model.classifier.parameters(), "lr": 1e-3}), weight_decay=1e-4)


def dry_run() -> dict:
    protocol = read_json(PROTOCOL); cache = JointCache(); _, identity = load_s0_plans(cache)
    counts, shapes, initializations = {}, {}, {}
    converted = None
    for configuration in CONFIGURATIONS:
        set_seed(); model = model_for_configuration(configuration); counts[configuration] = parameter_count(model)
        initializations[configuration] = state_hash(model)
        sample = torch.linspace(0, 1, 64 * 64).reshape(1, 1, 64, 64)
        current = ((sample.expand(-1, 3, -1, -1) - model.imagenet_mean) / model.imagenet_std).detach()
        if converted is not None and not torch.equal(current, converted): raise RuntimeError("candidate-specific input conversion detected")
        converted = current
        with torch.inference_mode(): shapes[configuration] = list(model(torch.zeros(1, 16, 1, 64, 64)).shape)
        if WEIGHT_IDENTITIES[configuration] != protocol["configurations"][configuration]["torchvision_weights"]:
            raise RuntimeError("pretrained weight identity mismatch")
    if not (counts["l1_mobilenet_v3_small"] < 1_000_000 and counts["l2_shufflenet_v2_x1_0"] < 2_000_000):
        raise RuntimeError("lightweight candidate parameter identity mismatch")
    return {"status": "PASS_P5_1_DRY_RUN", "configurations": list(CONFIGURATIONS), "new_training_runs": 2,
            "parameter_counts": counts, "initialization_sha256": initializations, "output_shapes": shapes,
            "identical_grayscale_to_rgb_and_normalization": True, "gradient_windows": len(cache.gradient),
            "development_windows": len(cache.development), "s0_plan_artifact_sha256": identity["artifact_sha256"],
            "authority_present": AUTHORITY.is_file(), "training_started": False, "external_test_accessed": False,
            "lat_validation_accessed": False, "lat_test_accessed": False}


def execute(device_name: str | None = None) -> dict:
    require_authority()
    if OUTPUT.exists(): raise RuntimeError("immutable P5-1 output already exists")
    cache = JointCache(); plans, identity = load_s0_plans(cache); reference, reference_predictions, reference_efficiency = frozen_reference()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu")); OUTPUT.mkdir(parents=True)
    results, predictions, efficiency, checkpoints, started_all = {}, {}, {"r_resnet18_mean_frozen": reference_efficiency}, [], time.time()
    for run_index, configuration in enumerate(CONFIGURATIONS):
        set_seed(); model = model_for_configuration(configuration); initialization = state_hash(model); model.to(device)
        optimizer = optimizer_for(model); best_score = -math.inf; best_epoch = 0
        best_state = best_predictions = best_domains = None; stale = 0; history = []; run_started = time.time()
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train(); losses = []
            for ids in plans[str(epoch)]:
                if any(cache.by_id[item]["role"] != "gradient" for item in ids): raise RuntimeError("Development leakage into P5-1 gradient path")
                inputs, labels = cache.batch(ids, device); optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(inputs), labels); loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
            score, domains, rows = evaluate(model, cache, device)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "joint_development_score": score,
                            "LAT_macro_f1": domains["LAT"]["source_video_equal_macro_f1"],
                            "External_macro_f1": domains["External"]["source_video_equal_macro_f1"],
                            "plan_sha256": identity["plan_sha256"]["s0_pooled_class_balanced"][str(epoch)]})
            if score > best_score + 1e-12:
                best_score, best_epoch, best_state, best_predictions, best_domains, stale = score, epoch, copy.deepcopy(model.state_dict()), rows, domains, 0
            else: stale += 1
            write_json(OUTPUT / "status.json", {"status": "RUNNING", "completed_runs": run_index, "total_runs": 2,
                       "current": configuration, "epoch": epoch, "best_epoch": best_epoch,
                       "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False})
            if epoch >= MIN_EPOCHS and stale >= PATIENCE: break
        run_dir = OUTPUT / configuration; run_dir.mkdir(); checkpoint = run_dir / "best_model.pth"
        torch.save({"model_state_dict": best_state, "configuration": configuration, "seed": 42, "selected_epoch": best_epoch,
                    "torchvision_weights": WEIGHT_IDENTITIES[configuration]}, checkpoint)
        metrics = {"configuration": configuration, "torchvision_weights": WEIGHT_IDENTITIES[configuration],
                   "input_conversion": "grayscale replicate-to-3 plus common ImageNet normalization",
                   "selected_epoch": best_epoch, "joint_development_score": best_score, "domain_metrics": best_domains,
                   "initialization_sha256": initialization, "parameter_count": parameter_count(model),
                   "training_seconds": time.time() - run_started,
                   "peak_training_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                   "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
        write_json(run_dir / "history.json", history); write_csv(run_dir / "development_predictions.csv", best_predictions); write_json(run_dir / "metrics.json", metrics)
        results[configuration] = metrics; predictions[configuration] = best_predictions
        checkpoints.append({"configuration": configuration, "path": checkpoint.relative_to(ROOT).as_posix(),
                            "size_bytes": checkpoint.stat().st_size, "sha256": sha256(checkpoint), "selected_epoch": best_epoch})
        sample, _ = cache.batch([cache.development[0]["record_id"]], torch.device("cpu"))
        timings = benchmark(model.cpu(), best_state, sample, device)
        efficiency[configuration] = {"parameter_count": parameter_count(model), "checkpoint_size_bytes": checkpoint.stat().st_size,
                                     "network_only_batch1_16_frame": timings}
        write_json(run_dir / "efficiency.json", efficiency[configuration]); torch.cuda.empty_cache()
    analyses = {}; ref_score = reference["joint_development_score"]; ref_params = reference["parameter_count"]
    ref_gpu = reference_efficiency["network_only_batch1_16_frame"]["gpu"]["latency_ms_median"]
    ref_cpu = reference_efficiency["network_only_batch1_16_frame"]["cpu"]["latency_ms_median"]
    for configuration in CONFIGURATIONS:
        bootstrap = paired_source_bootstrap(predictions[configuration], reference_predictions); bootstrap["comparison"] = f"{configuration}_minus_ResNet18"
        delta = results[configuration]["joint_development_score"] - ref_score
        recalls = {f"{dataset}_{key}": results[configuration]["domain_metrics"][dataset][key] - reference["domain_metrics"][dataset][key]
                   for dataset in ("LAT", "External") for key in ("bird_recall", "drone_recall")}
        current = efficiency[configuration]["network_only_batch1_16_frame"]
        gates = {"joint_macro_f1_at_least_0p95": results[configuration]["joint_development_score"] >= 0.95,
                 "point_margin_vs_ResNet18_at_least_minus_0p03": delta >= -0.03,
                 "bootstrap_ci95_lower_at_least_minus_0p05": bootstrap["ci95_lower"] >= -0.05,
                 "all_dataset_class_recall_deltas_at_least_minus_0p08": all(value >= -0.08 for value in recalls.values()),
                 "parameter_ratio_vs_ResNet18_at_most_0p50": results[configuration]["parameter_count"] / ref_params <= 0.50,
                 "GPU_network_latency_lower_than_ResNet18": current["gpu"]["latency_ms_median"] < ref_gpu,
                 "CPU_network_latency_lower_than_ResNet18": current["cpu"]["latency_ms_median"] < ref_cpu}
        analyses[configuration] = {"candidate_minus_ResNet18_joint_macro_f1": delta,
                                   "candidate_minus_ResNet18_recall_deltas": recalls, "paired_source_video_bootstrap": bootstrap,
                                   "parameter_ratio_vs_ResNet18": results[configuration]["parameter_count"] / ref_params,
                                   "latency_speedup_over_ResNet18": {"gpu": ref_gpu / current["gpu"]["latency_ms_median"],
                                                                    "cpu": ref_cpu / current["cpu"]["latency_ms_median"]},
                                   "practical_value_conditions": gates, "practical_value_pass": all(gates.values())}
    admissible = [name for name in CONFIGURATIONS if analyses[name]["practical_value_pass"]]
    selected = sorted(admissible, key=lambda name: (-results[name]["joint_development_score"],
                       efficiency[name]["network_only_batch1_16_frame"]["cpu"]["latency_ms_median"]))[0] if admissible else None
    result = {"status": "COMPLETE_P5_1_MATURE_LIGHT_SCREENING", "decision": "GO_PRACTICAL_LIGHTWEIGHT_CANDIDATE" if selected else "NO_GO_NO_PRACTICAL_LIGHTWEIGHT_CANDIDATE",
              "selected_candidate": selected, "seed": 42, "new_training_runs_completed": 2,
              "candidate_results": results, "ResNet18_mean_frozen": reference, "candidate_analyses": analyses,
              "efficiency": efficiency, "checkpoints": checkpoints, "authority_sha256": sha256(AUTHORITY),
              "elapsed_seconds": time.time() - started_all, "external_test_accessed": False,
              "lat_validation_accessed": False, "lat_test_accessed": False, "multiseed_started": False,
              "interpretation_boundary": "mature pretrained system comparison; no new architecture or source-invariance claim"}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2)); return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true"); parser.add_argument("--device")
    args = parser.parse_args(); result = execute(args.device) if args.execute else dry_run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
