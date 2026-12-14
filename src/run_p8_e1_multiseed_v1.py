"""P8 E1: frozen multiseed repeats for ResNet18-Mean and ShuffleNetV2-Mean."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from p4_2_models_v1 import ResNet18Mean
from p5_1_mature_light_models_v1 import model_for_configuration
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, sha256, state_hash, write_csv, write_json
from run_p4_2_architecture_comparison_v1 import evaluate, load_s0_plans, read_csv


STAGE = ROOT / "experiments/stage22_p8_evidence_v1"
OUTPUT = STAGE / "e1_multiseed_v1"
SEEDS = (3407, 2027)
CONFIGURATIONS = ("m2_resnet18_mean", "l2_shufflenet_v2_mean")
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 20, 4, 4
HISTORICAL = {
    "m2_resnet18_mean": ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1/m2_resnet18_mean",
    "l2_shufflenet_v2_mean": ROOT / "experiments/stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1/l2_shufflenet_v2_x1_0",
}


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def construct(configuration: str) -> torch.nn.Module:
    if configuration == "m2_resnet18_mean":
        return ResNet18Mean()
    if configuration == "l2_shufflenet_v2_mean":
        return model_for_configuration("l2_shufflenet_v2_x1_0")
    raise ValueError(configuration)


def optimizer_for(configuration: str, model: torch.nn.Module) -> torch.optim.Optimizer:
    if configuration == "m2_resnet18_mean":
        backbone = model.encoder.parameters(); head = model.classifier.parameters()
    else:
        backbone = model.encoder.parameters(); head = model.classifier.parameters()
    return torch.optim.AdamW(({"params": backbone, "lr": 1e-4}, {"params": head, "lr": 1e-3}), weight_decay=1e-4)


def per_source(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["source_group"], row["class"])].append(row)
    return [{"dataset": key[0], "source_group": key[1], "class": key[2], "windows": len(values),
             "recall": float(np.mean([int(v["prediction"]) == int(v["label"]) for v in values]))}
            for key, values in sorted(groups.items())]


def metric_row(configuration: str, seed: int, metrics: dict) -> dict:
    row = {"configuration": configuration, "seed": seed, "joint_development_macro_f1": metrics["joint_development_score"]}
    for dataset in ("LAT", "External"):
        domain = metrics["domain_metrics"][dataset]
        row.update({f"{dataset}_macro_f1": domain["source_video_equal_macro_f1"],
                    f"{dataset}_bird_recall": domain["bird_recall"], f"{dataset}_drone_recall": domain["drone_recall"]})
    return row


def aggregate() -> dict:
    rows = []
    for configuration in CONFIGURATIONS:
        historical = json.loads((HISTORICAL[configuration] / "metrics.json").read_text(encoding="utf-8"))
        rows.append(metric_row(configuration, 42, historical))
        for seed in SEEDS:
            metrics = json.loads((OUTPUT / configuration / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
            rows.append(metric_row(configuration, seed, metrics))
    write_csv(OUTPUT / "e1_per_seed_metrics.csv", rows)
    summaries = {}
    numeric = [key for key in rows[0] if key not in {"configuration", "seed"}]
    for configuration in CONFIGURATIONS:
        selected = [row for row in rows if row["configuration"] == configuration]
        summaries[configuration] = {
            key: {"mean": float(np.mean([float(row[key]) for row in selected])),
                  "sample_sd": float(np.std([float(row[key]) for row in selected], ddof=1)),
                  "values": {str(row["seed"]): float(row[key]) for row in selected}}
            for key in numeric
        }
    result = {"status": "COMPLETE_P8_E1_FOUR_NEW_RUNS", "seeds": [42, *SEEDS],
              "new_training_runs_completed": 4, "configurations": list(CONFIGURATIONS),
              "summary": summaries, "development_only": True, "external_test_accessed": False,
              "lat_validation_accessed": False, "lat_test_accessed": False,
              "model_selection_changed": False, "hyperparameter_search_performed": False}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result)
    return result


def execute(device_name: str | None = None) -> dict:
    if OUTPUT.exists():
        raise RuntimeError("immutable P8 E1 output already exists")
    cache = JointCache(); plans, identity = load_s0_plans(cache)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    OUTPUT.mkdir(parents=True)
    completed = 0
    for seed in SEEDS:
        for configuration in CONFIGURATIONS:
            set_seed(seed); model = construct(configuration); initialization = state_hash(model); model.to(device)
            optimizer = optimizer_for(configuration, model)
            best_score, best_epoch, stale = -math.inf, 0, 0
            best_state = best_predictions = best_domains = None
            history = []; started = time.time()
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
            for epoch in range(1, MAX_EPOCHS + 1):
                model.train(); losses = []
                for ids in plans[str(epoch)]:
                    if any(cache.by_id[item]["role"] != "gradient" for item in ids):
                        raise RuntimeError("development leakage into P8 E1 gradient path")
                    inputs, labels = cache.batch(ids, device); optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(inputs), labels); loss.backward(); optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                score, domains, predictions = evaluate(model, cache, device)
                history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "joint_development_score": score,
                                "LAT_macro_f1": domains["LAT"]["source_video_equal_macro_f1"],
                                "External_macro_f1": domains["External"]["source_video_equal_macro_f1"],
                                "plan_sha256": identity["plan_sha256"]["s0_pooled_class_balanced"][str(epoch)]})
                if score > best_score + 1e-12:
                    best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
                    best_predictions, best_domains, stale = predictions, domains, 0
                else:
                    stale += 1
                write_json(OUTPUT / "status.json", {"status": "RUNNING_E1", "completed_runs": completed, "total_runs": 4,
                           "current": f"{configuration}/seed_{seed}", "epoch": epoch, "best_epoch": best_epoch,
                           "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False})
                if epoch >= MIN_EPOCHS and stale >= PATIENCE: break
            run_dir = OUTPUT / configuration / f"seed_{seed}"; run_dir.mkdir(parents=True)
            checkpoint = run_dir / "best_model.pth"
            weight_identity = "ResNet18_Weights.IMAGENET1K_V1" if configuration == "m2_resnet18_mean" else "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1"
            torch.save({"model_state_dict": best_state, "configuration": configuration, "seed": seed,
                        "selected_epoch": best_epoch, "torchvision_weights": weight_identity}, checkpoint)
            metrics = {"configuration": configuration, "seed": seed, "selected_epoch": best_epoch,
                       "joint_development_score": best_score, "domain_metrics": best_domains,
                       "initialization_sha256": initialization, "loader_plan_artifact_sha256": identity["artifact_sha256"],
                       "training_seconds": time.time() - started,
                       "peak_training_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                       "checkpoint_sha256": sha256(checkpoint), "development_only": True,
                       "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
            write_json(run_dir / "history.json", history); write_csv(run_dir / "development_predictions.csv", best_predictions)
            write_csv(run_dir / "per_source_video.csv", per_source(best_predictions)); write_json(run_dir / "metrics.json", metrics)
            completed += 1; model.cpu(); torch.cuda.empty_cache()
    return aggregate()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true"); parser.add_argument("--device")
    args = parser.parse_args()
    if not args.execute:
        result = {"status": "READY_P8_E1", "new_runs": 4, "seeds": list(SEEDS), "training_started": False,
                  "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
    else:
        result = execute(args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
