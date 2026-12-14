"""Run P9 development-only temporal and modern-baseline supplements."""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from p9_supplementary_models_v1 import VariableFrameShuffleNetMean, parameter_count, strong_baseline
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, sha256, source_equal_metrics, state_hash, write_csv
from run_p4_2_architecture_comparison_v1 import load_s0_plans


STAGE = ROOT / "experiments/stage25_p9_supplementary_baselines_v1"
CACHE_DIR = STAGE / "temporal_common_base32_v1"
OUTPUT = STAGE / "results_v1"
SEEDS = (42, 3407, 2027)
TEMPORAL = {"t01_shufflenet_mean": [16], "t08_shufflenet_mean": [0,4,9,13,18,22,27,31],
            "t16_shufflenet_mean": [0,2,4,6,8,10,12,14,17,19,21,23,25,27,29,31],
            "t32_shufflenet_mean": list(range(32))}
STRONG = ("r2plus1d18", "yolo26n_cls_mean")
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 20, 4, 4


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def read_gzip_csv(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream: return list(csv.DictReader(stream))


class TemporalCache:
    def __init__(self, positions: list[int]):
        completion = json.loads((CACHE_DIR / "completion.json").read_text(encoding="utf-8"))
        for name, item in completion["artifacts"].items():
            path = CACHE_DIR / name
            if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
                raise RuntimeError(f"P9 cache identity mismatch: {name}")
        self.rows = read_gzip_csv(CACHE_DIR / "common_manifest.csv.gz")
        self.by_id = {r["record_id"]: r for r in self.rows}
        self.gradient = sorted((r for r in self.rows if r["role"] == "gradient"), key=lambda r: r["record_id"])
        self.development = sorted((r for r in self.rows if r["role"] == "development"), key=lambda r: r["record_id"])
        self.array = np.load(CACHE_DIR / "target_only_base32_uint8.npy", mmap_mode="r")
        self.positions = positions
        with gzip.open(CACHE_DIR / "sampler_plans.json.gz", "rt", encoding="utf-8") as stream: self.plans = json.load(stream)
        if {r["source_group"] for r in self.gradient} & {r["source_group"] for r in self.development}:
            raise RuntimeError("P9 gradient/development source overlap")

    def batch(self, ids: list[str], device):
        rows = [self.by_id[i] for i in ids]
        values = np.asarray([self.array[int(r["common_cache_index"])][self.positions] for r in rows], dtype=np.float32) / 255.0
        return torch.from_numpy(values).unsqueeze(2).to(device), torch.tensor([int(r["label"]) for r in rows], dtype=torch.long, device=device)


def per_source(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows: groups[(row["dataset"], row["source_group"], row["class"])].append(row)
    return [{"dataset": k[0], "source_group": k[1], "class": k[2], "windows": len(v),
             "recall": float(np.mean([int(r["prediction"]) == int(r["label"]) for r in v]))}
            for k, v in sorted(groups.items())]


@torch.no_grad()
def evaluate(model, cache, device, batch_size: int, use_amp: bool = False):
    model.eval(); predictions = []
    for start in range(0, len(cache.development), batch_size):
        selected = cache.development[start:start + batch_size]; inputs, labels = cache.batch([r["record_id"] for r in selected], device)
        with torch.cuda.amp.autocast(enabled=use_amp): logits = model(inputs)
        probabilities = torch.softmax(logits.float(), 1)[:, 1]
        for row, label, prediction, probability in zip(selected, labels.cpu().numpy(), logits.argmax(1).cpu().numpy(), probabilities.cpu().numpy()):
            predictions.append({"record_id": row["record_id"], "window_id": row["window_id"], "dataset": row["dataset"], "class": row["class"],
                                "label": int(label), "source_group": row["source_group"], "prediction": int(prediction), "drone_probability": float(probability)})
    domains = {d: source_equal_metrics([r for r in predictions if r["dataset"] == d]) for d in ("LAT", "External")}
    return float(np.mean([domains[d]["source_video_equal_macro_f1"] for d in domains])), domains, predictions


def optimizer_for(model):
    return torch.optim.AdamW(({"params": model.encoder.parameters(), "lr": 1e-4}, {"params": model.classifier.parameters(), "lr": 1e-3}), weight_decay=1e-4)


def train_one(configuration: str, seed: int, cache, plans: dict, device, microbatch: int, eval_batch: int, use_amp: bool = False):
    run_dir = OUTPUT / configuration / f"seed_{seed}"
    if (run_dir / "metrics.json").is_file(): return
    set_seed(seed)
    model = VariableFrameShuffleNetMean() if configuration in TEMPORAL else strong_baseline(configuration)
    initialization = state_hash(model); parameters = parameter_count(model); model.to(device); optimizer = optimizer_for(model)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_score, best_epoch, stale = -math.inf, 0, 0
    best_state = best_predictions = best_domains = None; history = []; started = time.time()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); losses = []
        for ids in plans[str(epoch)]:
            if any(cache.by_id[i]["role"] != "gradient" for i in ids): raise RuntimeError("development leakage into P9 gradient path")
            optimizer.zero_grad(set_to_none=True); weighted_loss = 0.0
            for start in range(0, len(ids), microbatch):
                subset = ids[start:start + microbatch]; inputs, labels = cache.batch(subset, device)
                with torch.cuda.amp.autocast(enabled=use_amp): loss = F.cross_entropy(model(inputs), labels)
                scaler.scale(loss * len(subset) / len(ids)).backward()
                weighted_loss += float(loss.detach().cpu()) * len(subset) / len(ids)
            scaler.step(optimizer); scaler.update(); losses.append(weighted_loss)
        optimizer.zero_grad(set_to_none=True)
        score, domains, predictions = evaluate(model, cache, device, eval_batch, use_amp)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "joint_development_score": score,
                        "LAT_macro_f1": domains["LAT"]["source_video_equal_macro_f1"], "External_macro_f1": domains["External"]["source_video_equal_macro_f1"]})
        if score > best_score + 1e-12:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            best_predictions, best_domains, stale = predictions, domains, 0
        else: stale += 1
        write_json(OUTPUT / "status.json", {"status": "RUNNING", "configuration": configuration, "seed": seed, "epoch": epoch,
                   "best_epoch": best_epoch, "best_score": best_score, "sealed_access": {"external_test": False, "lat_validation": False, "lat_test": False}})
        if epoch >= MIN_EPOCHS and stale >= PATIENCE: break
    run_dir.mkdir(parents=True, exist_ok=True); checkpoint = run_dir / "best_model.pth"
    torch.save({"model_state_dict": best_state, "configuration": configuration, "seed": seed, "selected_epoch": best_epoch}, checkpoint)
    metrics = {"configuration": configuration, "seed": seed, "selected_epoch": best_epoch, "joint_development_score": best_score,
               "domain_metrics": best_domains, "parameters": parameters, "initialization_sha256": initialization,
               "checkpoint_sha256": sha256(checkpoint), "training_seconds": time.time() - started,
               "training_precision": "cuda_amp" if use_amp else "float32",
               "peak_training_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
               "development_only": True, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
    write_json(run_dir / "history.json", history); write_csv(run_dir / "development_predictions.csv", best_predictions)
    write_csv(run_dir / "per_source_video.csv", per_source(best_predictions)); write_json(run_dir / "metrics.json", metrics)
    model.cpu(); del model, optimizer; torch.cuda.empty_cache()


def execute(section: str, device_name: str | None):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu")); OUTPUT.mkdir(parents=True, exist_ok=True)
    if section in {"temporal", "all"}:
        for configuration, positions in TEMPORAL.items():
            cache = TemporalCache(positions)
            for seed in SEEDS: train_one(configuration, seed, cache, cache.plans[str(seed)], device, microbatch=16 if len(positions) <= 8 else 8, eval_batch=32 if len(positions) <= 8 else 16)
            del cache
    if section in {"strong", "all"}:
        cache = JointCache(); plans, _ = load_s0_plans(cache)
        for configuration in STRONG:
            for seed in SEEDS:
                train_one(configuration, seed, cache, plans, device,
                          microbatch=16,
                          eval_batch=64 if configuration == "r2plus1d18" else 32,
                          use_amp=device.type == "cuda")
    completed = sum((OUTPUT / c / f"seed_{s}" / "metrics.json").is_file() for c in [*TEMPORAL, *STRONG] for s in SEEDS)
    result = {"status": "COMPLETE" if completed == 18 else "PARTIAL", "completed_runs": completed, "total_runs": 18,
              "temporal_configurations": list(TEMPORAL), "strong_baselines": list(STRONG), "seeds": list(SEEDS),
              "development_only": True, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result); return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true"); parser.add_argument("--section", choices=("temporal","strong","all"), default="all"); parser.add_argument("--device")
    args = parser.parse_args()
    result = execute(args.section, args.device) if args.execute else {"status": "READY", "planned_runs": 18, "training_started": False}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
