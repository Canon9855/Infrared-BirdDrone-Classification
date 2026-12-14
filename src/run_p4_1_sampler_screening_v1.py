"""P4-1 M0 sampler runner. Execution is fail-closed until a separate authority exists."""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ordinal_s1_model_v1 import SingleBranchOrdinalS1, parameter_count
from p4_samplers_v1 import dataset_class_source_balanced_plan, plan_sha256, pooled_class_balanced_plan


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "experiments/stage17_p4_lite_v1"
P40 = STAGE / "p4_0"
MANIFEST = P40 / "p4_joint_train_development_manifest_v1.csv.gz"
PROTOCOL = STAGE / "P4_0_PROTOCOL_V1.json"
MODEL_SPEC = STAGE / "P4_MODEL_FAIRNESS_SPEC_V1.json"
SAMPLER_SPEC = STAGE / "P4_SAMPLER_SCREENING_SPEC_V1.json"
PLANS = STAGE / "p4_1_preexecution/p4_1_sampler_plans_v1.json.gz"
PLAN_IDENTITY = STAGE / "p4_1_preexecution/p4_1_sampler_plan_identity_v1.json"
AUTHORITY = STAGE / "P4_1_EXECUTION_AUTHORITY_V1.json"
OUTPUT = STAGE / "p4_1_sampler_screening_seed42_v1"
LAT_ARRAY = ROOT / "experiments/stage13_lat_to_external_zeroshot_v1/cache_lat_train_only_v1/z2_lat_target_only_uint8.npy"
EXT_ARRAY = ROOT / "experiments/stage12_external_baseline_v1/cache_train_validation_v1/e2_target_only_uint8.npy"
CONFIGURATIONS = ("s0_pooled_class_balanced", "s1_dataset_class_source_balanced")
MAX_EPOCHS, MIN_EPOCHS, PATIENCE, BATCH_SIZE = 20, 4, 4, 16


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""): digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))


def read_manifest() -> list[dict[str, str]]:
    with gzip.open(MANIFEST, "rt", encoding="utf-8-sig", newline="") as stream: return list(csv.DictReader(stream))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: raise RuntimeError(f"empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def set_seed() -> None:
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def state_hash(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8")); digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest().upper()


class JointCache:
    def __init__(self):
        self.rows = read_manifest(); self.by_id = {row["record_id"]: row for row in self.rows}
        if len(self.rows) != 7339 or len(self.by_id) != len(self.rows): raise RuntimeError("joint manifest identity mismatch")
        self.gradient = sorted((r for r in self.rows if r["role"] == "gradient"), key=lambda r: r["record_id"])
        self.development = sorted((r for r in self.rows if r["role"] == "development"), key=lambda r: r["record_id"])
        if len(self.gradient) != 4678 or len(self.development) != 2661: raise RuntimeError("joint role count mismatch")
        gradient_groups = {r["source_group"] for r in self.gradient}; development_groups = {r["source_group"] for r in self.development}
        if gradient_groups & development_groups: raise RuntimeError("gradient/development source overlap")
        self.lat = np.load(LAT_ARRAY, mmap_mode="r"); self.external = np.load(EXT_ARRAY, mmap_mode="r")

    def batch(self, record_ids: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self.by_id[value] for value in record_ids]
        if any(row["role"] not in {"gradient", "development"} for row in rows): raise RuntimeError("inadmissible role")
        frames = [self.lat[int(row["cache_index"])] if row["dataset"] == "LAT" else self.external[int(row["cache_index"])] for row in rows]
        inputs = torch.from_numpy(np.asarray(frames, dtype=np.float32) / 255.0).unsqueeze(2).to(device)
        labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long, device=device)
        return inputs, labels


def source_equal_metrics(rows: list[dict]) -> dict:
    counts = Counter(row["source_group"] for row in rows); recalls, f1s = [], []
    for class_id in (0, 1):
        tp = fp = fn = 0.0
        for row in rows:
            weight = 1.0 / counts[row["source_group"]]; label, prediction = int(row["label"]), int(row["prediction"])
            tp += weight * (label == class_id and prediction == class_id)
            fp += weight * (label != class_id and prediction == class_id)
            fn += weight * (label == class_id and prediction != class_id)
        recalls.append(0.0 if tp + fn == 0 else tp / (tp + fn)); f1s.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return {"source_video_equal_macro_f1": float(np.mean(f1s)), "bird_recall": recalls[0], "drone_recall": recalls[1],
            "balanced_accuracy": float(np.mean(recalls)), "windows": len(rows), "source_videos": len(counts)}


@torch.no_grad()
def evaluate(model, cache: JointCache, rows: list[dict], device) -> tuple[float, dict, list[dict]]:
    model.eval(); predictions = []
    for start in range(0, len(rows), 64):
        selected = rows[start:start + 64]; ids = [row["record_id"] for row in selected]
        inputs, labels = cache.batch(ids, device); logits = model(inputs); probabilities = torch.softmax(logits, 1)[:, 1]
        for row, label, prediction, probability in zip(selected, labels.cpu().numpy(), logits.argmax(1).cpu().numpy(), probabilities.cpu().numpy()):
            predictions.append({"record_id": row["record_id"], "window_id": row["window_id"], "dataset": row["dataset"],
                                "class": row["class"], "label": int(label), "source_group": row["source_group"],
                                "prediction": int(prediction), "drone_probability": float(probability)})
    by_domain = {dataset: source_equal_metrics([r for r in predictions if r["dataset"] == dataset]) for dataset in ("LAT", "External")}
    joint = float(np.mean([by_domain[dataset]["source_video_equal_macro_f1"] for dataset in ("LAT", "External")]))
    return joint, by_domain, predictions


def load_plans(cache: JointCache) -> tuple[dict, dict]:
    if not PLANS.is_file() or not PLAN_IDENTITY.is_file(): raise RuntimeError("frozen sampler plans are missing")
    with gzip.open(PLANS, "rt", encoding="utf-8") as stream: plans = json.load(stream)
    identity = read_json(PLAN_IDENTITY)
    if sha256(PLANS) != identity["artifact_sha256"] or identity["manifest_sha256"] != sha256(MANIFEST):
        raise RuntimeError("sampler plan identity mismatch")
    gradient_ids = {row["record_id"] for row in cache.gradient}
    for configuration in CONFIGURATIONS:
        for epoch in range(1, MAX_EPOCHS + 1):
            plan = plans[configuration][str(epoch)]
            if len(plan) != 150 or any(len(batch) != 16 for batch in plan): raise RuntimeError("sampler plan cardinality mismatch")
            if any(item not in gradient_ids for batch in plan for item in batch): raise RuntimeError("non-gradient recipient in training plan")
            if plan_sha256(plan) != identity["plan_sha256"][configuration][str(epoch)]: raise RuntimeError("plan content hash mismatch")
    return plans, identity


def require_training_authority() -> dict:
    if not AUTHORITY.is_file(): raise RuntimeError("P4-1 training blocked: separate execution authority is absent")
    authority = read_json(AUTHORITY)
    if authority.get("status") != "AUTHORIZED_P4_1_TWO_RUN_EXECUTION" or authority.get("training_authorized") is not True or authority.get("authorized_runs") != 2:
        raise RuntimeError("P4-1 training blocked: authority is not active")
    for item in authority.get("bound_files", []):
        path = ROOT / item["path"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"P4-1 training blocked: bound dependency mismatch: {item['path']}")
    return authority


def dry_run() -> dict:
    protocol, model_spec, sampler_spec = read_json(PROTOCOL), read_json(MODEL_SPEC), read_json(SAMPLER_SPEC)
    if protocol["status"] != "FROZEN_P4_0_DESIGN_ONLY_NO_TRAINING" or protocol["lifecycle"]["external_test_authorized"] is not False:
        raise RuntimeError("P4 protocol mismatch")
    cache = JointCache(); plans, identity = load_plans(cache)
    set_seed(); model = SingleBranchOrdinalS1()
    if parameter_count(model) != model_spec["models"]["m0_light_mean"]["expected_parameters"]: raise RuntimeError("M0 parameter identity mismatch")
    result = {"status": "PASS_P4_1_DRY_RUN_TRAINING_STILL_BLOCKED", "configurations": list(CONFIGURATIONS),
              "planned_runs": 2, "authorized_runs": 0, "gradient_windows": len(cache.gradient),
              "development_windows": len(cache.development), "initialization_sha256": state_hash(model),
              "plan_artifact_sha256": identity["artifact_sha256"], "training_authority_present": AUTHORITY.is_file(),
              "training_started": False, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
    return result


def execute(device_name: str | None = None) -> dict:
    authority = require_training_authority()
    if OUTPUT.exists(): raise RuntimeError("immutable P4-1 output already exists")
    cache = JointCache(); plans, identity = load_plans(cache); device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(); base = SingleBranchOrdinalS1(); base_state = copy.deepcopy(base.state_dict()); initialization = state_hash(base); del base
    OUTPUT.mkdir(parents=True); results, checkpoints = {}, []; started = time.time()
    for config_index, configuration in enumerate(CONFIGURATIONS):
        set_seed(); model = SingleBranchOrdinalS1(); model.load_state_dict(copy.deepcopy(base_state)); model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_score = -1.0; best_epoch = 0; best_state = best_predictions = best_domains = None; stale = 0; history = []
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train(); losses = []
            for ids in plans[configuration][str(epoch)]:
                if any(cache.by_id[item]["role"] != "gradient" for item in ids): raise RuntimeError("development leakage into gradient path")
                inputs, labels = cache.batch(ids, device); optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(inputs), labels); loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
            score, domains, predictions = evaluate(model, cache, cache.development, device)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "joint_development_score": score,
                            "LAT_macro_f1": domains["LAT"]["source_video_equal_macro_f1"],
                            "External_macro_f1": domains["External"]["source_video_equal_macro_f1"],
                            "plan_sha256": identity["plan_sha256"][configuration][str(epoch)]})
            if score > best_score + 1e-12: best_score, best_epoch, best_state, best_predictions, best_domains, stale = score, epoch, copy.deepcopy(model.state_dict()), predictions, domains, 0
            else: stale += 1
            write_json(OUTPUT / "status.json", {"status": "TRAINING", "completed_runs": config_index, "total_runs": 2,
                       "current": configuration, "epoch": epoch, "best_epoch": best_epoch, "external_validation_role": "development",
                       "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False})
            if epoch >= MIN_EPOCHS and stale >= PATIENCE: break
        run_dir = OUTPUT / configuration; run_dir.mkdir(); checkpoint = run_dir / "best_model.pth"
        torch.save({"model_state_dict": best_state, "configuration": configuration, "seed": 42, "selected_epoch": best_epoch}, checkpoint)
        write_json(run_dir / "history.json", history); write_csv(run_dir / "development_predictions.csv", best_predictions)
        metrics = {"configuration": configuration, "selected_epoch": best_epoch, "joint_development_score": best_score,
                   "domain_metrics": best_domains, "initialization_sha256": initialization, "parameter_count": parameter_count(model),
                   "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
        write_json(run_dir / "metrics.json", metrics); results[configuration] = metrics
        checkpoints.append({"configuration": configuration, "path": checkpoint.relative_to(ROOT).as_posix(), "size_bytes": checkpoint.stat().st_size,
                            "sha256": sha256(checkpoint), "selected_epoch": best_epoch})
    s0, s1 = results[CONFIGURATIONS[0]], results[CONFIGURATIONS[1]]
    recall_safe = all(s1["domain_metrics"][dataset][key] - s0["domain_metrics"][dataset][key] >= -0.05
                      for dataset in ("LAT", "External") for key in ("bird_recall", "drone_recall"))
    select_s1 = s1["joint_development_score"] - s0["joint_development_score"] >= 0.01 and recall_safe
    selected = CONFIGURATIONS[1] if select_s1 else CONFIGURATIONS[0]
    result = {"status": "COMPLETE_P4_1_TWO_RUN_SAMPLER_SCREENING", "selected_sampler": selected,
              "selection_reason": "S1 passed both frozen gates" if select_s1 else "S1 failed at least one frozen gate; S0 selected by default",
              "results": results, "checkpoints": checkpoints, "authority_sha256": sha256(AUTHORITY),
              "external_validation_role": "development", "external_test_accessed": False,
              "lat_validation_accessed": False, "lat_test_accessed": False, "p4_2_started": False,
              "elapsed_seconds": time.time() - started}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result); return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true"); parser.add_argument("--device")
    args = parser.parse_args()
    result = execute(args.device) if args.execute else dry_run(); print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
