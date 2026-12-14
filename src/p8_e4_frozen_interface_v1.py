"""Frozen P8 E4 inference interface and Development-only schema rehearsal.

This module does not implement test data loading. Sealed execution remains blocked
until a separate, one-time authority is supplied to a future bound runner.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from p4_2_models_v1 import ResNet18Mean
from p5_1_mature_light_models_v1 import model_for_configuration
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, sha256
from run_p6_2_robustness_v1 import CONDITIONS, apply_condition


MODEL_CONFIGURATIONS = ("m2_resnet18_mean", "l2_shufflenet_v2_mean")
SEEDS = (42, 3407, 2027)
CHECKPOINTS = {
    ("m2_resnet18_mean", 42): ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1/m2_resnet18_mean/best_model.pth",
    ("m2_resnet18_mean", 3407): ROOT / "experiments/stage22_p8_evidence_v1/e1_multiseed_v1/m2_resnet18_mean/seed_3407/best_model.pth",
    ("m2_resnet18_mean", 2027): ROOT / "experiments/stage22_p8_evidence_v1/e1_multiseed_v1/m2_resnet18_mean/seed_2027/best_model.pth",
    ("l2_shufflenet_v2_mean", 42): ROOT / "experiments/stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1/l2_shufflenet_v2_x1_0/best_model.pth",
    ("l2_shufflenet_v2_mean", 3407): ROOT / "experiments/stage22_p8_evidence_v1/e1_multiseed_v1/l2_shufflenet_v2_mean/seed_3407/best_model.pth",
    ("l2_shufflenet_v2_mean", 2027): ROOT / "experiments/stage22_p8_evidence_v1/e1_multiseed_v1/l2_shufflenet_v2_mean/seed_2027/best_model.pth",
}
OUTPUT_COLUMNS = (
    "dataset", "split", "record_id", "window_id", "source_group", "video_id",
    "model", "seed", "checkpoint_sha256", "condition", "label",
    "bird_probability", "drone_probability", "prediction",
)


def construct_model(configuration: str) -> torch.nn.Module:
    if configuration == "m2_resnet18_mean":
        return ResNet18Mean()
    if configuration == "l2_shufflenet_v2_mean":
        return model_for_configuration("l2_shufflenet_v2_x1_0")
    raise ValueError(configuration)


def load_frozen_model(configuration: str, seed: int, expected_sha256: str | None = None) -> torch.nn.Module:
    path = CHECKPOINTS[(configuration, seed)]
    actual = sha256(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise RuntimeError(f"checkpoint identity mismatch: {configuration}/seed_{seed}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if int(payload.get("seed", seed)) != seed:
        raise RuntimeError(f"checkpoint seed mismatch: {configuration}/seed_{seed}")
    model = construct_model(configuration)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model


def condition_identity_sha256() -> str:
    payload = json.dumps(CONDITIONS, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def development_rehearsal(checkpoint_manifest: dict) -> dict:
    expected = {(row["configuration"], int(row["seed"])): row["sha256"] for row in checkpoint_manifest["checkpoints"]}
    if set(expected) != set(CHECKPOINTS):
        raise RuntimeError("checkpoint manifest does not cover the exact six-model matrix")
    cache = JointCache()
    selected = cache.development[:4]
    if len(selected) != 4 or any(row["role"] != "development" for row in selected):
        raise RuntimeError("rehearsal is not Development-only")
    inputs, _ = cache.batch([row["record_id"] for row in selected], torch.device("cpu"))
    model_checks = []
    for configuration in MODEL_CONFIGURATIONS:
        for seed in SEEDS:
            model = load_frozen_model(configuration, seed, expected[(configuration, seed)])
            with torch.inference_mode():
                logits = model(inputs)
                probabilities = torch.softmax(logits, dim=1)
            passed = (
                tuple(logits.shape) == (4, 2)
                and bool(torch.isfinite(logits).all())
                and bool(torch.isfinite(probabilities).all())
                and bool(torch.allclose(probabilities.sum(1), torch.ones(4), atol=1e-6, rtol=0))
            )
            if not passed:
                raise RuntimeError(f"Development rehearsal failed: {configuration}/seed_{seed}")
            model_checks.append({
                "configuration": configuration, "seed": seed,
                "checkpoint_sha256": expected[(configuration, seed)],
                "strict_state_dict_load": True, "input_shape": list(inputs.shape),
                "logit_shape": list(logits.shape), "finite_logits": True,
                "probabilities_sum_to_one": True, "output_columns_frozen": list(OUTPUT_COLUMNS),
            })
    operator_checks = []
    sample = inputs[:1]
    for index, condition in enumerate(CONDITIONS):
        generator = torch.Generator().manual_seed(420000 + index) if condition["family"] == "gaussian_noise" else None
        transformed = apply_condition(sample, condition, generator)
        passed = transformed.shape == sample.shape and bool(torch.isfinite(transformed).all()) and float(transformed.min()) >= 0 and float(transformed.max()) <= 1
        if not passed:
            raise RuntimeError(f"frozen condition rehearsal failed: {condition['name']}")
        operator_checks.append({"condition": condition["name"], "shape": list(transformed.shape), "range_valid": True})
    return {
        "status": "PASS_DEVELOPMENT_ONLY_E4_INTERFACE_REHEARSAL",
        "purpose": "load/output/schema/operator compatibility only; no model selection or metric comparison",
        "development_records": 4, "model_seed_pairs": 6, "conditions": len(CONDITIONS),
        "models": model_checks, "operators": operator_checks,
        "condition_identity_sha256": condition_identity_sha256(),
        "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False,
        "new_training_runs": 0, "model_selection_performed": False,
    }


def execute_sealed_test(*_args, **_kwargs):
    raise RuntimeError("E4 sealed execution is not authorized; this frozen interface contains no test loader")

