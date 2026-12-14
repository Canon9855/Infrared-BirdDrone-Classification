"""Frozen E4 source-group statistics and paired cluster bootstrap.

The resampling unit is a source video/group within dataset and class.  Window
rows and model seeds are never treated as independent bootstrap observations.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


DATASETS = ("External", "LAT")
CLASSES = (0, 1)


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denominator = 2.0 * tp + fp + fn
    return np.divide(2.0 * tp, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator != 0)


def source_group_equal_metrics(rows: list[dict]) -> dict:
    """Compute metrics after assigning equal total weight to every source group."""
    if not rows:
        raise RuntimeError("metrics require non-empty prediction rows")
    counts = Counter(str(row["source_group"]) for row in rows)
    recalls, f1s = [], []
    for class_id in CLASSES:
        tp = fp = fn = 0.0
        for row in rows:
            weight = 1.0 / counts[str(row["source_group"])]
            label, prediction = int(row["label"]), int(row["prediction"])
            tp += weight * (label == class_id and prediction == class_id)
            fp += weight * (label != class_id and prediction == class_id)
            fn += weight * (label == class_id and prediction != class_id)
        recalls.append(0.0 if tp + fn == 0 else tp / (tp + fn))
        f1s.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    by_group = defaultdict(list)
    for row in rows:
        by_group[str(row["source_group"])].append(row)
    per_group = {
        group: {
            "label": int(selected[0]["label"]),
            "windows": len(selected),
            "recall": float(np.mean([int(row["prediction"]) == int(row["label"]) for row in selected])),
        }
        for group, selected in sorted(by_group.items())
    }
    return {
        "source_group_equal_macro_f1": float(np.mean(f1s)),
        "balanced_accuracy": float(np.mean(recalls)),
        "bird_recall": float(recalls[0]),
        "drone_recall": float(recalls[1]),
        "worst_source_group_recall": min(item["recall"] for item in per_group.values()),
        "windows": len(rows),
        "source_groups": len(counts),
        "per_source_group": per_group,
    }


def condition_metrics(rows: list[dict]) -> dict:
    domains = {}
    for dataset in DATASETS:
        selected = [row for row in rows if row["dataset"] == dataset]
        domains[dataset] = source_group_equal_metrics(selected)
    return {
        "datasets": domains,
        "equal_dataset_mean_macro_f1": float(np.mean([
            domains[dataset]["source_group_equal_macro_f1"] for dataset in DATASETS
        ])),
    }


def _group_contributions(rows: list[dict]) -> tuple[list[tuple[str, int, str]], np.ndarray]:
    grouped = defaultdict(list)
    for row in rows:
        key = (str(row["dataset"]), int(row["label"]), str(row["source_group"]))
        grouped[key].append(row)
    keys, values = [], []
    for key, selected in sorted(grouped.items()):
        label = key[1]
        if any(int(row["label"]) != label for row in selected):
            raise RuntimeError("a source group contains mixed labels")
        scale = 1.0 / len(selected)
        contribution = []
        for class_id in CLASSES:
            tp = sum(int(row["label"]) == class_id and int(row["prediction"]) == class_id for row in selected) * scale
            fp = sum(int(row["label"]) != class_id and int(row["prediction"]) == class_id for row in selected) * scale
            fn = sum(int(row["label"]) == class_id and int(row["prediction"]) != class_id for row in selected) * scale
            contribution.extend((tp, fp, fn))
        keys.append(key)
        values.append(contribution)
    return keys, np.asarray(values, dtype=np.float64)


def _bootstrap_counts(keys: list[tuple[str, int, str]], iterations: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.zeros((iterations, len(keys)), dtype=np.int16)
    for dataset in DATASETS:
        for class_id in CLASSES:
            indices = np.asarray([index for index, key in enumerate(keys) if key[:2] == (dataset, class_id)])
            if len(indices) == 0:
                raise RuntimeError(f"missing bootstrap cell: {dataset}/class_{class_id}")
            draws = rng.integers(0, len(indices), size=(iterations, len(indices)))
            for iteration in range(iterations):
                output[iteration, indices] = np.bincount(draws[iteration], minlength=len(indices))
    return output


def _dataset_macro_f1(values: np.ndarray, keys: list[tuple[str, int, str]], counts: np.ndarray, dataset: str) -> np.ndarray:
    indices = np.asarray([index for index, key in enumerate(keys) if key[0] == dataset])
    confusion = counts[:, indices] @ values[indices]
    f1_zero = _f1(confusion[:, 0], confusion[:, 1], confusion[:, 2])
    f1_one = _f1(confusion[:, 3], confusion[:, 4], confusion[:, 5])
    return (f1_zero + f1_one) / 2.0


def paired_source_group_bootstrap(
    reference_rows_by_seed: dict[int, list[dict]],
    candidate_rows_by_seed: dict[int, list[dict]],
    *,
    iterations: int = 10_000,
    seed: int = 20_261_013,
) -> dict:
    """Paired candidate-reference CI, with seed differences averaged per resample."""
    if iterations != 10_000 or seed != 20_261_013:
        raise RuntimeError("E4 bootstrap iterations/seed are frozen")
    seeds = sorted(reference_rows_by_seed)
    if seeds != sorted(candidate_rows_by_seed) or seeds != [42, 2027, 3407]:
        raise RuntimeError("bootstrap requires the exact paired three-seed matrix")
    reference_values, candidate_values, canonical_keys = {}, {}, None
    for model_rows, destination in ((reference_rows_by_seed, reference_values), (candidate_rows_by_seed, candidate_values)):
        for model_seed in seeds:
            keys, values = _group_contributions(model_rows[model_seed])
            if canonical_keys is None:
                canonical_keys = keys
            if keys != canonical_keys:
                raise RuntimeError("paired bootstrap source groups are not identical")
            destination[model_seed] = values
    assert canonical_keys is not None
    counts = _bootstrap_counts(canonical_keys, iterations, seed)
    differences = []
    domain_differences = {dataset: [] for dataset in DATASETS}
    for model_seed in seeds:
        per_dataset = {}
        for dataset in DATASETS:
            reference = _dataset_macro_f1(reference_values[model_seed], canonical_keys, counts, dataset)
            candidate = _dataset_macro_f1(candidate_values[model_seed], canonical_keys, counts, dataset)
            domain_differences[dataset].append(candidate - reference)
            per_dataset[dataset] = candidate - reference
        differences.append(np.mean(np.stack([per_dataset[dataset] for dataset in DATASETS]), axis=0))
    averaged = np.mean(np.stack(differences), axis=0)

    def summarize(values: np.ndarray) -> dict:
        return {
            "mean": float(values.mean()),
            "ci95_lower": float(np.percentile(values, 2.5)),
            "ci95_upper": float(np.percentile(values, 97.5)),
        }

    return {
        "iterations": iterations,
        "seed": seed,
        "resampling_unit": "source_group_stratified_by_dataset_and_class",
        "paired_models": True,
        "seed_differences_averaged_within_each_resample": True,
        "seeds_are_not_independent_units": True,
        "candidate_minus_reference_equal_dataset_mean": summarize(averaged),
        "candidate_minus_reference_by_dataset": {
            dataset: summarize(np.mean(np.stack(domain_differences[dataset]), axis=0))
            for dataset in DATASETS
        },
    }
