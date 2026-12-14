"""Frozen deterministic candidate samplers for the P4-1 M0-only comparison."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict


BATCH_SIZE = 16
BATCHES_PER_EPOCH = 150
BASE_SEED = 42_170_000


def _pick(rng: random.Random, values: list[dict]) -> dict:
    if not values: raise ValueError("cannot sample an empty group")
    return values[rng.randrange(len(values))]


def pooled_class_balanced_plan(rows: list[dict], epoch: int) -> list[list[str]]:
    """Eight pooled Bird and eight pooled Drone windows per batch."""
    if epoch < 1: raise ValueError("epoch must be positive")
    by_class = {name: sorted((row for row in rows if row["class"] == name), key=lambda row: row["record_id"])
                for name in ("bird", "drone")}
    rng = random.Random(BASE_SEED + epoch); plan = []
    for _ in range(BATCHES_PER_EPOCH):
        batch = [_pick(rng, by_class[class_name])["record_id"] for class_name in ("bird", "drone") for _ in range(BATCH_SIZE // 2)]
        rng.shuffle(batch); plan.append(batch)
    return plan


def dataset_class_source_balanced_plan(rows: list[dict], epoch: int) -> list[list[str]]:
    """Four windows per dataset x class cell, choosing source then window uniformly."""
    if epoch < 1: raise ValueError("epoch must be positive")
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows: cells[(row["dataset"], row["class"])][row["source_group"]].append(row)
    required = [(dataset, class_name) for dataset in ("LAT", "External") for class_name in ("bird", "drone")]
    if any(not cells[cell] for cell in required): raise ValueError("empty dataset x class cell")
    rng = random.Random(BASE_SEED + epoch); plan = []
    for _ in range(BATCHES_PER_EPOCH):
        batch = []
        for cell in required:
            sources = sorted(cells[cell])
            for _ in range(BATCH_SIZE // 4):
                source = sources[rng.randrange(len(sources))]
                batch.append(_pick(rng, cells[cell][source])["record_id"])
        rng.shuffle(batch); plan.append(batch)
    return plan


def plan_sha256(plan: list[list[str]]) -> str:
    return hashlib.sha256("\n".join("\0".join(batch) for batch in plan).encode("utf-8")).hexdigest().upper()
