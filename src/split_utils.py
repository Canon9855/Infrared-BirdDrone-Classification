"""Utilities for leakage-resistant, source-group video splits.

The split unit is a source recording rather than a 16-frame window.  Multiple
track/sequence folders inferred to come from the same recording are always
assigned to the same train/validation/test partition.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_LABELS = {"bird": 0, "drone": 1}


def natural_key(value: str):
    return [int(token) if token.isdigit() else token.lower()
            for token in re.split(r"(\d+)", value)]


def infer_source_group(class_name: str, sequence: str) -> str:
    """Infer a conservative source-recording key from the folder name.

    Bird folders map one-to-one to the available ``video_N.mp4`` files.
    Drone folders ending in a track index are grouped by recording timestamp.
    The legacy 01/02 clips are conservatively grouped by their leading source
    id.  A generated CSV lets researchers correct any uncertain inference.
    """
    class_name = class_name.lower()
    if class_name == "bird":
        return sequence

    patterns = (
        r"^(20\d{6}_\d{6}_\d+)_\d+_IR$",
        r"^(3700000000002_\d{6})_\d+_IR$",
    )
    for pattern in patterns:
        match = re.match(pattern, sequence, flags=re.IGNORECASE)
        if match:
            return match.group(1)

    legacy = re.match(r"^(0[12])_", sequence)
    if legacy:
        return f"legacy_{legacy.group(1)}"

    return sequence


def scan_sequences(
    class_roots: Mapping[str, str],
    seq_len: int,
    group_overrides: Optional[Mapping[str, str]] = None,
) -> List[dict]:
    rows: List[dict] = []
    overrides = group_overrides or {}
    for class_name, root_dir in class_roots.items():
        images_dir = Path(root_dir) / "images"
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Missing images directory: {images_dir}")
        folders = sorted((p for p in images_dir.iterdir() if p.is_dir()),
                         key=lambda p: natural_key(p.name))
        for folder in folders:
            frame_count = sum(
                1 for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            override_key = f"{class_name}:{folder.name}"
            source_group = overrides.get(
                override_key, infer_source_group(class_name, folder.name)
            )
            rows.append({
                "class": class_name,
                "label": CLASS_LABELS[class_name],
                "sequence": folder.name,
                "source_group": source_group,
                "group_id": f"{class_name}:{source_group}",
                "frames": frame_count,
                "windows": frame_count // seq_len,
            })
    return rows


def read_group_mapping(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not path or not os.path.exists(path):
        return mapping
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            mapping[f"{row['class']}:{row['sequence']}"] = row["source_group"]
    return mapping


def write_group_mapping(path: str, rows: Iterable[dict], overwrite: bool = False):
    if os.path.exists(path) and not overwrite:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class", "sequence", "source_group", "frames", "windows"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})


def assign_group_splits(
    rows: List[dict],
    seed: int,
    ratios=(0.70, 0.15, 0.15),
) -> List[dict]:
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("Split ratios must contain train/val/test and sum to 1")

    assignment: Dict[str, str] = {}
    for class_name in CLASS_LABELS:
        class_rows = [row for row in rows if row["class"] == class_name]
        groups = sorted({row["group_id"] for row in class_rows}, key=natural_key)
        group_windows = Counter()
        for row in class_rows:
            group_windows[row["group_id"]] += row["windows"]
        rng = random.Random(f"{seed}:{class_name}")
        count = len(groups)
        if count < 3:
            raise ValueError(f"Need at least 3 source groups for {class_name}, got {count}")

        n_train = max(1, int(round(count * ratios[0])))
        n_val = max(1, int(round(count * ratios[1])))
        if n_train + n_val >= count:
            n_train = max(1, count - 2)
            n_val = 1
        n_test = count - n_train - n_val

        # Keep the number of source groups fixed while selecting a deterministic
        # combination whose window totals are close to the requested ratios.
        # This avoids a few long recordings dominating validation or test.
        total_windows = max(1, sum(group_windows.values()))
        best_order = None
        best_score = float("inf")
        candidates = list(groups)
        for _ in range(25000):
            rng.shuffle(candidates)
            train_groups = candidates[:n_train]
            val_groups = candidates[n_train:n_train + n_val]
            test_groups = candidates[n_train + n_val:]
            totals = (
                sum(group_windows[group] for group in train_groups),
                sum(group_windows[group] for group in val_groups),
                sum(group_windows[group] for group in test_groups),
            )
            score = sum(
                ((actual / total_windows) - target) ** 2
                for actual, target in zip(totals, ratios)
            )
            if score < best_score:
                best_score = score
                best_order = list(candidates)
                if score < 1e-8:
                    break

        boundaries = (n_train, n_train + n_val)
        for index, group_id in enumerate(best_order):
            split = "train" if index < boundaries[0] else (
                "val" if index < boundaries[1] else "test"
            )
            assignment[group_id] = split

    output = []
    for row in rows:
        item = dict(row)
        item["split"] = assignment[row["group_id"]]
        output.append(item)
    validate_manifest_rows(output)
    return output


def validate_manifest_rows(rows: Iterable[dict]):
    group_splits = defaultdict(set)
    sequence_keys = set()
    for row in rows:
        key = (row["class"], row["sequence"])
        if key in sequence_keys:
            raise ValueError(f"Duplicate sequence in manifest: {key}")
        sequence_keys.add(key)
        group_splits[row["group_id"]].add(row["split"])
    leaked = {group: splits for group, splits in group_splits.items() if len(splits) > 1}
    if leaked:
        raise ValueError(f"Source-group leakage detected: {leaked}")


def manifest_summary(rows: Iterable[dict]) -> dict:
    summary = {}
    rows = list(rows)
    for split in ("train", "val", "test"):
        summary[split] = {}
        for class_name in CLASS_LABELS:
            selected = [row for row in rows
                        if row["split"] == split and row["class"] == class_name]
            summary[split][class_name] = {
                "source_groups": len({row["group_id"] for row in selected}),
                "sequences": len(selected),
                "frames": sum(row["frames"] for row in selected),
                "windows": sum(row["windows"] for row in selected),
            }
    return summary


def save_manifest(path: str, rows: List[dict], metadata: Optional[dict] = None):
    validate_manifest_rows(rows)
    payload = {
        "version": 1,
        "metadata": metadata or {},
        "summary": manifest_summary(rows),
        "sequences": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    validate_manifest_rows(payload["sequences"])
    return payload


def require_verified_manifest(path: str, allow_unverified=False) -> dict:
    """Reject candidate data splits unless a caller explicitly requests debug use."""
    payload = load_manifest(path)
    status = payload.get("metadata", {}).get("split_status", "candidate")
    if status != "verified_final" and not allow_unverified:
        raise RuntimeError(
            "Unverified candidate split: formal training is blocked. "
            "Obtain evidence-backed original_video_id mappings and regenerate a "
            "verified_final manifest. For non-publication debugging only, pass "
            "--allow-unverified-candidate."
        )
    return payload


def sequences_for_split(path: str, class_name: str, split: str) -> List[str]:
    payload = load_manifest(path)
    sequences = [row["sequence"] for row in payload["sequences"]
                 if row["class"] == class_name and row["split"] == split]
    if not sequences:
        raise ValueError(f"No {class_name} sequences assigned to split={split}")
    return sorted(sequences, key=natural_key)
