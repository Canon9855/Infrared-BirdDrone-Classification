"""Freeze the conservative split and exact eligible 16-frame windows for v2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def natural_key(value: str):
    return [int(token) if token.isdigit() else token.lower()
            for token in re.split(r"(\d+)", value)]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def valid_yolo_label(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            _, xc, yc, width, height = map(float, parts[:5])
            if (0 <= xc <= 1 and 0 <= yc <= 1 and
                    0 < width <= 1 and 0 < height <= 1):
                return True
    except (OSError, ValueError):
        return False
    return False


def expected_label_content(row: dict[str, str]) -> str:
    if row["final_status"] != "confirmed_box":
        return ""
    x1, y1, x2, y2 = map(float, row["box_normalized_xyxy"].split())
    class_id = 1 if row["class"] == "bird" else 0
    return (
        f"{class_id} {(x1 + x2) / 2:.10f} {(y1 + y2) / 2:.10f} "
        f"{x2 - x1:.10f} {y2 - y1:.10f}"
    )


def summarize(rows: list[dict]) -> dict:
    result = {}
    for split in ("train", "val", "test"):
        result[split] = {}
        for class_name in ("bird", "drone"):
            selected = [row for row in rows
                        if row["split"] == split and row["class"] == class_name]
            result[split][class_name] = {
                "source_groups": len({row["group_id"] for row in selected}),
                "sequences": len(selected),
                "frames": sum(row["frames"] for row in selected),
                "eligible_frames": sum(row["eligible_frames"] for row in selected),
                "excluded_or_unusable_frames": sum(
                    row["excluded_or_unusable_frames"] for row in selected
                ),
                "windows": sum(row["windows"] for row in selected),
            }
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-manifest",
        default=("data/audit_working/02_provenance_review/conservative_groups/"
                 "candidate_conservative_split_seed20260716.json"),
    )
    parser.add_argument(
        "--v2-root",
        default="data/audit_working/05_verified_labels/v2_20260722",
    )
    parser.add_argument(
        "--audit-dir",
        default="data/audit_working/06_final_dataset_audit/v2_20260722",
    )
    parser.add_argument(
        "--output-manifest",
        default=("data/audit_working/07_verified_manifest/"
                 "verified_conservative_split_seed20260716_v2.json"),
    )
    parser.add_argument("--seq-len", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate_path = Path(args.candidate_manifest).resolve()
    v2_root = Path(args.v2_root).resolve()
    audit_dir = Path(args.audit_dir).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    if audit_dir.exists() or output_manifest.exists():
        raise FileExistsError("Refusing to overwrite a frozen audit or manifest")

    v2_manifest_path = v2_root / "version_manifest.json"
    v2_manifest = json.loads(v2_manifest_path.read_text(encoding="utf-8"))
    if (v2_manifest.get("status") !=
            "final_zero_bbox_review_resolved_labels_frozen"):
        raise RuntimeError("v2 is not marked as a frozen resolved label version")

    resolution_path = v2_root / "final_zero_bbox_resolution.csv"
    resolution = read_csv(resolution_path)
    if len(resolution) != 8389:
        raise RuntimeError(f"Expected 8,389 audited frames, got {len(resolution)}")
    resolution_counts = Counter(row["final_status"] for row in resolution)
    if dict(resolution_counts) != v2_manifest["final_zero_bbox_8389_counts"]:
        raise RuntimeError("v2 resolution counts disagree with its manifest")

    label_mismatches = []
    for row in resolution:
        label_path = (v2_root / "labels" / row["class"] / row["sequence"] /
                      f"{Path(row['frame_name']).stem}.txt")
        actual = label_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip() if label_path.is_file() else ""
        expected = expected_label_content(row)
        if actual != expected:
            label_mismatches.append(str(label_path))
    if label_mismatches:
        raise RuntimeError(
            f"v2 label-content validation failed for {len(label_mismatches)} frames; "
            f"first={label_mismatches[0]}"
        )

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    sequence_rows = candidate["sequences"]
    if len(sequence_rows) != 150:
        raise RuntimeError(f"Expected 150 sequences, got {len(sequence_rows)}")
    roots = {
        "bird": Path(os.environ.get("SIVP_LAT_BIRD_FRAMES", str(Path(os.environ.get("SIVP_LAT_ROOT", "local_inputs/LAT")) / "birdpicture"))),
        "drone": Path(os.environ.get("SIVP_LAT_DRONE_FRAMES", str(Path(os.environ.get("SIVP_LAT_ROOT", "local_inputs/LAT")) / "dronepicture"))),
    }
    windows: list[dict[str, object]] = []
    final_sequences = []
    window_counter = 0
    for source in sequence_rows:
        class_name = source["class"]
        sequence = source["sequence"]
        image_dir = roots[class_name] / "images" / sequence
        label_dir = v2_root / "labels" / class_name / sequence
        image_paths = sorted(
            (path for path in image_dir.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda path: natural_key(path.name),
        )
        usable = [
            valid_yolo_label(label_dir / f"{path.stem}.txt")
            for path in image_paths
        ]
        sequence_window_count = 0
        index = 0
        while index < len(image_paths):
            if not usable[index]:
                index += 1
                continue
            run_start = index
            while index < len(image_paths) and usable[index]:
                index += 1
            run_end = index
            for start in range(run_start, run_end - args.seq_len + 1, args.seq_len):
                end = start + args.seq_len
                names = [path.name for path in image_paths[start:end]]
                window_counter += 1
                sequence_window_count += 1
                name_digest = hashlib.sha256(
                    "\n".join(names).encode("utf-8")
                ).hexdigest().upper()
                windows.append({
                    "window_id": f"W{window_counter:06d}",
                    "split": source["split"],
                    "class": class_name,
                    "label": source["label"],
                    "source_group": source["source_group"],
                    "group_id": source["group_id"],
                    "sequence": sequence,
                    "start_index": start,
                    "end_index_exclusive": end,
                    "first_frame": names[0],
                    "last_frame": names[-1],
                    "frame_names_sha256": name_digest,
                })
        item = dict(source)
        item["frames"] = len(image_paths)
        item["eligible_frames"] = sum(usable)
        item["excluded_or_unusable_frames"] = len(usable) - sum(usable)
        item["windows"] = sequence_window_count
        final_sequences.append(item)

    if not windows:
        raise RuntimeError("No eligible windows were generated")
    split_class_counts = Counter((row["split"], row["class"]) for row in windows)
    if any(split_class_counts[(split, class_name)] == 0
           for split in ("train", "val", "test")
           for class_name in ("bird", "drone")):
        raise RuntimeError("At least one split/class has no eligible windows")
    group_splits = defaultdict(set)
    for row in final_sequences:
        group_splits[row["group_id"]].add(row["split"])
    crossings = {key: values for key, values in group_splits.items()
                 if len(values) != 1}
    if crossings:
        raise RuntimeError(f"Conservative source-group leakage: {crossings}")

    audit_dir.mkdir(parents=True)
    window_path = audit_dir / "verified_windows.csv"
    acceptance_path = audit_dir / "final_conservative_group_acceptance.csv"
    write_csv(window_path, windows)
    acceptance = [{
        "class": row["class"],
        "sequence": row["sequence"],
        "source_group": row["source_group"],
        "group_id": row["group_id"],
        "split": row["split"],
        "decision": "accepted_conservative_no_split",
        "interpretation": (
            "risk-minimizing collection-session group; not asserted as exact original-video identity"
        ),
    } for row in final_sequences]
    write_csv(acceptance_path, acceptance)

    metadata = {
        "split_seed": candidate["metadata"]["split_seed"],
        "seq_len": args.seq_len,
        "ratios": candidate["metadata"]["ratios"],
        "split_status": "verified_final",
        "split_basis": "frozen conservative source-session grouping",
        "source_identity_claim": (
            "Conservative groups prevent plausible leakage; they are not claimed "
            "to reconstruct exact original-video identities."
        ),
        "candidate_manifest": str(candidate_path),
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "verified_label_root": str(v2_root / "labels"),
        "verified_label_version_manifest": str(v2_manifest_path),
        "verified_label_version_manifest_sha256": sha256_file(v2_manifest_path),
        "frame_resolution_csv": str(resolution_path),
        "frame_resolution_csv_sha256": sha256_file(resolution_path),
        "window_manifest": str(window_path),
        "window_manifest_sha256": sha256_file(window_path),
        "window_policy": (
            "non-overlapping 16-frame windows within maximal contiguous runs "
            "where every frame has at least one valid v2 YOLO box"
        ),
        "conservative_group_acceptance": str(acceptance_path),
        "conservative_group_acceptance_sha256": sha256_file(acceptance_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    final_manifest = {
        "version": 2,
        "metadata": metadata,
        "summary": summarize(final_sequences),
        "sequences": final_sequences,
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(
        json.dumps(final_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    audit_summary = {
        "status": "verified_final_dataset_frozen",
        "label_content_validation": {
            "audited_frames": len(resolution),
            "mismatches": 0,
            "status_counts": dict(resolution_counts),
        },
        "source_group_crossings": 0,
        "sequences": len(final_sequences),
        "eligible_windows": len(windows),
        "window_counts": {
            f"{split}_{class_name}": split_class_counts[(split, class_name)]
            for split in ("train", "val", "test")
            for class_name in ("bird", "drone")
        },
        "verified_manifest": str(output_manifest),
        "verified_manifest_sha256": sha256_file(output_manifest),
        "window_manifest": str(window_path),
        "window_manifest_sha256": sha256_file(window_path),
        "original_data_modified": False,
        "v1_modified": False,
        "v2_modified_during_freeze": False,
    }
    summary_path = audit_dir / "final_dataset_audit_summary.json"
    summary_path.write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
