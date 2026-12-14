"""Inventory local SIVP inputs without model imports, data opens or execution."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path


def weight_check(directory, index):
    with index.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18 and len({r["file"] for r in rows}) == 18
    result = []
    for row in rows:
        name = row["file"]
        if Path(name).name != name or not name.endswith(".pth"):
            raise ValueError("Invalid checkpoint name")
        p = directory / name
        label = "MISSING"
        if p.is_file() and p.stat().st_size == int(row["bytes"]):
            with p.open("rb") as file:
                label = "SHA256_MATCH" if hashlib.file_digest(file, "sha256").hexdigest().lower() == row["sha256"].lower() else "SHA256_MISMATCH"
        elif p.is_file():
            label = "SIZE_MISMATCH"
        result.append({"file": name, "status": label})
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--weights", type=Path, help="Optional directory containing checkpoints already obtained through an authorized channel")
    a.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = a.parse_args()
    versions = {}
    for name in ("torch", "torchvision", "numpy", "opencv-python", "scipy", "psutil", "mcos-decoder"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    status = dict(versions=versions, model_loads=0, inference=0, training=0, historic_receipts_recreated=False)
    if args.weights:
        status["local_checkpoint_check"] = weight_check(args.weights, args.repo / "configs/MODEL_WEIGHT_INDEX.csv")
    print(json.dumps(status, indent=2))
    return int(any(x["status"] != "SHA256_MATCH" for x in status.get("local_checkpoint_check", ())))


if __name__ == "__main__":
    raise SystemExit(main())
