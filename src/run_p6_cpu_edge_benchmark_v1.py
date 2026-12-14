"""P6-0/P6-1 CPU deployment benchmark; inference only, no model training."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from audit_ctci_operators_v1_1 import WindowAssets
from external_baseline_v1 import target_only_frame
from lat_zeroshot_inputs_v1 import z2_target_only
from mcos_decoder import load_groundtruth
from p6_edge_models_v1 import (
    CHECKPOINTS,
    CONFIGURATIONS,
    EXPECTED_CHECKPOINT_SHA256,
    classify_mean,
    encode_frames,
    load_frozen_model,
    parameter_count,
)
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, read_json, sha256, write_json


STAGE = ROOT / "experiments/stage20_p6_cpu_edge_v1"
PROTOCOL = STAGE / "P6_0_P6_1_PROTOCOL_V1.json"
OUTPUT = STAGE / "p6_0_p6_1_cpu_benchmark_v1"
P42 = ROOT / "experiments/stage17_p4_lite_v1/p4_2_architecture_comparison_seed42_v1/completion.json"
P51 = ROOT / "experiments/stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1/completion.json"
LAT_WINDOWS = ROOT / "experiments/stage7_ctci_v1_2/CTCI_SCREENING_TRAIN_WINDOWS_V1_2.csv"
LAT_MANIFEST = ROOT / "data/audit_working/07_verified_manifest/screening_train_val_only/verified_screening_train_val_only_v1.json"
EXT_INDEX = ROOT / "experiments/stage12_external_baseline_v1/cache_train_validation_v1/cache_index.csv"
EXT_MANIFEST = ROOT / "experiments/stage11_route1_p0_p1_v1/p1/external_dataset_manifest.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else path.open
    with opener(path, "rt", encoding="utf-8-sig", newline="") if path.suffix == ".gz" else path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def latency_summary(values_ns: list[int]) -> dict:
    values = np.asarray(values_ns, dtype=np.float64) / 1e6
    median = float(np.median(values))
    return {
        "observations": len(values_ns),
        "latency_ms_median": median,
        "latency_ms_p95": float(np.percentile(values, 95)),
        "windows_per_second_from_median": 1000.0 / median,
    }


def timed_calls(function, warmups: int, calls: int) -> tuple[dict, int]:
    for index in range(warmups):
        function(index)
    process = psutil.Process()
    peak = process.memory_info().rss
    stop = threading.Event()

    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, process.memory_info().rss)
            time.sleep(0.001)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    values = []
    try:
        for index in range(calls):
            started = time.perf_counter_ns()
            function(index)
            values.append(time.perf_counter_ns() - started)
    finally:
        stop.set()
        thread.join()
        peak = max(peak, process.memory_info().rss)
    return latency_summary(values), peak


def select_raw_jobs(cache: JointCache) -> list[dict]:
    cells = defaultdict(list)
    for row in cache.development:
        cells[(row["dataset"], row["class"])].append(row)
    selected = []
    for cell in (("LAT", "bird"), ("LAT", "drone"), ("External", "bird"), ("External", "drone")):
        rows = sorted(cells[cell], key=lambda row: row["record_id"])
        if len(rows) < 2:
            raise RuntimeError(f"insufficient raw benchmark jobs for {cell}")
        selected.extend(rows[:2])
    return selected


def prepare_raw_job_metadata(rows: list[dict]) -> list[dict]:
    lat_rows = read_csv(LAT_WINDOWS)
    lat_assets = WindowAssets(lat_rows, read_json(LAT_MANIFEST))
    ext_index = {int(row["cache_index"]): row for row in read_csv(EXT_INDEX)}
    ext_sources = {row["source_id"]: row for row in read_csv(EXT_MANIFEST)}
    jobs = []
    for row in rows:
        if row["dataset"] == "LAT":
            frames = []
            for offset in range(16):
                _, boxes, image_path, _ = lat_assets.frame(row["window_id"], offset)
                frames.append({"image_path": str(image_path), "boxes": [list(box) for box in boxes]})
            jobs.append({"record": row, "kind": "LAT_JPEG_SEQUENCE", "frames": frames})
        else:
            index = ext_index[int(row["cache_index"])]
            source = ext_sources[index["source_id"]]
            indices = json.loads(index["frame_indices"])
            all_boxes = load_groundtruth(source["label_path"])
            jobs.append({
                "record": row,
                "kind": "EXTERNAL_H264_VIDEO",
                "video_path": source["video_path"],
                "frame_indices": indices,
                "boxes": [list(all_boxes[value]) for value in indices],
            })
    return jobs


def decode_raw_job(job: dict) -> np.ndarray:
    frames = []
    if job["kind"] == "LAT_JPEG_SEQUENCE":
        for item in job["frames"]:
            image = cv2.imread(item["image_path"], cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"failed to decode {item['image_path']}")
            frames.append(z2_target_only(image, item["boxes"]))
    else:
        wanted = dict(zip(job["frame_indices"], job["boxes"]))
        capture = cv2.VideoCapture(job["video_path"])
        frame_index = -1
        while frame_index < max(wanted):
            ok, image = capture.read()
            frame_index += 1
            if not ok:
                capture.release()
                raise RuntimeError(f"video decode stopped at frame {frame_index}: {job['video_path']}")
            if frame_index in wanted:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                frames.append(target_only_frame(gray, wanted[frame_index]))
        capture.release()
    output = np.stack(frames)
    if output.shape != (16, 64, 64) or output.dtype != np.uint8:
        raise RuntimeError("raw pipeline produced an invalid input tensor")
    return output


@torch.inference_mode()
def infer_uint8(model, frames: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(frames, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(2)
    return torch.softmax(model(tensor), dim=1)


@torch.inference_mode()
def feature_cache_audit(model, configuration: str, stream: torch.Tensor) -> dict:
    direct_logits = torch.cat([model(stream[start:start + 16].unsqueeze(0)) for start in range(16)])
    features = encode_frames(model, configuration, stream)
    running = features[:16].sum(dim=0)
    cached = []
    for start in range(16):
        if start:
            running = running - features[start - 1] + features[start + 15]
        cached.append(classify_mean(model, configuration, running / 16.0))
    cached_logits = torch.cat(cached)
    error = float(torch.max(torch.abs(direct_logits - cached_logits)))
    predictions_equal = bool(torch.equal(direct_logits.argmax(1), cached_logits.argmax(1)))

    def direct(_):
        for start in range(16):
            model(stream[start:start + 16].unsqueeze(0))

    def incremental(_):
        values = encode_frames(model, configuration, stream)
        total = values[:16].sum(dim=0)
        for start in range(16):
            if start:
                total = total - values[start - 1] + values[start + 15]
            classify_mean(model, configuration, total / 16.0)

    direct_timing, _ = timed_calls(direct, 2, 10)
    cached_timing, _ = timed_calls(incremental, 2, 10)
    speedup = direct_timing["latency_ms_median"] / cached_timing["latency_ms_median"]
    return {
        "stream_frames": 31,
        "sliding_windows": 16,
        "stride_frames": 1,
        "max_absolute_logit_error": error,
        "predictions_identical": predictions_equal,
        "direct_recompute": direct_timing,
        "incremental_feature_cache": cached_timing,
        "measured_speedup": speedup,
        "ring_feature_cache_bytes_fp32": int(16 * features.shape[1] * 4),
        "equivalence_pass": error <= 1e-5 and predictions_equal,
        "speedup_pass": speedup > 1.0,
    }


def worker(configuration: str, destination: Path) -> dict:
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if sha256(CHECKPOINTS[configuration]) != EXPECTED_CHECKPOINT_SHA256[configuration]:
        raise RuntimeError("checkpoint identity mismatch")
    process = psutil.Process()
    rss_before_model = process.memory_info().rss
    model = load_frozen_model(configuration)
    rss_model_loaded = process.memory_info().rss
    cache = JointCache()
    sample, _ = cache.batch([cache.development[0]["record_id"]], torch.device("cpu"))
    cached_rows = cache.development[:64]
    raw_jobs = prepare_raw_job_metadata(select_raw_jobs(cache))

    # Positive proof that raw source reconstruction is byte-identical to frozen target-only inputs.
    raw_inputs = []
    for job in raw_jobs:
        frames = decode_raw_job(job)
        row = job["record"]
        frozen = cache.lat[int(row["cache_index"])] if row["dataset"] == "LAT" else cache.external[int(row["cache_index"])]
        if not np.array_equal(frames, frozen):
            raise RuntimeError(f"raw pipeline differs from frozen cache: {row['record_id']}")
        raw_inputs.append(frames)

    @torch.inference_mode()
    def network(_):
        torch.softmax(model(sample), dim=1)

    @torch.inference_mode()
    def materialized(index):
        row = cached_rows[index % len(cached_rows)]
        array = cache.lat if row["dataset"] == "LAT" else cache.external
        infer_uint8(model, array[int(row["cache_index"])])

    @torch.inference_mode()
    def raw_pipeline(index):
        infer_uint8(model, decode_raw_job(raw_jobs[index % len(raw_jobs)]))

    network_result, network_peak = timed_calls(network, 30, 300)
    materialized_result, materialized_peak = timed_calls(materialized, 20, 200)
    raw_result, raw_peak = timed_calls(raw_pipeline, len(raw_jobs), len(raw_jobs) * 3)
    stream_array = np.concatenate(
        (
            np.asarray(cache.lat[int(cached_rows[0]["cache_index"])]),
            np.asarray(cache.lat[int(cached_rows[1]["cache_index"])]),
        ),
        axis=0,
    )[:31]
    stream = torch.from_numpy(stream_array.astype(np.float32) / 255.0).unsqueeze(1)
    feature_result = feature_cache_audit(model, configuration, stream)
    result = {
        "status": "PASS_P6_MODEL_CPU_BENCHMARK",
        "configuration": configuration,
        "checkpoint": {
            "path": CHECKPOINTS[configuration].relative_to(ROOT).as_posix(),
            "size_bytes": CHECKPOINTS[configuration].stat().st_size,
            "sha256": sha256(CHECKPOINTS[configuration]),
        },
        "parameter_count": parameter_count(model),
        "cpu_fp32": True,
        "batch_size": 1,
        "threads": {"torch_intraop": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(), "opencv": 1},
        "network_only": network_result,
        "materialized_input_pipeline": materialized_result,
        "raw_source_pipeline_warm_cache": {
            **raw_result,
            "jobs": len(raw_jobs),
            "LAT_jobs": sum(job["kind"] == "LAT_JPEG_SEQUENCE" for job in raw_jobs),
            "External_jobs": sum(job["kind"] == "EXTERNAL_H264_VIDEO" for job in raw_jobs),
            "raw_to_frozen_cache_byte_identity": True,
        },
        "memory": {
            "rss_before_model_bytes": rss_before_model,
            "rss_after_model_load_bytes": rss_model_loaded,
            "model_resident_rss_delta_bytes": max(0, rss_model_loaded - rss_before_model),
            "peak_process_rss_bytes": max(network_peak, materialized_peak, raw_peak),
        },
        "sliding_feature_cache": feature_result,
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
        "new_training_runs": 0,
    }
    write_json(destination, result)
    return result


def machine_snapshot() -> dict:
    cpu_name = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    power_plan = "unknown"
    if sys.platform == "win32":
        completed = subprocess.run(["powercfg", "/getactivescheme"], text=True, capture_output=True, encoding="mbcs")
        if completed.returncode == 0:
            power_plan = completed.stdout.strip()
    return {
        "status": "FROZEN_P6_0_TARGET_CPU_SNAPSHOT",
        "target_scope": "available x86 workstation CPU; no ARM generalization",
        "cpu": cpu_name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
        "total_physical_memory_bytes": psutil.virtual_memory().total,
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "opencv": cv2.__version__,
        "power_plan": power_plan,
        "backend": "PyTorch eager CPU FP32",
        "onnx_runtime_available": False,
        "fixed_threads": {"torch_intraop": 1, "torch_interop": 1, "opencv": 1},
    }


def aggregate(results: dict[str, dict]) -> dict:
    p42, p51 = read_json(P42), read_json(P51)
    resnet_accuracy = p42["results"]["m2_resnet18_mean"]
    shuffle_accuracy = p51["candidate_results"]["l2_shufflenet_v2_x1_0"]
    delta = shuffle_accuracy["joint_development_score"] - resnet_accuracy["joint_development_score"]
    recall_deltas = {
        f"{dataset}_{key}": shuffle_accuracy["domain_metrics"][dataset][key] - resnet_accuracy["domain_metrics"][dataset][key]
        for dataset in ("LAT", "External") for key in ("bird_recall", "drone_recall")
    }
    reference, candidate = results["m2_resnet18_mean"], results["l2_shufflenet_v2_mean"]
    network_reduction = 1.0 - candidate["network_only"]["latency_ms_median"] / reference["network_only"]["latency_ms_median"]
    pipeline_reduction = 1.0 - candidate["materialized_input_pipeline"]["latency_ms_median"] / reference["materialized_input_pipeline"]["latency_ms_median"]
    parameter_reduction = 1.0 - candidate["parameter_count"] / reference["parameter_count"]
    gates = {
        "point_macro_f1_gap_at_most_0p02": delta >= -0.02,
        "all_dataset_class_recall_deltas_at_least_minus_0p08": all(value >= -0.08 for value in recall_deltas.values()),
        "network_latency_reduction_at_least_0p25": network_reduction >= 0.25,
        "materialized_pipeline_latency_reduction_at_least_0p25": pipeline_reduction >= 0.25,
        "parameter_reduction_at_least_0p70": parameter_reduction >= 0.70,
    }
    cache_pass = all(
        item["sliding_feature_cache"]["equivalence_pass"] and item["sliding_feature_cache"]["speedup_pass"]
        for item in results.values()
    )
    decision = "GO_CPU_EDGE_SHUFFLENETV2" if all(gates.values()) else "NO_GO_CPU_EDGE_SHUFFLENETV2"
    return {
        "status": "COMPLETE_P6_0_P6_1_CPU_EDGE_BENCHMARK",
        "decision": decision,
        "p5_1_historical_decision_preserved": "NO_GO_NO_PRACTICAL_LIGHTWEIGHT_CANDIDATE",
        "results": results,
        "shufflenet_vs_resnet18": {
            "joint_macro_f1_delta": delta,
            "recall_deltas": recall_deltas,
            "network_latency_reduction": network_reduction,
            "materialized_pipeline_latency_reduction": pipeline_reduction,
            "raw_pipeline_latency_reduction_report_only": 1.0 - candidate["raw_source_pipeline_warm_cache"]["latency_ms_median"] / reference["raw_source_pipeline_warm_cache"]["latency_ms_median"],
            "parameter_reduction": parameter_reduction,
            "engineering_gates": gates,
            "all_engineering_gates_pass": all(gates.values()),
            "strict_statistical_noninferiority_claimed": False,
        },
        "sliding_feature_cache_all_models_pass": cache_pass,
        "new_training_runs": 0,
        "external_test_accessed": False,
        "lat_validation_accessed": False,
        "lat_test_accessed": False,
        "arm_performance_claimed": False,
        "next_stage": "P6-2 frozen robustness evaluation" if all(gates.values()) and cache_pass else "stop CPU branch or obtain a real target device",
    }


def execute() -> dict:
    if OUTPUT.exists():
        raise RuntimeError("immutable P6 benchmark output already exists")
    protocol = read_json(PROTOCOL)
    if protocol["status"] != "FROZEN_P6_0_P6_1_CPU_BENCHMARK_NO_TRAINING":
        raise RuntimeError("P6 protocol is not frozen")
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT / "P6_0_TARGET_CPU_V1.json", machine_snapshot())
    workers = OUTPUT / "workers"
    workers.mkdir()
    results = {}
    environment = dict(os.environ)
    environment.update({"PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    for configuration in CONFIGURATIONS:
        destination = workers / f"{configuration}.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", configuration, "--worker-output", str(destination)]
        completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True)
        (workers / f"{configuration}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (workers / f"{configuration}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0 or not destination.is_file():
            raise RuntimeError(f"P6 worker failed closed: {configuration}: {completed.stderr[-2000:]}")
        results[configuration] = read_json(destination)
    completion = aggregate(results)
    write_json(OUTPUT / "completion.json", completion)
    write_json(OUTPUT / "status.json", completion)
    return completion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=CONFIGURATIONS)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.worker:
        if args.worker_output is None:
            raise RuntimeError("--worker-output is required")
        result = worker(args.worker, args.worker_output)
    elif args.execute:
        result = execute()
    else:
        result = {
            "status": "READY_P6_0_P6_1_CPU_BENCHMARK",
            "configurations": list(CONFIGURATIONS),
            "new_training_runs": 0,
            "external_test_accessed": False,
            "lat_validation_accessed": False,
            "lat_test_accessed": False,
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
