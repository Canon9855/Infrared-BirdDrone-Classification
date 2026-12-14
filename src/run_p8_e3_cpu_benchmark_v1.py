"""P8 E3 expanded three-launch CPU classification-pipeline benchmark."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from p6_edge_models_v1 import CHECKPOINTS, CONFIGURATIONS, EXPECTED_CHECKPOINT_SHA256, load_frozen_model, parameter_count
from run_p4_1_sampler_screening_v1 import JointCache, ROOT, read_json, sha256, write_json
from run_p6_cpu_edge_benchmark_v1 import (
    decode_raw_job, feature_cache_audit, infer_uint8, latency_summary, prepare_raw_job_metadata, timed_calls,
)


STAGE = ROOT / "experiments/stage22_p8_evidence_v1"
OUTPUT = STAGE / "e3_cpu_benchmark_v1"
LAUNCHES = (1, 2, 3)
JOBS_PER_CELL = 50


def stratified_rows(cache: JointCache) -> list[dict]:
    cells = defaultdict(lambda: defaultdict(list))
    for row in cache.development:
        cells[(row["dataset"], row["class"])][row["source_group"]].append(row)
    selected = []
    for cell in (("LAT", "bird"), ("LAT", "drone"), ("External", "bird"), ("External", "drone")):
        groups = {key: sorted(value, key=lambda row: row["record_id"]) for key, value in cells[cell].items()}
        names = sorted(groups); cursor = defaultdict(int)
        while sum(1 for row in selected if (row["dataset"], row["class"]) == cell) < JOBS_PER_CELL:
            progress = False
            for name in names:
                index = cursor[name]
                if index < len(groups[name]):
                    selected.append(groups[name][index]); cursor[name] += 1; progress = True
                    if sum(1 for row in selected if (row["dataset"], row["class"]) == cell) == JOBS_PER_CELL: break
            if not progress: raise RuntimeError(f"insufficient E3 jobs in {cell}")
    if len(selected) != 200: raise RuntimeError("E3 requires exactly 200 stratified jobs")
    return selected


def worker(configuration: str, launch: int, destination: Path) -> dict:
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    torch.set_num_threads(1); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    if sha256(CHECKPOINTS[configuration]) != EXPECTED_CHECKPOINT_SHA256[configuration]:
        raise RuntimeError("E3 checkpoint identity mismatch")
    process = psutil.Process(); rss_before = process.memory_info().rss
    model = load_frozen_model(configuration); rss_loaded = process.memory_info().rss
    cache = JointCache(); rows = stratified_rows(cache); jobs = prepare_raw_job_metadata(rows)
    raw_inputs = []
    for job in jobs:
        frames = decode_raw_job(job); row = job["record"]
        frozen = cache.lat[int(row["cache_index"])] if row["dataset"] == "LAT" else cache.external[int(row["cache_index"])]
        if not np.array_equal(frames, frozen): raise RuntimeError(f"raw/cache mismatch: {row['record_id']}")
        raw_inputs.append(frames)
    sample, _ = cache.batch([cache.development[0]["record_id"]], torch.device("cpu"))

    @torch.inference_mode()
    def network(_): torch.softmax(model(sample), dim=1)

    @torch.inference_mode()
    def materialized(index): infer_uint8(model, raw_inputs[index % len(raw_inputs)])

    @torch.inference_mode()
    def raw_pipeline(index): infer_uint8(model, decode_raw_job(jobs[index % len(jobs)]))

    network_result, network_peak = timed_calls(network, 30, 300)
    materialized_result, materialized_peak = timed_calls(materialized, 20, 200)
    # Each of the 200 stratified source+bbox jobs is timed exactly once after one warmup pass.
    for job in jobs: decode_raw_job(job)
    raw_ns = []; raw_peak = process.memory_info().rss
    for index in range(len(jobs)):
        started = time.perf_counter_ns(); raw_pipeline(index); raw_ns.append(time.perf_counter_ns() - started)
        raw_peak = max(raw_peak, process.memory_info().rss)
    raw_result = latency_summary(raw_ns)
    first_lat = [row for row in rows if row["dataset"] == "LAT"][:2]
    stream_array = np.concatenate([np.asarray(cache.lat[int(row["cache_index"])]) for row in first_lat], axis=0)[:31]
    stream = torch.from_numpy(stream_array.astype(np.float32) / 255.0).unsqueeze(1)
    cache_result = feature_cache_audit(model, configuration, stream)
    result = {"status": "PASS_P8_E3_WORKER", "configuration": configuration, "launch": launch,
              "scope": "classification pipeline only; detector and tracker excluded", "parameter_count": parameter_count(model),
              "checkpoint": {"path": CHECKPOINTS[configuration].relative_to(ROOT).as_posix(), "sha256": sha256(CHECKPOINTS[configuration])},
              "cpu_fp32": True, "batch_size": 1, "threads": {"torch_intraop": 1, "torch_interop": 1, "opencv": 1},
              "network_only": network_result, "materialized_input_pipeline": materialized_result,
              "raw_source_pipeline_warm_cache": {**raw_result, "jobs": len(jobs), "jobs_per_dataset_class_cell": JOBS_PER_CELL,
                 "raw_to_frozen_cache_byte_identity": True},
              "memory": {"rss_before_model_bytes": rss_before, "rss_after_model_load_bytes": rss_loaded,
                 "model_resident_rss_delta_bytes": max(0, rss_loaded-rss_before),
                 "peak_process_rss_bytes": max(network_peak, materialized_peak, raw_peak)},
              "sliding_feature_cache": cache_result, "external_test_accessed": False,
              "lat_validation_accessed": False, "lat_test_accessed": False}
    write_json(destination, result); return result


def snapshot() -> dict:
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {"cpu": cpu, "physical_cores": psutil.cpu_count(logical=False), "logical_processors": psutil.cpu_count(logical=True),
            "os": platform.platform(), "python": platform.python_version(), "pytorch": torch.__version__, "opencv": cv2.__version__,
            "backend": "PyTorch eager CPU FP32", "scope": "classification pipeline only; detector and tracker excluded"}


def execute() -> dict:
    if OUTPUT.exists(): raise RuntimeError("immutable P8 E3 output already exists")
    OUTPUT.mkdir(parents=True); write_json(OUTPUT / "machine_snapshot.json", snapshot())
    if "i7-12700F" not in read_json(OUTPUT / "machine_snapshot.json")["cpu"]:
        raise RuntimeError("E3 must run on the frozen i7-12700F platform")
    workers = OUTPUT / "workers"; workers.mkdir(); results = defaultdict(list)
    env = dict(os.environ); env.update({"PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    total = len(CONFIGURATIONS) * len(LAUNCHES); completed_count = 0
    for configuration in CONFIGURATIONS:
        for launch in LAUNCHES:
            destination = workers / f"{configuration}_launch_{launch}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", configuration, "--launch", str(launch), "--worker-output", str(destination)]
            completed = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
            (workers / f"{configuration}_launch_{launch}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (workers / f"{configuration}_launch_{launch}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0 or not destination.is_file():
                raise RuntimeError(f"E3 worker failed: {configuration}/{launch}: {completed.stderr[-3000:]}")
            results[configuration].append(read_json(destination)); completed_count += 1
            write_json(OUTPUT / "status.json", {"status": "RUNNING_E3", "completed_workers": completed_count,
                "total_workers": total, "current": f"{configuration}/launch_{launch}", "external_test_accessed": False,
                "lat_validation_accessed": False, "lat_test_accessed": False})
    summary = {}
    for configuration, launches in results.items():
        summary[configuration] = {}
        for pipeline in ("network_only", "materialized_input_pipeline", "raw_source_pipeline_warm_cache"):
            summary[configuration][pipeline] = {
                metric: {"mean": float(np.mean([item[pipeline][metric] for item in launches])),
                         "sample_sd": float(np.std([item[pipeline][metric] for item in launches], ddof=1)),
                         "launch_values": [item[pipeline][metric] for item in launches]}
                for metric in ("latency_ms_median", "latency_ms_p95", "windows_per_second_from_median")
            }
        summary[configuration]["memory"] = {
            key: {"mean": float(np.mean([item["memory"][key] for item in launches])),
                  "maximum": int(max(item["memory"][key] for item in launches))}
            for key in ("model_resident_rss_delta_bytes", "peak_process_rss_bytes")}
        summary[configuration]["sliding_feature_cache"] = {
            "mean_speedup": float(np.mean([item["sliding_feature_cache"]["measured_speedup"] for item in launches])),
            "minimum_update_windows_per_second": float(min(item["sliding_feature_cache"]["incremental_feature_cache"]["windows_per_second_from_median"] * 16 for item in launches)),
            "maximum_absolute_logit_error": float(max(item["sliding_feature_cache"]["max_absolute_logit_error"] for item in launches)),
            "all_predictions_identical": all(item["sliding_feature_cache"]["predictions_identical"] for item in launches),
            "all_equivalence_pass": all(item["sliding_feature_cache"]["equivalence_pass"] for item in launches)}
    result = {"status": "COMPLETE_P8_E3_CPU_BENCHMARK", "platform": snapshot(), "process_launches": 3,
              "raw_jobs_per_model_per_launch": 200, "classification_pipeline_only": True,
              "detector_tracker_timed": False, "summary": summary, "external_test_accessed": False,
              "lat_validation_accessed": False, "lat_test_accessed": False}
    write_json(OUTPUT / "completion.json", result); write_json(OUTPUT / "status.json", result); return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=CONFIGURATIONS); parser.add_argument("--launch", type=int); parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.worker:
        result = worker(args.worker, args.launch, args.worker_output)
    elif args.execute:
        result = execute()
    else:
        result = {"status": "READY_P8_E3", "models": list(CONFIGURATIONS), "launches": 3, "raw_jobs_each": 200,
                  "classification_pipeline_only": True, "external_test_accessed": False, "lat_validation_accessed": False, "lat_test_accessed": False}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
