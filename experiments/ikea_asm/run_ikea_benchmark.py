"""Reusable Cold-Run benchmark runner for IKEA ASM (M0 RAVEE_org vs E2 RAVEE_optz).

Architecture:
- The CLI orchestrator selects videos from datasets/ikea_asm_tv_bench/manifest_20.json,
  enforces sequential execution (M0 then E2, never concurrent), supports --resume via
  atomic per-video JSON records, and dispatches each run into the system's dedicated
  virtual environment:
    * M0 -> RAVEE_org/.venv (Python 3.10, idt-orig:latest, unmodified source, no seed override)
    * E2 -> RAVEE_optz/.venv (Python 3.14, ravee-idt:cuda, backend="cuda", workers=6,
            FV mode="optimized", random_state=0, fit_samples=100000, gmm_tol=0.003,
            workers=6, posterior="numpy")
- Each video run starts from a clean per-run scratch directory (Cold Run across all 4
  stages: Preprocessing -> IDT (Docker) -> Fisher Vector -> TW-FINCH) and archives
  reusable artifacts (trajectory.npy, frame_fv.txt, frame_indices.npy, FINCH outputs,
  1-second clusters, aligned_seconds.csv, profile.json/csv, SHA-256 hashes) under:
    experiments/ikea_asm/artifacts/<system>/<scan_name>/
- Atomic per-video summary JSON is published to:
    experiments/ikea_asm/results/<system>/<scan_name>.json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import ctypes
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(r"D:\Project 2026 java\RAVEE")
RAVEE_ORG = REPO_ROOT / "RAVEE_org"
RAVEE_OPTZ = REPO_ROOT / "RAVEE_optz"
ORG_PYTHON = RAVEE_ORG / ".venv" / "Scripts" / "python.exe"
OPTZ_PYTHON = RAVEE_OPTZ / ".venv" / "Scripts" / "python.exe"
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "ikea_asm_tv_bench" / "manifest_20.json"
DEFAULT_EXP_DIR = REPO_ROOT / "experiments" / "ikea_asm"

M0_IMAGE = "idt-orig:latest"
E2_IMAGE_TAG = "ravee-idt:cuda"

# Same raw-trajectory wrapper used in benchmark_ravee_orig.py, plus cgroup peak memory capture.
M0_IDT_ENTRYPOINT = """
import json
import resource
import time
from pathlib import Path

def cgroup_peak():
    for filename in ('/sys/fs/cgroup/memory.peak',
                     '/sys/fs/cgroup/memory/memory.max_usage_in_bytes'):
        try:
            return int(Path(filename).read_text().strip())
        except (OSError, ValueError):
            continue
    return None

started = time.perf_counter()
cpu_started = time.process_time()
import run_idt

run_idt.HOG_FISHER_VECTOR = False
run_idt.HOF_FISHER_VECTOR = False
run_idt.MBH_FISHER_VECTOR = False
try:
    run_idt.main()
finally:
    ru_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    cg_bytes = cgroup_peak()
    Path('features/idt_resources.json').write_text(json.dumps({
        'process_wall_s': time.perf_counter() - started,
        'cpu_s': time.process_time() - cpu_started,
        'ru_maxrss_bytes': ru_bytes,
        'cgroup_peak_bytes': cg_bytes,
        'peak_ram_bytes': cg_bytes if cg_bytes is not None else ru_bytes,
    }))
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv_rows(path: Path, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    os.replace(tmp, path)


def rss_reader():
    if sys.platform != "win32":
        def linux_rss():
            return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return linux_rss

    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("page_faults", wintypes.DWORD),
            *((name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )),
        ]

    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
    handle = current_process()

    def windows_rss():
        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        if not get_memory(handle, ctypes.byref(counters), counters.size):
            raise ctypes.WinError()
        return int(counters.working_set)

    return windows_rss


def power_status() -> Dict[str, object]:
    info: Dict[str, object] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if sys.platform == "win32":
        try:
            status = (ctypes.c_ubyte * 12)()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
                info["ac"] = int(status[0])
            info["power_scheme"] = subprocess.check_output(
                ["powercfg", "/getactivescheme"], text=True, timeout=5
            ).strip()
        except Exception as exc:
            info["error"] = str(exc)
    return info


def query_gpu_sample() -> Optional[Tuple[int, int, int]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", "0",
                "--query-gpu=memory.used,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [int(x.strip()) for x in out.split(",")]
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
    except Exception:
        return None
    return None


class StageProfiler:
    def __init__(self, artifact_dir: Path, metadata: Dict[str, object]):
        self.artifact_dir = artifact_dir
        self.metadata = dict(metadata)
        self.stages: List[Dict[str, object]] = []
        self.read_rss = rss_reader()

    def save(self) -> None:
        compute_total = sum(
            float(row["wall_s"]) for row in self.stages
            if row["status"] == "ok" and row["counts_toward_pipeline"]
        )
        complete = self.metadata.get("status") == "done"
        for row in self.stages:
            row["pipeline_pct"] = (
                100.0 * float(row["wall_s"]) / compute_total
                if complete and compute_total > 0 and row["counts_toward_pipeline"]
                else None
            )
        self.metadata["measured_compute_s"] = compute_total
        self.metadata["stages"] = self.stages
        write_json_atomic(self.artifact_dir / "profile.json", self.metadata)
        if self.stages:
            cols = tuple(self.stages[0].keys())
            write_csv_rows(
                self.artifact_dir / "profile.csv",
                cols,
                [[row[c] for c in cols] for row in self.stages],
            )

    @contextmanager
    def stage(self, name: str, *, compute: bool = True, container_metrics: Optional[Path] = None):
        print(f"  --- [{self.metadata['system'].upper()}] {self.metadata['scan_name']} :: {name} ---", flush=True)
        row: Dict[str, object] = {
            "stage": name,
            "status": "failed",
            "counts_toward_pipeline": compute,
        }
        self.stages.append(row)
        stop = Event()
        rss_samples = [self.read_rss()]

        def sample_rss():
            while not stop.wait(0.1):
                rss_samples.append(self.read_rss())

        sampler = Thread(target=sample_rss, daemon=True)
        sampler.start()
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        try:
            yield row
            row["status"] = "ok"
        finally:
            wall_s = time.perf_counter() - t0
            host_cpu_s = time.process_time() - cpu0
            rss_samples.append(self.read_rss())
            stop.set()
            sampler.join()

            cm_data = {}
            if container_metrics is not None and container_metrics.is_file():
                cm_data = json.loads(container_metrics.read_text(encoding="utf-8"))

            peak_ram = row.get("peak_ram_bytes")
            if peak_ram is None:
                peak_ram = cm_data.get("peak_ram_bytes") if container_metrics is not None else max(rss_samples)

            row.update({
                "wall_s": wall_s,
                "cpu_s": cm_data.get("cpu_s") if container_metrics is not None else host_cpu_s,
                "peak_ram_bytes": peak_ram,
                "ram_scope": "container_peak_ram" if container_metrics is not None else "host_process_sampled_rss",
            })
            self.save()
            print(f"  {name}: {wall_s:.3f}s ({row['status']})", flush=True)


def trajectory_frame_indices(trajectories_path: Path):
    import numpy as np

    tracks = np.load(str(trajectories_path), mmap_mode="r")
    frame_ends = np.asarray(tracks[tracks.dtype.names[0]]).reshape(-1)
    _, first = np.unique(frame_ends, return_index=True)
    return np.array(list(dict.fromkeys(
        frame for end in frame_ends[np.sort(first)] for frame in range(int(end) - 14, int(end) + 1)
    )), dtype=np.int64)


def trajectory_diagnostics(trajectories_path: Path) -> Tuple[int, int]:
    """Return (num_trajectories, zero_fallback_frames) matching feature_extraction.py."""
    import numpy as np

    tracks = np.load(str(trajectories_path), mmap_mode="r")
    num_tracks = int(len(tracks))
    if num_tracks == 0:
        return 0, 0
    frame_ends = np.asarray(tracks[tracks.dtype.names[0]], dtype=np.int64).reshape(-1)
    min_f = int(frame_ends.min()) - 14
    max_f = int(frame_ends.max())
    diff = np.zeros(max_f - min_f + 2, dtype=np.int64)
    np.add.at(diff, frame_ends - 14 - min_f, 1)
    np.add.at(diff, frame_ends + 1 - min_f, -1)
    counts = np.cumsum(diff[:-1])
    covered = counts > 0
    zero_fallback = int(np.count_nonzero(covered & (counts <= 63)))
    return num_tracks, zero_fallback


def video_timing(path: Path) -> Tuple[float, int, int, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0 or frames <= 0:
        raise RuntimeError(f"Invalid video metadata for {path}: fps={fps}, frames={frames}")
    return fps, frames, width, height


def run_local_image(command, **kwargs):
    return subprocess.run(command[:3] + ["--pull", "never"] + command[3:], **kwargs)


def run_worker_m0(entry: Dict[str, object], exp_dir: Path) -> None:
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(RAVEE_ORG), str(RAVEE_ORG / "toolbox"), str(exp_dir)]

    import numpy as np
    from feature_extraction import extract_framewise_features
    from finch.finch import FINCH
    from preprocessing import FPS_RESIZE, reduce_video_size
    from evaluate_ikea import bin_frames_to_seconds, evaluate_video

    scan = str(entry["scan_name"])
    source = Path(str(entry["video_15fps_path"])).resolve(strict=True)
    true_log_path = Path(str(entry["true_log_path"])).resolve(strict=True)
    req_k = int(entry["K_second_level"])
    num_seconds = int(entry["num_seconds"])

    art_dir = exp_dir / "artifacts" / "m0" / scan
    res_path = exp_dir / "results" / "m0" / f"{scan}.json"
    if art_dir.exists():
        shutil.rmtree(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    # Verify M0 image exists locally
    img_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", M0_IMAGE],
        text=True,
    ).strip()

    input_fps, input_frames, _, _ = video_timing(source)
    if input_fps != FPS_RESIZE:
        raise RuntimeError(f"Expected {FPS_RESIZE} FPS input for {scan}, got {input_fps}")

    profiler = StageProfiler(art_dir, {
        "system": "m0",
        "implementation": "RAVEE_org",
        "scan_name": scan,
        "source": str(source),
        "true_log_path": str(true_log_path),
        "requested_clusters": req_k,
        "image_tag": M0_IMAGE,
        "image_id": img_id,
        "platform": platform.platform(),
        "python": sys.version,
        "host_logical_cores": os.cpu_count(),
        "power_before": power_status(),
        "status": "running",
    })

    with tempfile.TemporaryDirectory(prefix=f"ravee-ikea-m0-{scan[:12]}-") as scratch_str:
        scratch = Path(scratch_str)
        pre_dir = scratch / "preprocessed"
        idt_dir = scratch / "idt"
        fv_dir = scratch / "fv"
        pre_dir.mkdir()
        idt_dir.mkdir()
        fv_dir.mkdir()

        try:
            reduced = pre_dir / f"1_{source.stem}_reduced.avi"
            with profiler.stage("Preprocessing"):
                reduce_video_size(str(source), str(pre_dir), 1, source.stem)
                if not reduced.is_file() or reduced.stat().st_size == 0:
                    raise RuntimeError("M0 preprocessing did not produce output video.")
            red_fps, red_frames, red_w, red_h = video_timing(reduced)
            if red_fps != FPS_RESIZE or red_frames != input_frames:
                raise RuntimeError(
                    f"M0 preprocessing mismatch: expected {input_frames}@{FPS_RESIZE}fps, got {red_frames}@{red_fps}fps"
                )
            preprocessed_sha = sha256_file(reduced)
            profiler.metadata["video_timing"] = {
                "input_fps": input_fps,
                "input_frames": input_frames,
                "reduced_fps": red_fps,
                "reduced_frames": red_frames,
                "reduced_resolution": [red_w, red_h],
            }

            idt_metrics = idt_dir / "idt_resources.json"
            with profiler.stage("IDT (Docker)", container_metrics=idt_metrics) as st_row:
                subprocess.run([
                    "docker", "run", "--rm", "--pull", "never",
                    "--entrypoint", "python3",
                    "-v", f"{pre_dir.resolve()}:/densetrack/data:ro",
                    "-v", f"{idt_dir.resolve()}:/densetrack/features",
                    M0_IMAGE, "-u", "-c", M0_IDT_ENTRYPOINT,
                ], check=True)
                raw_traj = idt_dir / f"{reduced.stem}-trajectory.npy"
                if not raw_traj.is_file() or not idt_metrics.is_file():
                    raise RuntimeError("M0 IDT did not produce trajectory.npy and idt_resources.json")
                idt_info = json.loads(idt_metrics.read_text(encoding="utf-8"))
                st_row["peak_ram_bytes"] = idt_info.get("peak_ram_bytes")
                profiler.metadata["idt_resources"] = idt_info
                profiler.metadata["docker_peak_ram_bytes"] = idt_info.get("peak_ram_bytes")

            with profiler.stage("Fisher Vector"):
                features = extract_framewise_features(str(raw_traj), str(fv_dir))
                fv_txt = fv_dir / f"{raw_traj.stem}-frame_fv.txt"
                if not fv_txt.is_file():
                    raise RuntimeError(f"M0 FV file missing: {fv_txt}")

            with profiler.stage("TW-FINCH"):
                hierarchy, counts, partition = FINCH(features, req_clust=req_k, tw_finch=True)
                partition = np.asarray(partition, dtype=np.int64).reshape(-1)
                if np.unique(partition).size != req_k:
                    raise RuntimeError(f"TW-FINCH returned {np.unique(partition).size} clusters, expected {req_k}")

            # Archive durable artifacts for reproducibility / multi-seed reuse
            archived_traj = art_dir / "trajectory.npy"
            archived_fv = art_dir / "frame_fv.txt"
            shutil.copy2(raw_traj, archived_traj)
            shutil.copy2(fv_txt, archived_fv)
            shutil.copy2(idt_metrics, art_dir / "idt_resources.json")

            frame_indices = trajectory_frame_indices(archived_traj)
            num_trajectories, zero_fallback_frames = trajectory_diagnostics(archived_traj)
            if len(frame_indices) != len(partition) or (len(frame_indices) > 1 and np.any(np.diff(frame_indices) <= 0)):
                raise RuntimeError(f"Cannot align FV/FINCH rows ({len(partition)}) with frame indices ({len(frame_indices)})")

            np.save(str(art_dir / "frame_indices.npy"), frame_indices)
            np.savetxt(str(art_dir / "hierarchy.csv"), hierarchy, delimiter=",", fmt="%d")
            np.savetxt(str(art_dir / "cluster_counts.csv"), np.asarray(counts, dtype=np.int64), fmt="%d")
            np.savetxt(str(art_dir / "selected_partition.csv"), partition, fmt="%d")

            starts = np.r_[0, np.flatnonzero(partition[1:] != partition[:-1]) + 1]
            ends = np.r_[starts[1:], len(partition)]
            write_csv_rows(
                art_dir / "segments.csv",
                ("segment", "cluster", "start_frame", "end_frame"),
                [
                    (i, int(partition[s]), int(frame_indices[s]), int(frame_indices[e - 1]))
                    for i, (s, e) in enumerate(zip(starts, ends), 1)
                ],
            )

            second_clusters, unassigned = bin_frames_to_seconds(frame_indices, partition, num_seconds, fps=FPS_RESIZE)
            write_csv_rows(
                art_dir / "prediction_seconds.csv",
                ("video", "second", "cluster"),
                [(scan, sec, cid) for sec, cid in enumerate(second_clusters)],
            )

            eval_metrics = evaluate_video(
                scan,
                true_log_path,
                second_clusters,
                aligned_csv_path=art_dir / "aligned_seconds.csv",
            )

            hashes = {
                "video_15fps": sha256_file(source),
                "preprocessed": preprocessed_sha,
                "trajectory": sha256_file(archived_traj),
                "frame_fv": sha256_file(archived_fv),
            }
            stage_wall = {row["stage"]: float(row["wall_s"]) for row in profiler.stages}
            stage_ram = {row["stage"]: row["peak_ram_bytes"] for row in profiler.stages}

            profiler.metadata.update({
                "status": "done",
                "power_after": power_status(),
                "hashes": hashes,
                "fv_rows": int(len(partition)),
                "num_trajectories": num_trajectories,
                "zero_fallback_frames": zero_fallback_frames,
                "frame_index_min": int(frame_indices[0]),
                "frame_index_max": int(frame_indices[-1]),
                "num_segments": int(len(starts)),
                "unassigned_seconds": len(unassigned),
                "unassigned_second_indices": unassigned,
                "evaluation": eval_metrics,
                "stage_wall_s": stage_wall,
                "stage_peak_ram_bytes": stage_ram,
            })
            profiler.save()

            summary = {
                "status": "done",
                "system": "m0",
                "scan_name": scan,
                "requested_clusters": req_k,
                "video_timing": profiler.metadata["video_timing"],
                "fv_rows": int(len(partition)),
                "num_trajectories": num_trajectories,
                "zero_fallback_frames": zero_fallback_frames,
                "num_seconds": num_seconds,
                "unassigned_seconds": len(unassigned),
                "unassigned_second_indices": unassigned,
                "stage_wall_s": stage_wall,
                "total_wall_s": sum(stage_wall.values()),
                "docker_peak_ram_bytes": profiler.metadata.get("docker_peak_ram_bytes"),
                "fv_peak_ram_bytes": stage_ram.get("Fisher Vector"),
                "vram_peak_mib": None,
                "gpu_peak_celsius": None,
                "hashes": hashes,
                "artifacts_dir": str(art_dir),
                "evaluation": eval_metrics,
                "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            write_json_atomic(res_path, summary)
            print(f"  [M0 DONE] {scan} | total={summary['total_wall_s']:.2f}s | Raw ARI={eval_metrics['raw_ari']:.4f} | Oracle Acc={eval_metrics['oracle_accuracy']:.4f}", flush=True)
        except Exception as exc:
            profiler.metadata.update({
                "status": "failed",
                "error": str(exc),
                "power_after": power_status(),
            })
            profiler.save()
            raise


def run_worker_e2(entry: Dict[str, object], exp_dir: Path) -> None:
    sys.dont_write_bytecode = True
    os.environ.update(
        RAVEE_IDT_BACKEND="cuda",
        RAVEE_IDT_WORKERS="6",
        RAVEE_FV_SEED="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    sys.path[:0] = [str(RAVEE_OPTZ), str(RAVEE_OPTZ / "toolbox"), str(exp_dir)]

    import numpy as np
    from threadpoolctl import threadpool_limits
    from finch.finch import FINCH
    from toolbox.feature_extraction import extract_framewise_features
    from toolbox.pipeline_cache import (
        build_signature,
        extract_idt,
        validate_preprocessed,
        validate_tracks,
        video_info,
    )
    from toolbox.preprocessing import FPS_RESIZE, HEIGHT_RESIZE, WIDTH_RESIZE, reduce_video_size
    from evaluate_ikea import bin_frames_to_seconds, evaluate_video

    scan = str(entry["scan_name"])
    source = Path(str(entry["video_15fps_path"])).resolve(strict=True)
    true_log_path = Path(str(entry["true_log_path"])).resolve(strict=True)
    req_k = int(entry["K_second_level"])
    num_seconds = int(entry["num_seconds"])

    art_dir = exp_dir / "artifacts" / "e2" / scan
    res_path = exp_dir / "results" / "e2" / f"{scan}.json"
    if art_dir.exists():
        shutil.rmtree(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    # Verify ravee-idt:cuda image exists locally and matches IDT CUDA source signature
    sig = build_signature(RAVEE_OPTZ / "IDT", backend="cuda")
    inspect_out = subprocess.check_output(
        ["docker", "image", "inspect", "--format", '{{.Id}} {{index .Config.Labels "ravee.build"}}', E2_IMAGE_TAG],
        text=True,
    ).strip().split()
    img_id, label = inspect_out[0], inspect_out[1] if len(inspect_out) > 1 else ""
    if label != sig:
        raise RuntimeError(f"ravee-idt:cuda label mismatch: image={label} vs source={sig}")

    input_fps, input_frames, _, _ = video_timing(source)
    if input_fps != FPS_RESIZE:
        raise RuntimeError(f"Expected {FPS_RESIZE} FPS input for {scan}, got {input_fps}")

    profiler = StageProfiler(art_dir, {
        "system": "e2",
        "implementation": "RAVEE_optz",
        "scan_name": scan,
        "source": str(source),
        "true_log_path": str(true_log_path),
        "requested_clusters": req_k,
        "backend": "cuda",
        "idt_workers": 6,
        "fv_config": {
            "mode": "optimized",
            "random_state": 0,
            "fit_samples": 100000,
            "gmm_tol": 0.003,
            "workers": 6,
            "posterior": "numpy",
        },
        "image_tag": E2_IMAGE_TAG,
        "image_id": img_id,
        "image_signature": sig,
        "platform": platform.platform(),
        "python": sys.version,
        "host_logical_cores": os.cpu_count(),
        "power_before": power_status(),
        "status": "running",
    })

    gpu_samples: List[Tuple[int, int, int]] = []
    gpu_done = Event()

    def sample_gpu():
        while not gpu_done.is_set():
            s = query_gpu_sample()
            if s is not None:
                gpu_samples.append(s)
            gpu_done.wait(0.5)

    gpu_thread = Thread(target=sample_gpu, daemon=True)
    gpu_thread.start()

    with tempfile.TemporaryDirectory(prefix=f"ravee-ikea-e2-{scan[:12]}-") as scratch_str:
        scratch = Path(scratch_str)
        pre_dir = scratch / "preprocessed"
        idt_dir = scratch / "idt"
        fv_dir = scratch / "fv"
        pre_dir.mkdir()
        idt_dir.mkdir()
        fv_dir.mkdir()

        try:
            reduced = pre_dir / f"1_{source.stem}_reduced.avi"
            with profiler.stage("Preprocessing"):
                reduce_video_size(str(source), str(pre_dir), 1, source.stem)
                if not reduced.is_file() or reduced.stat().st_size == 0:
                    raise RuntimeError("E2 preprocessing did not produce output video.")
            validate_preprocessed(reduced, video_info(source), (FPS_RESIZE, WIDTH_RESIZE, HEIGHT_RESIZE))
            red_fps, red_frames, red_w, red_h = video_timing(reduced)
            preprocessed_sha = sha256_file(reduced)
            profiler.metadata["video_timing"] = {
                "input_fps": input_fps,
                "input_frames": input_frames,
                "reduced_fps": red_fps,
                "reduced_frames": red_frames,
                "reduced_resolution": [red_w, red_h],
            }

            raw_traj = idt_dir / f"{reduced.stem}-trajectory.npy"
            container_log_path = art_dir / "container.log"
            cm_path = idt_dir / "container_metrics.json"
            with profiler.stage("IDT (Docker)", container_metrics=cm_path) as st_row:
                with container_log_path.open("w", encoding="utf-8") as log_stream:
                    extract_idt(
                        reduced,
                        raw_traj,
                        img_id,
                        workers=6,
                        backend="cuda",
                        container_log=log_stream,
                        run_container=run_local_image,
                    )
                log_text = container_log_path.read_text(encoding="utf-8", errors="replace")
                m_peak = re.search(r"IDT container peak memory bytes: (\d+)", log_text)
                if m_peak:
                    peak_bytes = int(m_peak.group(1))
                    cm_path.write_text(json.dumps({"peak_ram_bytes": peak_bytes}), encoding="utf-8")
                    st_row["peak_ram_bytes"] = peak_bytes
                    profiler.metadata["docker_peak_ram_bytes"] = peak_bytes
            validate_tracks(raw_traj, red_frames)

            with profiler.stage("Fisher Vector"):
                with threadpool_limits(limits=1):
                    features = extract_framewise_features(
                        str(raw_traj),
                        str(fv_dir),
                        mode="optimized",
                        random_state=0,
                        fit_samples=100000,
                        gmm_tol=0.003,
                        workers=6,
                        posterior="numpy",
                        progress=lambda *_: None,
                    )
                fv_txt = fv_dir / f"{raw_traj.stem}-frame_fv.txt"
                if not fv_txt.is_file():
                    raise RuntimeError(f"E2 FV file missing: {fv_txt}")

            with profiler.stage("TW-FINCH"):
                hierarchy, counts, partition = FINCH(features, req_clust=req_k, tw_finch=True)
                partition = np.asarray(partition, dtype=np.int64).reshape(-1)
                if np.unique(partition).size != req_k:
                    raise RuntimeError(f"TW-FINCH returned {np.unique(partition).size} clusters, expected {req_k}")

            gpu_done.set()
            gpu_thread.join()

            archived_traj = art_dir / "trajectory.npy"
            archived_fv = art_dir / "frame_fv.txt"
            shutil.copy2(raw_traj, archived_traj)
            shutil.copy2(fv_txt, archived_fv)

            frame_indices = trajectory_frame_indices(archived_traj)
            num_trajectories, zero_fallback_frames = trajectory_diagnostics(archived_traj)
            if len(frame_indices) != len(partition) or (len(frame_indices) > 1 and np.any(np.diff(frame_indices) <= 0)):
                raise RuntimeError(f"Cannot align FV/FINCH rows ({len(partition)}) with frame indices ({len(frame_indices)})")

            np.save(str(art_dir / "frame_indices.npy"), frame_indices)
            np.savetxt(str(art_dir / "hierarchy.csv"), hierarchy, delimiter=",", fmt="%d")
            np.savetxt(str(art_dir / "cluster_counts.csv"), np.asarray(counts, dtype=np.int64), fmt="%d")
            np.savetxt(str(art_dir / "selected_partition.csv"), partition, fmt="%d")

            starts = np.r_[0, np.flatnonzero(partition[1:] != partition[:-1]) + 1]
            ends = np.r_[starts[1:], len(partition)]
            write_csv_rows(
                art_dir / "segments.csv",
                ("segment", "cluster", "start_frame", "end_frame"),
                [
                    (i, int(partition[s]), int(frame_indices[s]), int(frame_indices[e - 1]))
                    for i, (s, e) in enumerate(zip(starts, ends), 1)
                ],
            )

            second_clusters, unassigned = bin_frames_to_seconds(frame_indices, partition, num_seconds, fps=FPS_RESIZE)
            write_csv_rows(
                art_dir / "prediction_seconds.csv",
                ("video", "second", "cluster"),
                [(scan, sec, cid) for sec, cid in enumerate(second_clusters)],
            )

            eval_metrics = evaluate_video(
                scan,
                true_log_path,
                second_clusters,
                aligned_csv_path=art_dir / "aligned_seconds.csv",
            )

            hashes = {
                "video_15fps": sha256_file(source),
                "preprocessed": preprocessed_sha,
                "trajectory": sha256_file(archived_traj),
                "frame_fv": sha256_file(archived_fv),
            }
            stage_wall = {row["stage"]: float(row["wall_s"]) for row in profiler.stages}
            stage_ram = {row["stage"]: row["peak_ram_bytes"] for row in profiler.stages}
            vram_peak_mib = max((s[0] for s in gpu_samples), default=None)
            gpu_peak_c = max((s[1] for s in gpu_samples), default=None)
            gpu_peak_util = max((s[2] for s in gpu_samples), default=None)

            profiler.metadata.update({
                "status": "done",
                "power_after": power_status(),
                "hashes": hashes,
                "fv_rows": int(len(partition)),
                "num_trajectories": num_trajectories,
                "zero_fallback_frames": zero_fallback_frames,
                "frame_index_min": int(frame_indices[0]),
                "frame_index_max": int(frame_indices[-1]),
                "num_segments": int(len(starts)),
                "unassigned_seconds": len(unassigned),
                "unassigned_second_indices": unassigned,
                "vram_peak_mib": vram_peak_mib,
                "gpu_peak_celsius": gpu_peak_c,
                "gpu_peak_utilization_percent": gpu_peak_util,
                "gpu_samples": len(gpu_samples),
                "evaluation": eval_metrics,
                "stage_wall_s": stage_wall,
                "stage_peak_ram_bytes": stage_ram,
            })
            profiler.save()

            summary = {
                "status": "done",
                "system": "e2",
                "scan_name": scan,
                "requested_clusters": req_k,
                "video_timing": profiler.metadata["video_timing"],
                "fv_rows": int(len(partition)),
                "num_trajectories": num_trajectories,
                "zero_fallback_frames": zero_fallback_frames,
                "num_seconds": num_seconds,
                "unassigned_seconds": len(unassigned),
                "unassigned_second_indices": unassigned,
                "stage_wall_s": stage_wall,
                "total_wall_s": sum(stage_wall.values()),
                "docker_peak_ram_bytes": profiler.metadata.get("docker_peak_ram_bytes"),
                "fv_peak_ram_bytes": stage_ram.get("Fisher Vector"),
                "vram_peak_mib": vram_peak_mib,
                "gpu_peak_celsius": gpu_peak_c,
                "gpu_peak_utilization_percent": gpu_peak_util,
                "gpu_samples": len(gpu_samples),
                "hashes": hashes,
                "artifacts_dir": str(art_dir),
                "evaluation": eval_metrics,
                "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            write_json_atomic(res_path, summary)
            print(f"  [E2 DONE] {scan} | total={summary['total_wall_s']:.2f}s | Raw ARI={eval_metrics['raw_ari']:.4f} | Oracle Acc={eval_metrics['oracle_accuracy']:.4f}", flush=True)
        except Exception as exc:
            gpu_done.set()
            gpu_thread.join()
            profiler.metadata.update({
                "status": "failed",
                "error": str(exc),
                "power_after": power_status(),
            })
            profiler.save()
            raise


def is_video_done(res_path: Path) -> bool:
    if not res_path.is_file():
        return False
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
        return data.get("status") == "done"
    except Exception:
        return False


def orchestrate(args: argparse.Namespace) -> None:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_scan = {v["scan_name"]: v for v in manifest["videos"]}
    if args.videos == ["all"]:
        target_scans = [v["scan_name"] for v in manifest["videos"]]
    else:
        missing = [s for s in args.videos if s not in by_scan]
        if missing:
            raise ValueError(f"Unknown scan name(s) not in manifest: {missing}")
        target_scans = list(args.videos)

    systems = ("m0", "e2") if args.system == "both" else (args.system,)
    script_path = Path(__file__).resolve()

    for sys_name in systems:
        py_exec = ORG_PYTHON if sys_name == "m0" else OPTZ_PYTHON
        if not py_exec.is_file():
            raise FileNotFoundError(f"Missing venv Python for {sys_name}: {py_exec}")

        for idx, scan in enumerate(target_scans, 1):
            res_path = args.exp_dir / "results" / sys_name / f"{scan}.json"
            if args.resume and is_video_done(res_path):
                print(f"[SKIP --resume] {sys_name.upper()} ({idx}/{len(target_scans)}) {scan}", flush=True)
                continue
            print(f"\n=== RUN {sys_name.upper()} ({idx}/{len(target_scans)}) {scan} (K={by_scan[scan]['K_second_level']}) ===", flush=True)
            cmd = [
                str(py_exec), "-B", "-u", str(script_path),
                "--_worker", sys_name,
                "--_scan", scan,
                "--manifest", str(args.manifest.resolve()),
                "--exp-dir", str(args.exp_dir.resolve()),
            ]
            subprocess.run(cmd, check=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="IKEA ASM Cold-Run Benchmark Runner (M0 vs E2)")
    parser.add_argument("--system", choices=("m0", "e2", "both"), default="both")
    parser.add_argument("--videos", nargs="+", default=["all"], help="Scan names or 'all'")
    parser.add_argument("--resume", action="store_true", help="Skip videos with status == 'done'")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    # Internal worker dispatch flags (selects the appropriate system venv cleanly)
    parser.add_argument("--_worker", choices=("m0", "e2"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_scan", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker is not None:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        by_scan = {v["scan_name"]: v for v in manifest["videos"]}
        entry = by_scan[args._scan]
        if args._worker == "m0":
            run_worker_m0(entry, args.exp_dir)
        else:
            run_worker_e2(entry, args.exp_dir)
        return

    orchestrate(args)


if __name__ == "__main__":
    main()
