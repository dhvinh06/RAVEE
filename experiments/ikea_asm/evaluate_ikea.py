"""Standard evaluation module for IKEA ASM (M0 vs E2) matching RAVEE & Solve4X scoring.

Supports both per-video evaluation and multi-video aggregate scoring:
- 1-second binning: second = frame_idx // 15 for range(num_seconds), majority vote
  with first-seen tie-break; missing seconds due to the 15-frame IDT window are
  marked as cluster -1 ("Unassigned").
- Raw metrics (GT-blind): Raw RI, Raw ARI.
- Oracle metrics (many-to-one majority-GT mapping per cluster per video; cluster -1
  remains "Unassigned"): Oracle RI, Oracle ARI, Oracle Accuracy, Weighted Precision,
  Weighted Recall.
- Exports per-video second-by-second alignment CSV:
  second,true_label,raw_cluster,oracle_label
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    precision_recall_fscore_support,
    rand_score,
)


FPS_RESIZE = 15
GIB = 1024 ** 3
GPU_VRAM_TOTAL_MIB = 4096
STAGES = ("Preprocessing", "IDT (Docker)", "Fisher Vector", "TW-FINCH")
PAPER_IKEA_REFERENCE = {
    "oracle_ri": 0.8777,
    "oracle_ari": 0.7193,
    "oracle_accuracy": 0.7722,
    "weighted_precision": 0.7537,
    "weighted_recall": 0.7722,
}
DEFAULT_REPO = Path(r"D:\Project 2026 java\RAVEE")
DEFAULT_MANIFEST = DEFAULT_REPO / "datasets" / "ikea_asm_tv_bench" / "manifest_20.json"
DEFAULT_EXP_DIR = DEFAULT_REPO / "experiments" / "ikea_asm"


def load_true_log(path: Path) -> List[Tuple[int, str, int]]:
    rows: List[Tuple[int, str, int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            rows.append((int(row["second"]), row["label"].strip(), int(row["num_frames_in_bin"])))
    expected = list(range(len(rows)))
    if [r[0] for r in rows] != expected:
        raise ValueError(f"Non-contiguous seconds in True_Log: {path}")
    return rows


def bin_frames_to_seconds(
    frame_indices: Sequence[int],
    partition: Sequence[int],
    num_seconds: int,
    fps: int = FPS_RESIZE,
) -> Tuple[List[int], List[int]]:
    """Aggregate frame-level cluster IDs into 1-second bins.

    Returns (second_clusters, unassigned_second_indices).
    """
    frames = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
    clusters = np.asarray(partition, dtype=np.int64).reshape(-1)
    if len(frames) != len(clusters):
        raise ValueError(f"Length mismatch: frame_indices={len(frames)} vs partition={len(clusters)}")
    if len(frames) > 1 and np.any(np.diff(frames) <= 0):
        raise ValueError("frame_indices must be strictly increasing.")

    binned: Dict[int, int] = {}
    if len(frames) > 0:
        seconds = frames // fps
        boundaries = np.r_[0, np.flatnonzero(seconds[1:] != seconds[:-1]) + 1, len(seconds)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            sec = int(seconds[start])
            # Python Counter preserves insertion order; ties take the first value seen.
            maj_cluster = int(Counter(int(c) for c in clusters[start:end]).most_common(1)[0][0])
            binned[sec] = maj_cluster

    second_clusters = [binned.get(sec, -1) for sec in range(num_seconds)]
    unassigned = [sec for sec, cid in enumerate(second_clusters) if cid == -1]
    return second_clusters, unassigned


def build_oracle_labels(
    true_labels: Sequence[str],
    raw_clusters: Sequence[int],
) -> Tuple[List[str], Dict[str, str]]:
    """Many-to-one mapping: each non-negative cluster maps to its majority GT label.

    Cluster -1 (Unassigned) is never mapped to a GT label and stays "Unassigned".
    """
    if len(true_labels) != len(raw_clusters):
        raise ValueError(f"Length mismatch: true={len(true_labels)} vs pred={len(raw_clusters)}")

    by_cluster: Dict[int, List[str]] = {}
    for gt, cid in zip(true_labels, raw_clusters):
        if cid >= 0:
            by_cluster.setdefault(cid, []).append(gt)

    mapping: Dict[int, str] = {}
    for cid, labels in sorted(by_cluster.items()):
        mapping[cid] = Counter(labels).most_common(1)[0][0]

    oracle_labels = ["Unassigned" if cid == -1 else mapping[cid] for cid in raw_clusters]
    return oracle_labels, {str(k): v for k, v in mapping.items()}


def compute_metrics(
    true_labels: Sequence[str],
    raw_cluster_keys: Sequence[str],
    oracle_labels: Sequence[str],
) -> Dict[str, object]:
    w_prec, w_rec, _, _ = precision_recall_fscore_support(
        true_labels, oracle_labels, average="weighted", zero_division=0
    )
    correct = sum(1 for t, o in zip(true_labels, oracle_labels) if t == o)
    return {
        "num_seconds": len(true_labels),
        "raw_ri": float(rand_score(true_labels, raw_cluster_keys)),
        "raw_ari": float(adjusted_rand_score(true_labels, raw_cluster_keys)),
        "oracle_ri": float(rand_score(true_labels, oracle_labels)),
        "oracle_ari": float(adjusted_rand_score(true_labels, oracle_labels)),
        "oracle_accuracy": float(accuracy_score(true_labels, oracle_labels)),
        "oracle_correct_seconds": int(correct),
        "weighted_precision": float(w_prec),
        "weighted_recall": float(w_rec),
    }


def write_aligned_csv(
    out_csv: Path,
    true_labels: Sequence[str],
    raw_clusters: Sequence[int],
    oracle_labels: Sequence[str],
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["second", "true_label", "raw_cluster", "oracle_label"])
        for sec, (gt, cid, ora) in enumerate(zip(true_labels, raw_clusters, oracle_labels)):
            writer.writerow([sec, gt, cid, ora])
    tmp.replace(out_csv)


def evaluate_video(
    scan_name: str,
    true_log_path: Path,
    second_clusters: Sequence[int],
    aligned_csv_path: Optional[Path] = None,
) -> Dict[str, object]:
    true_rows = load_true_log(true_log_path)
    true_labels = [r[1] for r in true_rows]
    if len(second_clusters) != len(true_labels):
        raise ValueError(
            f"{scan_name}: predicted seconds ({len(second_clusters)}) != True_Log seconds ({len(true_labels)})"
        )

    raw_clusters = [int(c) for c in second_clusters]
    unassigned = [sec for sec, cid in enumerate(raw_clusters) if cid == -1]
    raw_keys = [f"{scan_name}:{cid}" for cid in raw_clusters]
    oracle_labels, oracle_map = build_oracle_labels(true_labels, raw_clusters)

    if aligned_csv_path is not None:
        write_aligned_csv(aligned_csv_path, true_labels, raw_clusters, oracle_labels)

    metrics = compute_metrics(true_labels, raw_keys, oracle_labels)
    metrics.update({
        "scan_name": scan_name,
        "unassigned_seconds": len(unassigned),
        "unassigned_second_indices": unassigned,
        "unique_raw_clusters_assigned": len({c for c in raw_clusters if c >= 0}),
        "unique_true_labels": len(set(true_labels)),
        "oracle_cluster_to_label": oracle_map,
        "aligned_csv_path": str(aligned_csv_path) if aligned_csv_path is not None else None,
    })
    return metrics


def load_prediction_seconds_csv(path: Path) -> List[int]:
    rows: List[Tuple[int, int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            rows.append((int(row["second"]), int(row["cluster"])))
    if [r[0] for r in rows] != list(range(len(rows))):
        raise ValueError(f"Non-contiguous seconds in {path}")
    return [r[1] for r in rows]


def evaluate_system(
    system: str,
    manifest: Dict[str, object],
    exp_dir: Path,
    selected_scans: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    videos = manifest["videos"]
    if selected_scans is not None:
        wanted = set(selected_scans)
        videos = [v for v in videos if v["scan_name"] in wanted]

    per_video: Dict[str, Dict[str, object]] = {}
    all_true: List[str] = []
    all_raw_keys: List[str] = []
    all_oracle: List[str] = []
    total_unassigned = 0

    for entry in videos:
        scan = entry["scan_name"]
        art_dir = exp_dir / "artifacts" / system / scan
        pred_csv = art_dir / "prediction_seconds.csv"
        if not pred_csv.is_file():
            continue
        second_clusters = load_prediction_seconds_csv(pred_csv)
        aligned_csv = art_dir / "aligned_seconds.csv"
        true_log_path = Path(entry["true_log_path"])
        res = evaluate_video(scan, true_log_path, second_clusters, aligned_csv_path=aligned_csv)
        per_video[scan] = res

        true_labels = [r[1] for r in load_true_log(true_log_path)]
        oracle_labels, _ = build_oracle_labels(true_labels, second_clusters)
        all_true.extend(true_labels)
        all_raw_keys.extend(f"{scan}:{cid}" for cid in second_clusters)
        all_oracle.extend(oracle_labels)
        total_unassigned += res["unassigned_seconds"]

    combined = None
    macro = None
    macro_sd = None
    weighted_mean = None
    per_class = None
    if per_video:
        combined = compute_metrics(all_true, all_raw_keys, all_oracle)
        combined["num_videos"] = len(per_video)
        combined["unassigned_seconds"] = total_unassigned
        metric_keys = (
            "raw_ri",
            "raw_ari",
            "oracle_ri",
            "oracle_ari",
            "oracle_accuracy",
            "weighted_precision",
            "weighted_recall",
        )
        weights = np.array([v["num_seconds"] for v in per_video.values()], dtype=np.float64)
        macro = {
            key: float(np.mean([v[key] for v in per_video.values()]))
            for key in metric_keys
        }
        macro_sd = {
            key: float(np.std([v[key] for v in per_video.values()], ddof=1)) if len(per_video) > 1 else 0.0
            for key in metric_keys
        }
        weighted_mean = {
            key: float(np.average([v[key] for v in per_video.values()], weights=weights))
            for key in metric_keys
        }
        class_labels = sorted(set(all_true), key=lambda lbl: (-all_true.count(lbl), lbl))
        p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            all_true, all_oracle, labels=class_labels, zero_division=0
        )
        per_class = {
            lbl: {
                "support_seconds": int(sup),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1),
            }
            for lbl, p, r, f1, sup in zip(class_labels, p_arr, r_arr, f1_arr, sup_arr)
        }

    return {
        "system": system,
        "num_videos_evaluated": len(per_video),
        "combined": combined,
        "macro_mean": macro,
        "macro_sd": macro_sd,
        "seconds_weighted_mean": weighted_mean,
        "per_class": per_class,
        "per_video": per_video,
    }


def _write_csv_dicts(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export_full_summary(manifest: Dict[str, object], exp_dir: Path, summary_dir: Path) -> Dict[str, object]:
    """Generate the 5 standard summary artifacts under experiments/ikea_asm/summary/."""
    summary_dir.mkdir(parents=True, exist_ok=True)
    scans = [v["scan_name"] for v in manifest["videos"]]
    manifest_by_scan = {v["scan_name"]: v for v in manifest["videos"]}

    # Load atomic results for M0 and E2
    res: Dict[str, Dict[str, Dict[str, object]]] = {"m0": {}, "e2": {}}
    for sys_name in ("m0", "e2"):
        for scan in scans:
            rp = exp_dir / "results" / sys_name / f"{scan}.json"
            data = json.loads(rp.read_text(encoding="utf-8"))
            if data.get("status") != "done":
                raise RuntimeError(f"Incomplete result for {sys_name}/{scan}: {data.get('status')}")
            res[sys_name][scan] = data

    eval_m0 = evaluate_system("m0", manifest, exp_dir, selected_scans=scans)
    eval_e2 = evaluate_system("e2", manifest, exp_dir, selected_scans=scans)

    # 1. ikea_performance_per_video.csv
    perf_per_video_rows: List[Dict[str, object]] = []
    for scan in scans:
        mv = manifest_by_scan[scan]
        dm0 = res["m0"][scan]
        de2 = res["e2"][scan]
        m0_tot = float(dm0["total_wall_s"])
        e2_tot = float(de2["total_wall_s"])
        row: Dict[str, object] = {
            "scan_name": scan,
            "frames_15fps": int(mv["frames_15fps"]),
            "duration_s": float(mv["duration_sec"]),
            "num_seconds": int(mv["num_seconds"]),
            "K": int(mv["K_second_level"]),
        }
        for stage, key in zip(STAGES, ("preprocess_s", "idt_s", "fv_s", "tw_finch_s")):
            v0 = float(dm0["stage_wall_s"][stage])
            v2 = float(de2["stage_wall_s"][stage])
            row[f"m0_{key}"] = round(v0, 4)
            row[f"e2_{key}"] = round(v2, 4)
            row[f"speedup_{key.removesuffix('_s')}"] = round(v0 / v2, 4) if v2 > 0 else None
        row.update({
            "m0_total_s": round(m0_tot, 4),
            "e2_total_s": round(e2_tot, 4),
            "speedup_total": round(m0_tot / e2_tot, 4),
            "m0_docker_peak_gib": round(int(dm0["docker_peak_ram_bytes"]) / GIB, 4),
            "e2_docker_peak_gib": round(int(de2["docker_peak_ram_bytes"]) / GIB, 4),
            "m0_fv_peak_gib": round(int(dm0["fv_peak_ram_bytes"]) / GIB, 4),
            "e2_fv_peak_gib": round(int(de2["fv_peak_ram_bytes"]) / GIB, 4),
            "e2_vram_peak_mib": int(de2["vram_peak_mib"]),
            "e2_gpu_peak_c": int(de2["gpu_peak_celsius"]),
            "m0_num_trajectories": int(dm0["num_trajectories"]),
            "e2_num_trajectories": int(de2["num_trajectories"]),
            "m0_zero_fallback_frames": int(dm0["zero_fallback_frames"]),
            "e2_zero_fallback_frames": int(de2["zero_fallback_frames"]),
        })
        perf_per_video_rows.append(row)

    _write_csv_dicts(
        summary_dir / "ikea_performance_per_video.csv",
        list(perf_per_video_rows[0].keys()),
        perf_per_video_rows,
    )

    # 2. ikea_performance_summary.csv
    perf_summary_rows: List[Dict[str, object]] = []
    for stage in (*STAGES, "Total"):
        if stage == "Total":
            m0_vals = np.array([float(res["m0"][s]["total_wall_s"]) for s in scans])
            e2_vals = np.array([float(res["e2"][s]["total_wall_s"]) for s in scans])
        else:
            m0_vals = np.array([float(res["m0"][s]["stage_wall_s"][stage]) for s in scans])
            e2_vals = np.array([float(res["e2"][s]["stage_wall_s"][stage]) for s in scans])
        ratios = m0_vals / e2_vals
        perf_summary_rows.append({
            "stage": stage,
            "m0_sum_s": round(float(m0_vals.sum()), 4),
            "e2_sum_s": round(float(e2_vals.sum()), 4),
            "aggregate_speedup": round(float(m0_vals.sum() / e2_vals.sum()), 4),
            "per_video_speedup_mean": round(float(ratios.mean()), 4),
            "per_video_speedup_sd": round(float(ratios.std(ddof=1)), 4),
            "per_video_speedup_min": round(float(ratios.min()), 4),
            "per_video_speedup_max": round(float(ratios.max()), 4),
            "m0_mean_s": round(float(m0_vals.mean()), 4),
            "e2_mean_s": round(float(e2_vals.mean()), 4),
        })

    _write_csv_dicts(
        summary_dir / "ikea_performance_summary.csv",
        list(perf_summary_rows[0].keys()),
        perf_summary_rows,
    )

    # 3. ikea_quality_per_video.csv
    qual_per_video_rows: List[Dict[str, object]] = []
    for scan in scans:
        mv = manifest_by_scan[scan]
        qm0 = eval_m0["per_video"][scan]
        qe2 = eval_e2["per_video"][scan]
        qual_per_video_rows.append({
            "scan_name": scan,
            "duration_s": round(float(mv["duration_sec"]), 2),
            "num_seconds": int(mv["num_seconds"]),
            "K": int(mv["K_second_level"]),
            "m0_total_s": round(float(res["m0"][scan]["total_wall_s"]), 2),
            "e2_total_s": round(float(res["e2"][scan]["total_wall_s"]), 2),
            "speedup": round(float(res["m0"][scan]["total_wall_s"]) / float(res["e2"][scan]["total_wall_s"]), 4),
            "m0_unassigned_s": int(qm0["unassigned_seconds"]),
            "e2_unassigned_s": int(qe2["unassigned_seconds"]),
            "m0_raw_ri": round(float(qm0["raw_ri"]), 6),
            "e2_raw_ri": round(float(qe2["raw_ri"]), 6),
            "m0_raw_ari": round(float(qm0["raw_ari"]), 6),
            "e2_raw_ari": round(float(qe2["raw_ari"]), 6),
            "m0_oracle_ri": round(float(qm0["oracle_ri"]), 6),
            "e2_oracle_ri": round(float(qe2["oracle_ri"]), 6),
            "m0_oracle_ari": round(float(qm0["oracle_ari"]), 6),
            "e2_oracle_ari": round(float(qe2["oracle_ari"]), 6),
            "m0_oracle_acc": round(float(qm0["oracle_accuracy"]), 6),
            "e2_oracle_acc": round(float(qe2["oracle_accuracy"]), 6),
            "m0_w_prec": round(float(qm0["weighted_precision"]), 6),
            "e2_w_prec": round(float(qe2["weighted_precision"]), 6),
            "m0_w_rec": round(float(qm0["weighted_recall"]), 6),
            "e2_w_rec": round(float(qe2["weighted_recall"]), 6),
        })

    _write_csv_dicts(
        summary_dir / "ikea_quality_per_video.csv",
        list(qual_per_video_rows[0].keys()),
        qual_per_video_rows,
    )

    # 4. ikea_per_class_metrics.csv
    class_rows: List[Dict[str, object]] = []
    for lbl, cm0 in eval_m0["per_class"].items():
        ce2 = eval_e2["per_class"][lbl]
        class_rows.append({
            "label": lbl,
            "support_seconds": int(cm0["support_seconds"]),
            "m0_precision": round(float(cm0["precision"]), 6),
            "m0_recall": round(float(cm0["recall"]), 6),
            "m0_f1": round(float(cm0["f1"]), 6),
            "e2_precision": round(float(ce2["precision"]), 6),
            "e2_recall": round(float(ce2["recall"]), 6),
            "e2_f1": round(float(ce2["f1"]), 6),
            "delta_precision": round(float(ce2["precision"] - cm0["precision"]), 6),
            "delta_recall": round(float(ce2["recall"] - cm0["recall"]), 6),
        })

    _write_csv_dicts(
        summary_dir / "ikea_per_class_metrics.csv",
        list(class_rows[0].keys()),
        class_rows,
    )

    # 5. ikea_quality_summary.json (complete machine-readable summary incl. resources & diagnostics)
    m0_trajs = [int(res["m0"][s]["num_trajectories"]) for s in scans]
    e2_trajs = [int(res["e2"][s]["num_trajectories"]) for s in scans]
    m0_zfb = [int(res["m0"][s]["zero_fallback_frames"]) for s in scans]
    e2_zfb = [int(res["e2"][s]["zero_fallback_frames"]) for s in scans]
    max_vram_mib = max(int(res["e2"][s]["vram_peak_mib"]) for s in scans)
    max_gpu_c = max(int(res["e2"][s]["gpu_peak_celsius"]) for s in scans)
    free_d_gb = shutil.disk_usage("D:\\").free / GIB
    free_c_gb = shutil.disk_usage("C:\\").free / GIB

    full_summary = {
        "dataset": "IKEA_ASM_Lack_TV_Bench_dev3_20videos",
        "num_videos": len(scans),
        "total_seconds": int(eval_m0["combined"]["num_seconds"]),
        "paper_table_4c_reference": PAPER_IKEA_REFERENCE,
        "performance_summary": perf_summary_rows,
        "resources": {
            "m0_max_docker_peak_ram_gib": round(max(int(res["m0"][s]["docker_peak_ram_bytes"]) for s in scans) / GIB, 4),
            "e2_max_docker_peak_ram_gib": round(max(int(res["e2"][s]["docker_peak_ram_bytes"]) for s in scans) / GIB, 4),
            "m0_max_fv_peak_ram_gib": round(max(int(res["m0"][s]["fv_peak_ram_bytes"]) for s in scans) / GIB, 4),
            "e2_max_fv_peak_ram_gib": round(max(int(res["e2"][s]["fv_peak_ram_bytes"]) for s in scans) / GIB, 4),
            "e2_max_vram_peak_mib": max_vram_mib,
            "e2_max_vram_peak_pct": round(100.0 * max_vram_mib / GPU_VRAM_TOTAL_MIB, 2),
            "e2_max_gpu_peak_celsius": max_gpu_c,
            "disk_free_d_gb": round(free_d_gb, 2),
            "disk_free_c_gb": round(free_c_gb, 2),
        },
        "diagnostics": {
            "total_seconds": int(eval_m0["combined"]["num_seconds"]),
            "m0_unassigned_seconds": int(eval_m0["combined"]["unassigned_seconds"]),
            "e2_unassigned_seconds": int(eval_e2["combined"]["unassigned_seconds"]),
            "m0_total_trajectories": sum(m0_trajs),
            "e2_total_trajectories": sum(e2_trajs),
            "m0_mean_trajectories": round(float(np.mean(m0_trajs)), 2),
            "e2_mean_trajectories": round(float(np.mean(e2_trajs)), 2),
            "trajectory_delta_pct": round(100.0 * (sum(e2_trajs) - sum(m0_trajs)) / sum(m0_trajs), 2),
            "m0_zero_fallback_videos": sum(1 for x in m0_zfb if x > 0),
            "m0_zero_fallback_total_frames": sum(m0_zfb),
            "e2_zero_fallback_videos": sum(1 for x in e2_zfb if x > 0),
            "e2_zero_fallback_total_frames": sum(e2_zfb),
            "total_fv_frames_m0": sum(int(res["m0"][s]["fv_rows"]) for s in scans),
            "total_fv_frames_e2": sum(int(res["e2"][s]["fv_rows"]) for s in scans),
        },
        "quality": {
            "m0": {
                "combined_pooled": eval_m0["combined"],
                "per_video_mean": eval_m0["macro_mean"],
                "per_video_sd": eval_m0["macro_sd"],
                "seconds_weighted_mean": eval_m0["seconds_weighted_mean"],
                "per_class": eval_m0["per_class"],
            },
            "e2": {
                "combined_pooled": eval_e2["combined"],
                "per_video_mean": eval_e2["macro_mean"],
                "per_video_sd": eval_e2["macro_sd"],
                "seconds_weighted_mean": eval_e2["seconds_weighted_mean"],
                "per_class": eval_e2["per_class"],
            },
        },
    }
    (summary_dir / "ikea_quality_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return full_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate IKEA ASM clustering predictions against True_Logs.")
    parser.add_argument("--system", choices=("m0", "e2", "both"), default="both")
    parser.add_argument("--videos", nargs="+", default=["all"], help="Scan names or 'all'")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--write-summary", action="store_true", help="Export full 20-video summary files to summary/")
    parser.add_argument("--summary-dir", type=Path, default=None, help="Override summary output directory")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.write_summary:
        sdir = args.summary_dir if args.summary_dir is not None else (args.exp_dir / "summary")
        full = export_full_summary(manifest, args.exp_dir, sdir)
        print(json.dumps(full, indent=2, ensure_ascii=False))
        return

    selected = None if args.videos == ["all"] else list(args.videos)
    systems = ("m0", "e2") if args.system == "both" else (args.system,)

    report = {
        sys_name: evaluate_system(sys_name, manifest, args.exp_dir, selected_scans=selected)
        for sys_name in systems
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
