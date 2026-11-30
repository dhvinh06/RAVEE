"""Multi-seed (5-run) FV + TW-FINCH verification on 20 IKEA ASM Lack_TV_Bench videos.

Reuses saved IDT trajectory.npy artifacts from experiments/ikea_asm/artifacts/{m0,e2}/
without rerunning Preprocessing or Docker IDT:
- run_idx = 0: directly reuses the Bài 1 results (verified 20/20 for M0 and E2).
- run_idx = 1, 2, 3, 4:
    * E2 (RAVEE_optz .venv): mode="optimized", random_state=run_idx, fit_samples=100000,
      gmm_tol=0.003, workers=6, posterior="numpy", threadpool_limits(1), TW-FINCH(req_clust=K).
    * M0 (RAVEE_org .venv): unmodified RAVEE_org extract_framewise_features (unseeded),
      TW-FINCH(req_clust=K).
- Atomic --resume per (system, run_idx, scan_name).
- Does NOT retain large frame_fv.txt for runs 1..4 to save disk space on D:.
- Exports summary/multiseed_summary.json, summary/multiseed_per_run.csv,
  and summary/multiseed_per_class.csv.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence


REPO_ROOT = Path(r"D:\Project 2026 java\RAVEE")
RAVEE_ORG = REPO_ROOT / "RAVEE_org"
RAVEE_OPTZ = REPO_ROOT / "RAVEE_optz"
ORG_PYTHON = RAVEE_ORG / ".venv" / "Scripts" / "python.exe"
OPTZ_PYTHON = RAVEE_OPTZ / ".venv" / "Scripts" / "python.exe"
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "ikea_asm_tv_bench" / "manifest_20.json"
DEFAULT_EXP_DIR = REPO_ROOT / "experiments" / "ikea_asm"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "multiseed_5"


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


def write_csv_dicts(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def is_done(res_path: Path) -> bool:
    if not res_path.is_file():
        return False
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
        return data.get("status") == "done"
    except Exception:
        return False


def import_run0(manifest: Dict[str, object], exp_dir: Path, out_dir: Path, systems: Sequence[str], resume: bool) -> None:
    """Verify and mirror run_idx = 0 directly from Bài 1 predictions/results."""
    sys.path.insert(0, str(exp_dir))
    from evaluate_ikea import evaluate_video, load_prediction_seconds_csv

    for sys_name in systems:
        imported = 0
        skipped = 0
        for entry in manifest["videos"]:
            scan = entry["scan_name"]
            res_dst = out_dir / "results" / sys_name / "run_0" / f"{scan}.json"
            pred_dst = out_dir / "predictions" / sys_name / "run_0" / f"{scan}_prediction_seconds.csv"
            if resume and is_done(res_dst) and pred_dst.is_file():
                skipped += 1
                continue

            src_res = exp_dir / "results" / sys_name / f"{scan}.json"
            src_pred = exp_dir / "artifacts" / sys_name / scan / "prediction_seconds.csv"
            if not src_res.is_file() or not src_pred.is_file():
                raise FileNotFoundError(f"Missing Bài 1 run_0 artifact for {sys_name}/{scan}: {src_res} / {src_pred}")

            b1 = json.loads(src_res.read_text(encoding="utf-8"))
            if b1.get("status") != "done":
                raise RuntimeError(f"Bài 1 run_0 not done for {sys_name}/{scan}")

            second_clusters = load_prediction_seconds_csv(src_pred)
            metrics = evaluate_video(scan, Path(entry["true_log_path"]), second_clusters, aligned_csv_path=None)
            if metrics["unassigned_seconds"] != 0:
                raise RuntimeError(f"Unexpected unassigned seconds in run_0 {sys_name}/{scan}: {metrics['unassigned_seconds']}")

            pred_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pred, pred_dst)
            record = {
                "status": "done",
                "system": sys_name,
                "run_idx": 0,
                "seed": 0 if sys_name == "e2" else None,
                "source": "reused_bai1_run0",
                "scan_name": scan,
                "requested_clusters": int(entry["K_second_level"]),
                "num_seconds": int(entry["num_seconds"]),
                "fv_wall_s": float(b1["stage_wall_s"]["Fisher Vector"]),
                "finch_wall_s": float(b1["stage_wall_s"]["TW-FINCH"]),
                "prediction_seconds_path": str(pred_dst),
                "evaluation": metrics,
                "imported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            write_json_atomic(res_dst, record)
            imported += 1
        print(f"[RUN 0 {sys_name.upper()}] verified 20/20 (imported={imported}, skipped={skipped})", flush=True)


def run_worker(system: str, run_idx: int, manifest_path: Path, exp_dir: Path, out_dir: Path, resume: bool) -> None:
    """Execute FV + TW-FINCH for all 20 videos for one (system, run_idx) inside the system's venv."""
    sys.dont_write_bytecode = True
    if system == "e2":
        os.environ.update(
            RAVEE_FV_SEED=str(run_idx),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        sys.path[:0] = [str(RAVEE_OPTZ), str(RAVEE_OPTZ / "toolbox"), str(exp_dir)]
    else:
        sys.path[:0] = [str(RAVEE_ORG), str(RAVEE_ORG / "toolbox"), str(exp_dir)]

    import numpy as np
    from evaluate_ikea import FPS_RESIZE, bin_frames_to_seconds, evaluate_video

    if system == "e2":
        from threadpoolctl import threadpool_limits
        from finch.finch import FINCH
        from toolbox.feature_extraction import extract_framewise_features
    else:
        from feature_extraction import extract_framewise_features
        from finch.finch import FINCH

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = manifest["videos"]
    t_run_start = time.perf_counter()

    for v_idx, entry in enumerate(videos, 1):
        scan = str(entry["scan_name"])
        req_k = int(entry["K_second_level"])
        num_seconds = int(entry["num_seconds"])
        true_log_path = Path(str(entry["true_log_path"])).resolve(strict=True)

        res_dst = out_dir / "results" / system / f"run_{run_idx}" / f"{scan}.json"
        pred_dst = out_dir / "predictions" / system / f"run_{run_idx}" / f"{scan}_prediction_seconds.csv"
        if resume and is_done(res_dst) and pred_dst.is_file():
            print(f"  [SKIP] {system.upper()} run={run_idx} ({v_idx:2d}/20) {scan}", flush=True)
            continue

        art_dir = exp_dir / "artifacts" / system / scan
        traj_path = art_dir / "trajectory.npy"
        fidx_path = art_dir / "frame_indices.npy"
        if not traj_path.is_file() or not fidx_path.is_file():
            raise FileNotFoundError(f"Missing saved IDT artifacts for {system}/{scan}: {art_dir}")

        frame_indices = np.load(str(fidx_path))

        # Use a temporary directory for FV text output so frame_fv.txt is discarded right after FINCH.
        with tempfile.TemporaryDirectory(prefix=f"ravee-ms-{system}-r{run_idx}-") as tmp_dir:
            t0 = time.perf_counter()
            if system == "e2":
                with threadpool_limits(limits=1):
                    features = extract_framewise_features(
                        str(traj_path),
                        tmp_dir,
                        mode="optimized",
                        random_state=run_idx,
                        fit_samples=100000,
                        gmm_tol=0.003,
                        workers=6,
                        posterior="numpy",
                        progress=lambda *_: None,
                    )
            else:
                features = extract_framewise_features(str(traj_path), tmp_dir)
            fv_wall_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        _, _, partition = FINCH(features, req_clust=req_k, tw_finch=True)
        finch_wall_s = time.perf_counter() - t1

        partition = np.asarray(partition, dtype=np.int64).reshape(-1)
        actual_k = int(np.unique(partition).size)
        if actual_k != req_k:
            print(f"  [WARN] {system.upper()} run={run_idx} {scan}: FINCH returned actual_clusters={actual_k} (requested {req_k})", flush=True)
        if len(partition) != len(frame_indices):
            raise RuntimeError(f"{system} run={run_idx} {scan}: len(partition)={len(partition)} != len(frame_indices)={len(frame_indices)}")

        second_clusters, unassigned = bin_frames_to_seconds(frame_indices, partition, num_seconds, fps=FPS_RESIZE)
        if unassigned:
            raise RuntimeError(f"{system} run={run_idx} {scan}: unexpected unassigned seconds {unassigned}")

        write_csv_rows(
            pred_dst,
            ("video", "second", "cluster"),
            [(scan, sec, cid) for sec, cid in enumerate(second_clusters)],
        )
        metrics = evaluate_video(scan, true_log_path, second_clusters, aligned_csv_path=None)

        record = {
            "status": "done",
            "system": system,
            "run_idx": run_idx,
            "seed": run_idx if system == "e2" else None,
            "source": "recomputed_from_saved_trajectory",
            "scan_name": scan,
            "requested_clusters": req_k,
            "actual_clusters": actual_k,
            "num_seconds": num_seconds,
            "fv_wall_s": round(fv_wall_s, 4),
            "finch_wall_s": round(finch_wall_s, 4),
            "prediction_seconds_path": str(pred_dst),
            "evaluation": metrics,
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        write_json_atomic(res_dst, record)
        print(
            f"  [DONE] {system.upper()} run={run_idx} ({v_idx:2d}/20) {scan} | "
            f"FV={fv_wall_s:5.1f}s FINCH={finch_wall_s:.2f}s | "
            f"RawARI={metrics['raw_ari']:.4f} OraARI={metrics['oracle_ari']:.4f} OraAcc={metrics['oracle_accuracy']:.4f}",
            flush=True,
        )

    print(f"=== FINISHED {system.upper()} run={run_idx} in {time.perf_counter() - t_run_start:.1f}s ===", flush=True)


def aggregate_summary(manifest: Dict[str, object], exp_dir: Path, out_dir: Path, runs: Sequence[int] = (0, 1, 2, 3, 4)) -> Dict[str, object]:
    """Verify all 5 x 20 = 100 records per system and export the 3 summary files."""
    sys.path.insert(0, str(exp_dir))
    import numpy as np
    from sklearn.metrics import precision_recall_fscore_support
    from evaluate_ikea import (
        build_oracle_labels,
        compute_metrics,
        load_prediction_seconds_csv,
        load_true_log,
    )

    videos = manifest["videos"]
    scans = [v["scan_name"] for v in videos]
    true_logs = {v["scan_name"]: [r[1] for r in load_true_log(Path(v["true_log_path"]))] for v in videos}
    all_true_flat = [lbl for scan in scans for lbl in true_logs[scan]]
    class_labels = sorted(set(all_true_flat), key=lambda lbl: (-all_true_flat.count(lbl), lbl))
    support_by_class = {lbl: all_true_flat.count(lbl) for lbl in class_labels}
    weights = np.array([len(true_logs[scan]) for scan in scans], dtype=np.float64)

    pooled_keys = ("oracle_ri", "oracle_ari", "oracle_accuracy", "weighted_precision", "weighted_recall")
    per_vid_keys = ("raw_ri", "raw_ari", "oracle_ri", "oracle_ari", "oracle_accuracy")

    per_run_rows: List[Dict[str, object]] = []
    sys_data: Dict[str, Dict[str, object]] = {}

    for sys_name in ("m0", "e2"):
        run_summaries: List[Dict[str, object]] = []
        per_class_prec = {lbl: [] for lbl in class_labels}
        per_class_rec = {lbl: [] for lbl in class_labels}
        per_class_f1 = {lbl: [] for lbl in class_labels}

        for r in runs:
            all_true: List[str] = []
            all_raw_keys: List[str] = []
            all_oracle: List[str] = []
            vid_metrics: List[Dict[str, object]] = []
            total_unassigned = 0
            total_fv_s = 0.0
            total_finch_s = 0.0

            for entry in videos:
                scan = entry["scan_name"]
                rp = out_dir / "results" / sys_name / f"run_{r}" / f"{scan}.json"
                if not rp.is_file():
                    raise FileNotFoundError(f"Missing result: {rp}")
                rec = json.loads(rp.read_text(encoding="utf-8"))
                if rec.get("status") != "done":
                    raise RuntimeError(f"Incomplete record: {rp}")

                pred_path = Path(rec["prediction_seconds_path"])
                second_clusters = load_prediction_seconds_csv(pred_path)
                gt_labels = true_logs[scan]
                if len(second_clusters) != len(gt_labels):
                    raise ValueError(f"Length mismatch for {sys_name}/run_{r}/{scan}")

                unassigned = sum(1 for c in second_clusters if c == -1)
                total_unassigned += unassigned
                oracle_labels, _ = build_oracle_labels(gt_labels, second_clusters)

                all_true.extend(gt_labels)
                all_raw_keys.extend(f"{scan}:{cid}" for cid in second_clusters)
                all_oracle.extend(oracle_labels)

                vid_metrics.append(rec["evaluation"])
                total_fv_s += float(rec["fv_wall_s"])
                total_finch_s += float(rec["finch_wall_s"])

            if total_unassigned != 0:
                raise RuntimeError(f"{sys_name} run_{r} had {total_unassigned} unassigned seconds!")

            pooled = compute_metrics(all_true, all_raw_keys, all_oracle)
            pooled["unassigned_seconds"] = total_unassigned
            macro = {k: float(np.mean([m[k] for m in vid_metrics])) for k in per_vid_keys}
            wmean = {k: float(np.average([m[k] for m in vid_metrics], weights=weights)) for k in per_vid_keys}

            p_arr, r_arr, f1_arr, _ = precision_recall_fscore_support(
                all_true, all_oracle, labels=class_labels, zero_division=0
            )
            for lbl, pv, rv, fv in zip(class_labels, p_arr, r_arr, f1_arr):
                per_class_prec[lbl].append(float(pv))
                per_class_rec[lbl].append(float(rv))
                per_class_f1[lbl].append(float(fv))

            rs = {
                "system": sys_name,
                "run_idx": r,
                "seed": r if sys_name == "e2" else None,
                "num_videos": len(videos),
                "total_seconds": len(all_true),
                "unassigned_seconds": total_unassigned,
                "fv_sum_s": round(total_fv_s, 3),
                "finch_sum_s": round(total_finch_s, 3),
                "pooled": pooled,
                "per_video_mean": macro,
                "per_video_weighted_mean": wmean,
            }
            run_summaries.append(rs)

            per_run_rows.append({
                "system": sys_name,
                "run_idx": r,
                "seed": "" if sys_name == "m0" else r,
                "total_seconds": len(all_true),
                "unassigned_seconds": total_unassigned,
                "fv_sum_s": round(total_fv_s, 3),
                "finch_sum_s": round(total_finch_s, 3),
                "pooled_oracle_ri": round(pooled["oracle_ri"], 6),
                "pooled_oracle_ari": round(pooled["oracle_ari"], 6),
                "pooled_oracle_acc": round(pooled["oracle_accuracy"], 6),
                "pooled_w_prec": round(pooled["weighted_precision"], 6),
                "pooled_w_rec": round(pooled["weighted_recall"], 6),
                "mean_raw_ri": round(macro["raw_ri"], 6),
                "mean_raw_ari": round(macro["raw_ari"], 6),
                "mean_oracle_ri": round(macro["oracle_ri"], 6),
                "mean_oracle_ari": round(macro["oracle_ari"], 6),
                "mean_oracle_acc": round(macro["oracle_accuracy"], 6),
                "wmean_raw_ari": round(wmean["raw_ari"], 6),
                "wmean_oracle_ari": round(wmean["oracle_ari"], 6),
            })

        def stats(vals: Sequence[float]) -> Dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
            }

        sys_data[sys_name] = {
            "runs": run_summaries,
            "pooled_stats": {k: stats([rs["pooled"][k] for rs in run_summaries]) for k in pooled_keys},
            "per_video_mean_stats": {k: stats([rs["per_video_mean"][k] for rs in run_summaries]) for k in per_vid_keys},
            "per_video_weighted_stats": {k: stats([rs["per_video_weighted_mean"][k] for rs in run_summaries]) for k in per_vid_keys},
            "per_class_stats": {
                lbl: {
                    "support_seconds": support_by_class[lbl],
                    "precision": stats(per_class_prec[lbl]),
                    "recall": stats(per_class_rec[lbl]),
                    "f1": stats(per_class_f1[lbl]),
                }
                for lbl in class_labels
            },
        }

    # Build deltas (E2 - M0)
    pooled_deltas = {
        k: round(sys_data["e2"]["pooled_stats"][k]["mean"] - sys_data["m0"]["pooled_stats"][k]["mean"], 6)
        for k in pooled_keys
    }
    per_vid_deltas = {
        k: round(sys_data["e2"]["per_video_mean_stats"][k]["mean"] - sys_data["m0"]["per_video_mean_stats"][k]["mean"], 6)
        for k in per_vid_keys
    }

    per_class_rows: List[Dict[str, object]] = []
    for lbl in class_labels:
        cm0 = sys_data["m0"]["per_class_stats"][lbl]
        ce2 = sys_data["e2"]["per_class_stats"][lbl]
        per_class_rows.append({
            "label": lbl,
            "support_seconds": support_by_class[lbl],
            "m0_prec_mean": round(cm0["precision"]["mean"], 6),
            "m0_prec_sd": round(cm0["precision"]["sd"], 6),
            "m0_rec_mean": round(cm0["recall"]["mean"], 6),
            "m0_rec_sd": round(cm0["recall"]["sd"], 6),
            "e2_prec_mean": round(ce2["precision"]["mean"], 6),
            "e2_prec_sd": round(ce2["precision"]["sd"], 6),
            "e2_rec_mean": round(ce2["recall"]["mean"], 6),
            "e2_rec_sd": round(ce2["recall"]["sd"], 6),
            "delta_prec_mean": round(ce2["precision"]["mean"] - cm0["precision"]["mean"], 6),
            "delta_rec_mean": round(ce2["recall"]["mean"] - cm0["recall"]["mean"], 6),
        })

    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv_dicts(summary_dir / "multiseed_per_run.csv", list(per_run_rows[0].keys()), per_run_rows)
    write_csv_dicts(summary_dir / "multiseed_per_class.csv", list(per_class_rows[0].keys()), per_class_rows)

    summary = {
        "dataset": "IKEA_ASM_Lack_TV_Bench_dev3_20videos",
        "num_videos": len(videos),
        "num_runs_per_system": len(runs),
        "total_records_per_system": len(videos) * len(runs),
        "total_seconds_per_run": len(all_true_flat),
        "runs": list(runs),
        "delta_pooled_mean_e2_minus_m0": pooled_deltas,
        "delta_per_video_mean_e2_minus_m0": per_vid_deltas,
        "systems": sys_data,
        "disk_free_d_gb": round(shutil.disk_usage("D:\\").free / 1024**3, 2),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json_atomic(summary_dir / "multiseed_summary.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Multi-seed (5-run) FV + TW-FINCH verification on IKEA ASM.")
    parser.add_argument("--system", choices=("e2", "m0", "both"), default="both",
                        help="System to run ('both' runs E2 first, then M0 sequentially).")
    parser.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--resume", action="store_true", help="Skip completed (system, run_idx, scan_name) records.")
    parser.add_argument("--summarize-only", action="store_true", help="Only aggregate existing 5x20 records.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    # Internal worker dispatch
    parser.add_argument("--_worker", choices=("e2", "m0"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_run-idx", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker is not None:
        run_worker(args._worker, args._run_idx, args.manifest, args.exp_dir, args.out_dir, args.resume)
        return

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.summarize_only:
        summary = aggregate_summary(manifest, args.exp_dir, args.out_dir, runs=args.runs)
        print(json.dumps({
            "delta_pooled_mean_e2_minus_m0": summary["delta_pooled_mean_e2_minus_m0"],
            "delta_per_video_mean_e2_minus_m0": summary["delta_per_video_mean_e2_minus_m0"],
            "disk_free_d_gb": summary["disk_free_d_gb"],
        }, indent=2))
        return

    systems = ("e2", "m0") if args.system == "both" else (args.system,)
    if 0 in args.runs:
        import_run0(manifest, args.exp_dir, args.out_dir, systems, args.resume)

    extra_runs = [r for r in args.runs if r != 0]
    script_path = Path(__file__).resolve()
    for sys_name in systems:
        py_exec = OPTZ_PYTHON if sys_name == "e2" else ORG_PYTHON
        for r in extra_runs:
            print(f"\n=== START {sys_name.upper()} RUN {r} (20 videos, FV + TW-FINCH) ===", flush=True)
            cmd = [
                str(py_exec), "-B", "-u", str(script_path),
                "--_worker", sys_name,
                "--_run-idx", str(r),
                "--manifest", str(args.manifest.resolve()),
                "--exp-dir", str(args.exp_dir.resolve()),
                "--out-dir", str(args.out_dir.resolve()),
            ]
            if args.resume:
                cmd.append("--resume")
            subprocess.run(cmd, check=True)

    if set(systems) == {"e2", "m0"} and set(args.runs) >= {0, 1, 2, 3, 4}:
        aggregate_summary(manifest, args.exp_dir, args.out_dir, runs=(0, 1, 2, 3, 4))
        print("\n=== ALL 5x20x2 RUNS VERIFIED & SUMMARY EXPORTED ===", flush=True)


if __name__ == "__main__":
    main()
