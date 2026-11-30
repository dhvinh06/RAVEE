"""Bài 2 IKEA ASM Robustness Experiment (Sec. 5.2.3 of RAVEE paper).

Evaluates 10 runs (run 0..4 reused from multiseed_5 + run 5..9 newly computed from
saved IDT trajectory.npy) on 0007_black_table_02_01_2019_08_16_13_21 (K=7, 94s)
for both E2 (seeds 0..9) and M0 (10 independent unseeded runs).

Computes over all C(10, 2) = 45 pairs of 94-second raw_cluster arrays:
- Pairwise ARI (sklearn.metrics.adjusted_rand_score)
- Pairwise Jaccard (pair-counting: n11 / (n11 + n10 + n01))
- Auxiliary diagnostics: Pairwise Rand Index, Hungarian-aligned Micro Jaccard
- Quality across 10 runs vs True_Log (Raw RI/ARI, Oracle RI/ARI/Accuracy)

Exports under experiments/ikea_asm/robustness_0007/summary/:
- robustness_summary.json
- pairwise_45_pairs.csv
- runs_10_detail.csv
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
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(r"D:\Project 2026 java\RAVEE")
RAVEE_ORG = REPO_ROOT / "RAVEE_org"
RAVEE_OPTZ = REPO_ROOT / "RAVEE_optz"
ORG_PYTHON = RAVEE_ORG / ".venv" / "Scripts" / "python.exe"
OPTZ_PYTHON = RAVEE_OPTZ / ".venv" / "Scripts" / "python.exe"
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "ikea_asm_tv_bench" / "manifest_20.json"
DEFAULT_EXP_DIR = REPO_ROOT / "experiments" / "ikea_asm"
DEFAULT_MS_DIR = DEFAULT_EXP_DIR / "multiseed_5"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "robustness_0007"
TARGET_SCAN = "0007_black_table_02_01_2019_08_16_13_21"
PAPER_ROBUSTNESS_REF = {
    "pairwise_ari_mean": 0.8196,
    "pairwise_ari_sd": 0.0617,
    "pairwise_jaccard_mean": 0.6231,
    "pairwise_jaccard_sd": 0.1562,
}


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


def is_done(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "done"
    except Exception:
        return False


def get_scan_entry(manifest_path: Path) -> Dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for v in manifest["videos"]:
        if v["scan_name"] == TARGET_SCAN:
            return v
    raise KeyError(f"Target scan not found in manifest: {TARGET_SCAN}")


def import_existing_runs(entry: Dict[str, object], exp_dir: Path, ms_dir: Path, out_dir: Path) -> None:
    """Step 1: Verify and mirror run 0..4 of video 0007 from multiseed_5/."""
    sys.path.insert(0, str(exp_dir))
    from evaluate_ikea import evaluate_video, load_prediction_seconds_csv

    num_seconds = int(entry["num_seconds"])
    req_k = int(entry["K_second_level"])
    true_log_path = Path(str(entry["true_log_path"])).resolve(strict=True)

    for sys_name in ("e2", "m0"):
        for r in range(5):
            src_res = ms_dir / "results" / sys_name / f"run_{r}" / f"{TARGET_SCAN}.json"
            src_pred = ms_dir / "predictions" / sys_name / f"run_{r}" / f"{TARGET_SCAN}_prediction_seconds.csv"
            if not src_res.is_file() or not src_pred.is_file():
                raise FileNotFoundError(f"Missing multiseed_5 run_{r} for {sys_name}: {src_res} / {src_pred}")

            ms_rec = json.loads(src_res.read_text(encoding="utf-8"))
            if ms_rec.get("status") != "done":
                raise RuntimeError(f"multiseed_5 run_{r} not done for {sys_name}")

            raw_clusters = load_prediction_seconds_csv(src_pred)
            if len(raw_clusters) != num_seconds:
                raise ValueError(f"{sys_name} run_{r}: len={len(raw_clusters)} != {num_seconds}")
            if any(c == -1 for c in raw_clusters):
                raise ValueError(f"{sys_name} run_{r}: found Unassigned (-1) seconds")

            metrics = evaluate_video(TARGET_SCAN, true_log_path, raw_clusters, aligned_csv_path=None)
            actual_k = int(ms_rec.get("actual_clusters", len(set(raw_clusters))))

            dst_pred = out_dir / "predictions" / sys_name / f"run_{r}_prediction_seconds.csv"
            dst_pred.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pred, dst_pred)

            record = {
                "status": "done",
                "system": sys_name,
                "run_idx": r,
                "seed": r if sys_name == "e2" else None,
                "source": f"reused_multiseed_5_run_{r}",
                "scan_name": TARGET_SCAN,
                "requested_clusters": req_k,
                "actual_clusters": actual_k,
                "num_seconds": num_seconds,
                "unassigned_seconds": 0,
                "raw_clusters": raw_clusters,
                "fv_wall_s": float(ms_rec["fv_wall_s"]),
                "finch_wall_s": float(ms_rec["finch_wall_s"]),
                "prediction_seconds_path": str(dst_pred),
                "evaluation": metrics,
            }
            write_json_atomic(out_dir / "results" / sys_name / f"run_{r}.json", record)
        print(f"[STEP 1 OK] Verified & imported runs 0..4 for {sys_name.upper()} (94s each, 0 Unassigned)", flush=True)


def run_worker(system: str, runs: Sequence[int], manifest_path: Path, exp_dir: Path, out_dir: Path, resume: bool) -> None:
    """Step 2 worker: runs FV -> TW-FINCH -> 1s binning on saved 0007 trajectory.npy."""
    sys.dont_write_bytecode = True
    if system == "e2":
        os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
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

    entry = get_scan_entry(manifest_path)
    req_k = int(entry["K_second_level"])
    num_seconds = int(entry["num_seconds"])
    true_log_path = Path(str(entry["true_log_path"])).resolve(strict=True)
    art_dir = exp_dir / "artifacts" / system / TARGET_SCAN
    traj_path = art_dir / "trajectory.npy"
    fidx_path = art_dir / "frame_indices.npy"
    frame_indices = np.load(str(fidx_path))

    for r in runs:
        res_dst = out_dir / "results" / system / f"run_{r}.json"
        pred_dst = out_dir / "predictions" / system / f"run_{r}_prediction_seconds.csv"
        if resume and is_done(res_dst) and pred_dst.is_file():
            print(f"  [SKIP] {system.upper()} run={r}", flush=True)
            continue

        if system == "e2":
            os.environ["RAVEE_FV_SEED"] = str(r)

        with tempfile.TemporaryDirectory(prefix=f"ravee-rob-{system}-r{r}-") as tmp_dir:
            t0 = time.perf_counter()
            if system == "e2":
                with threadpool_limits(limits=1):
                    features = extract_framewise_features(
                        str(traj_path),
                        tmp_dir,
                        mode="optimized",
                        random_state=r,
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
            print(f"  [WARN] {system.upper()} run={r}: actual_clusters={actual_k} (requested {req_k})", flush=True)
        if len(partition) != len(frame_indices):
            raise RuntimeError(f"Length mismatch: partition={len(partition)} vs frame_indices={len(frame_indices)}")

        raw_clusters, unassigned = bin_frames_to_seconds(frame_indices, partition, num_seconds, fps=FPS_RESIZE)
        if unassigned:
            raise RuntimeError(f"{system} run={r}: unexpected unassigned seconds {unassigned}")

        write_csv_rows(
            pred_dst,
            ("video", "second", "cluster"),
            [(TARGET_SCAN, sec, cid) for sec, cid in enumerate(raw_clusters)],
        )
        metrics = evaluate_video(TARGET_SCAN, true_log_path, raw_clusters, aligned_csv_path=None)

        record = {
            "status": "done",
            "system": system,
            "run_idx": r,
            "seed": r if system == "e2" else None,
            "source": "recomputed_from_saved_trajectory",
            "scan_name": TARGET_SCAN,
            "requested_clusters": req_k,
            "actual_clusters": actual_k,
            "num_seconds": num_seconds,
            "unassigned_seconds": 0,
            "raw_clusters": raw_clusters,
            "fv_wall_s": round(fv_wall_s, 4),
            "finch_wall_s": round(finch_wall_s, 4),
            "prediction_seconds_path": str(pred_dst),
            "evaluation": metrics,
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        write_json_atomic(res_dst, record)
        print(
            f"  [DONE] {system.upper()} run={r} | K={actual_k}/{req_k} | FV={fv_wall_s:5.1f}s FINCH={finch_wall_s:.2f}s | "
            f"RawARI={metrics['raw_ari']:.4f} OraARI={metrics['oracle_ari']:.4f} OraAcc={metrics['oracle_accuracy']:.4f}",
            flush=True,
        )


def pair_counting_jaccard(labels_a: Sequence[int], labels_b: Sequence[int]) -> Tuple[float, int, int, int]:
    """Pair-counting Jaccard index over all C(N, 2) ordered pairs (u < v): n11 / (n11 + n10 + n01)."""
    import numpy as np

    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    n = len(a)
    iu = np.triu_indices(n, k=1)
    same_a = a[iu[0]] == a[iu[1]]
    same_b = b[iu[0]] == b[iu[1]]
    n11 = int(np.sum(same_a & same_b))
    n10 = int(np.sum(same_a & ~same_b))
    n01 = int(np.sum(~same_a & same_b))
    denom = n11 + n10 + n01
    j = (n11 / denom) if denom > 0 else 1.0
    return float(j), n11, n10, n01


def hungarian_micro_jaccard(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Optimal 1-to-1 cluster alignment via Hungarian algorithm; micro Jaccard = match / (2N - match)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    cm = np.zeros((len(ua), len(ub)), dtype=np.int64)
    np.add.at(cm, (ia, ib), 1)
    row_ind, col_ind = linear_sum_assignment(-cm)
    matches = int(cm[row_ind, col_ind].sum())
    n = len(a)
    return float(matches / (2 * n - matches)) if n > 0 else 1.0


def summarize_robustness(out_dir: Path) -> Dict[str, object]:
    """Step 3: Compute all 45-pair robustness metrics & 10-run quality stats and export 3 files."""
    import numpy as np
    from sklearn.metrics import adjusted_rand_score, rand_score

    def stats(vals: Sequence[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    pair_rows: List[Dict[str, object]] = []
    run_rows: List[Dict[str, object]] = []
    systems_out: Dict[str, Dict[str, object]] = {}

    for sys_name in ("m0", "e2"):
        runs_data: List[Dict[str, object]] = []
        for r in range(10):
            rp = out_dir / "results" / sys_name / f"run_{r}.json"
            rec = json.loads(rp.read_text(encoding="utf-8"))
            assert rec["status"] == "done" and rec["num_seconds"] == 94 and rec["unassigned_seconds"] == 0
            runs_data.append(rec)
            ev = rec["evaluation"]
            run_rows.append({
                "system": sys_name,
                "run_idx": r,
                "seed": "" if sys_name == "m0" else r,
                "requested_clusters": rec["requested_clusters"],
                "actual_clusters": rec["actual_clusters"],
                "num_seconds": rec["num_seconds"],
                "unassigned_seconds": rec["unassigned_seconds"],
                "fv_wall_s": rec["fv_wall_s"],
                "finch_wall_s": rec["finch_wall_s"],
                "raw_ri": round(ev["raw_ri"], 6),
                "raw_ari": round(ev["raw_ari"], 6),
                "oracle_ri": round(ev["oracle_ri"], 6),
                "oracle_ari": round(ev["oracle_ari"], 6),
                "oracle_accuracy": round(ev["oracle_accuracy"], 6),
                "weighted_precision": round(ev["weighted_precision"], 6),
                "weighted_recall": round(ev["weighted_recall"], 6),
            })

        # Compute all 45 pairs (0 <= i < j <= 9)
        ari_list, jac_list, ri_list, hjac_list = [], [], [], []
        for i in range(10):
            for j in range(i + 1, 10):
                li = runs_data[i]["raw_clusters"]
                lj = runs_data[j]["raw_clusters"]
                p_ari = float(adjusted_rand_score(li, lj))
                p_ri = float(rand_score(li, lj))
                p_jac, n11, n10, n01 = pair_counting_jaccard(li, lj)
                p_hjac = hungarian_micro_jaccard(li, lj)

                ari_list.append(p_ari)
                jac_list.append(p_jac)
                ri_list.append(p_ri)
                hjac_list.append(p_hjac)

                pair_rows.append({
                    "system": sys_name,
                    "run_i": i,
                    "run_j": j,
                    "pairwise_ari": round(p_ari, 6),
                    "pairwise_jaccard": round(p_jac, 6),
                    "n11": n11,
                    "n10": n10,
                    "n01": n01,
                    "pairwise_ri": round(p_ri, 6),
                    "hungarian_micro_jaccard": round(p_hjac, 6),
                })

        assert len(ari_list) == 45
        q_keys = ("raw_ri", "raw_ari", "oracle_ri", "oracle_ari", "oracle_accuracy", "weighted_precision", "weighted_recall")
        systems_out[sys_name] = {
            "num_runs": 10,
            "num_pairs": 45,
            "total_unassigned_seconds": sum(int(d["unassigned_seconds"]) for d in runs_data),
            "actual_clusters_per_run": [int(d["actual_clusters"]) for d in runs_data],
            "pairwise_45_stats": {
                "pairwise_ari": stats(ari_list),
                "pairwise_jaccard": stats(jac_list),
                "pairwise_ri": stats(ri_list),
                "hungarian_micro_jaccard": stats(hjac_list),
            },
            "quality_10_runs_vs_true_log": {
                k: stats([float(d["evaluation"][k]) for d in runs_data]) for k in q_keys
            },
        }

    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv_dicts(summary_dir / "pairwise_45_pairs.csv", list(pair_rows[0].keys()), pair_rows)
    write_csv_dicts(summary_dir / "runs_10_detail.csv", list(run_rows[0].keys()), run_rows)

    summary = {
        "experiment": "Bài 2 — Robustness 10 runs on 0007_black_table_02_01_2019_08_16_13_21 (K=7, 94s)",
        "scan_name": TARGET_SCAN,
        "requested_clusters": 7,
        "num_seconds": 94,
        "paper_sec_5_2_3_reference": PAPER_ROBUSTNESS_REF,
        "systems": systems_out,
        "delta_e2_minus_m0": {
            "pairwise_ari_mean": round(
                systems_out["e2"]["pairwise_45_stats"]["pairwise_ari"]["mean"]
                - systems_out["m0"]["pairwise_45_stats"]["pairwise_ari"]["mean"], 6
            ),
            "pairwise_jaccard_mean": round(
                systems_out["e2"]["pairwise_45_stats"]["pairwise_jaccard"]["mean"]
                - systems_out["m0"]["pairwise_45_stats"]["pairwise_jaccard"]["mean"], 6
            ),
            "oracle_accuracy_mean": round(
                systems_out["e2"]["quality_10_runs_vs_true_log"]["oracle_accuracy"]["mean"]
                - systems_out["m0"]["quality_10_runs_vs_true_log"]["oracle_accuracy"]["mean"], 6
            ),
            "oracle_ari_mean": round(
                systems_out["e2"]["quality_10_runs_vs_true_log"]["oracle_ari"]["mean"]
                - systems_out["m0"]["quality_10_runs_vs_true_log"]["oracle_ari"]["mean"], 6
            ),
            "raw_ari_mean": round(
                systems_out["e2"]["quality_10_runs_vs_true_log"]["raw_ari"]["mean"]
                - systems_out["m0"]["quality_10_runs_vs_true_log"]["raw_ari"]["mean"], 6
            ),
        },
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json_atomic(summary_dir / "robustness_summary.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Bài 2 Robustness (10 runs) on video 0007.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--ms-dir", type=Path, default=DEFAULT_MS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--_worker", choices=("e2", "m0"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_runs", type=int, nargs="+", default=[5, 6, 7, 8, 9], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker is not None:
        run_worker(args._worker, args._runs, args.manifest, args.exp_dir, args.out_dir, args.resume)
        return

    if args.summarize_only:
        s = summarize_robustness(args.out_dir)
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return

    entry = get_scan_entry(args.manifest)
    import_existing_runs(entry, args.exp_dir, args.ms_dir, args.out_dir)

    script = Path(__file__).resolve()
    # Strictly sequential: E2 first, M0 second
    for sys_name, py_exec in (("e2", OPTZ_PYTHON), ("m0", ORG_PYTHON)):
        print(f"\n=== STEP 2: RUNNING {sys_name.upper()} RUNS 5..9 ON {TARGET_SCAN} ===", flush=True)
        cmd = [
            str(py_exec), "-B", "-u", str(script),
            "--_worker", sys_name,
            "--_runs", "5", "6", "7", "8", "9",
            "--manifest", str(args.manifest.resolve()),
            "--exp-dir", str(args.exp_dir.resolve()),
            "--out-dir", str(args.out_dir.resolve()),
        ]
        if args.resume:
            cmd.append("--resume")
        subprocess.run(cmd, check=True)

    print("\n=== STEP 3: COMPUTING 45-PAIR ROBUSTNESS & EXPORTING SUMMARY ===", flush=True)
    summary = summarize_robustness(args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
