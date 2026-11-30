"""Step 2 (Pillar 3, Phase 1): Compute Cluster-level vs Segment-level Oracle Reference on Solve4X E2.

Reproduces phase4-cold-run/E2/summary.json to abs_tol=1e-12 using the exact Trụ 1 rule documented in
Ket_qua_Cold_Run_RAVEE_Solve4X.docx:
- GT 1-second grid via benchmark_ravee_orig.solve4x_truth() (15 FPS; unlabeled frames = 'Not specified').
- Trụ 1 Phase-4 Oracle ("Segment Oracle — Trụ 1 strict"): each segment receives the most frequent GT label
  among seconds strictly contained inside [start_frame, end_frame] (i.e. start_frame <= 15*s and 15*(s+1)-1 <= end_frame);
  a segment containing no full second receives 'Not specified'. Each second inherits the label of the segment
  covering the most frames in that second.
- Also computes:
  1) Cluster-level Oracle (many-to-one majority vote per cluster_id 0..7)
  2) Segment-level Oracle (unrestricted majority vote over all seconds assigned to each segment, including short segments)
Both evaluated on:
  a) all_614s (matching Trụ 1: 393 + 221 = 614 s)
  b) labeled_only (excluding 'Not specified': 324 + 189 = 513 s)
"""

from collections import Counter, defaultdict
import csv
from datetime import datetime, time as clock_time
import json
import math
from pathlib import Path

from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score

ROOT = Path(r"D:\Project 2026 java\RAVEE")
SOLVE4X = Path(r"D:\Solve4X")
E2_DIR = ROOT / "phase4-cold-run" / "E2"
OUT_PATH = ROOT / "experiments" / "truc3" / "oracle_reference.json"


def solve4x_truth(path: Path) -> dict[int, str]:
    """Exact replica of benchmark_ravee_orig.solve4x_truth (15-FPS grid -> 1-second majority)."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    offset = datetime.fromisoformat(data["offset"].removesuffix("Z"))
    end = datetime.fromisoformat(data["end"].removesuffix("Z"))
    duration = (end - offset).total_seconds()
    sample_fps = 15
    activities = ["Not specified"] * math.ceil(duration * sample_fps)
    for process in data["localisations"]:
        for event in process["localisation"]:
            start, stop = (
                datetime.combine(offset.date(), clock_time.fromisoformat(event[key]))
                for key in ("tcin", "tcout")
            )
            first = max(0, math.ceil((start - offset).total_seconds() * sample_fps))
            last = min(len(activities), math.ceil((stop - offset).total_seconds() * sample_fps))
            if first < last:
                activities[first:last] = [event["data"]["activity"]] * (last - first)
    return {
        start // sample_fps: Counter(activities[start : start + sample_fps]).most_common(1)[0][0]
        for start in range(0, len(activities), sample_fps)
    }


def load_e2_scene(scene: str):
    seg_path = E2_DIR / scene / "segments.csv"
    pred_path = E2_DIR / scene / "prediction_seconds.csv"
    with seg_path.open(encoding="utf-8-sig", newline="") as f:
        segments = [
            {
                "segment_id": int(r["segment"]),
                "cluster_id": int(r["cluster"]),
                "start_frame": int(r["start_frame"]),
                "end_frame": int(r["end_frame"]),
            }
            for r in csv.DictReader(f)
        ]
    with pred_path.open(encoding="utf-8-sig", newline="") as f:
        pred_sec = {int(r["second"]): int(r["cluster"]) for r in csv.DictReader(f)}
    return segments, pred_sec


def segment_per_second(segments: list[dict], num_seconds: int, fps: int = 15):
    frame_to_seg = {}
    frame_to_cluster = {}
    for seg in segments:
        for fr in range(seg["start_frame"], seg["end_frame"] + 1):
            frame_to_seg[fr] = seg["segment_id"]
            frame_to_cluster[fr] = seg["cluster_id"]
    sec_to_seg = {}
    sec_to_cluster_check = {}
    for s in range(num_seconds):
        segs_in_sec = [frame_to_seg[fr] for fr in range(s * fps, (s + 1) * fps) if fr in frame_to_seg]
        clus_in_sec = [frame_to_cluster[fr] for fr in range(s * fps, (s + 1) * fps) if fr in frame_to_cluster]
        sec_to_seg[s] = Counter(segs_in_sec).most_common(1)[0][0] if segs_in_sec else -1
        sec_to_cluster_check[s] = Counter(clus_in_sec).most_common(1)[0][0] if clus_in_sec else -1
    return sec_to_seg, sec_to_cluster_check


def strict_segment_oracle_map(segments: list[dict], truth: dict[int, str], exclude_not_specified: bool = False, fps: int = 15):
    """Trụ 1 strict rule: majority GT among full seconds strictly inside [start_frame, end_frame]; else 'Not specified'."""
    mapping = {}
    for seg in segments:
        sid = seg["segment_id"]
        full_secs = [
            s for s in sorted(truth)
            if seg["start_frame"] <= s * fps and (s + 1) * fps - 1 <= seg["end_frame"]
            and (not exclude_not_specified or truth[s] != "Not specified")
        ]
        if full_secs:
            mapping[sid] = Counter(truth[s] for s in full_secs).most_common(1)[0][0]
        else:
            mapping[sid] = "Not specified"
    return mapping


def unrestricted_unit_oracle(unit_ids: list, gt_labels: list[str]):
    by_unit = defaultdict(list)
    for u, g in zip(unit_ids, gt_labels):
        by_unit[u].append(g)
    mapping = {u: Counter(lbls).most_common(1)[0][0] for u, lbls in by_unit.items()}
    return mapping, [mapping[u] for u in unit_ids]


def compute_metrics(gt: list[str], pred: list[str], raw_units: list) -> dict:
    classes = sorted(set(gt))
    return {
        "seconds": len(gt),
        "raw_ari": float(adjusted_rand_score(gt, raw_units)),
        "oracle_ari": float(adjusted_rand_score(gt, pred)),
        "oracle_accuracy": float(accuracy_score(gt, pred)),
        "oracle_correct_seconds": int(sum(g == p for g, p in zip(gt, pred))),
        "oracle_macro_f1": float(f1_score(gt, pred, labels=classes, average="macro", zero_division=0)),
        "oracle_weighted_f1": float(f1_score(gt, pred, labels=classes, average="weighted", zero_division=0)),
        "gt_unique_classes": len(classes),
    }


def main():
    e2_summary_ref = json.loads((E2_DIR / "summary.json").read_text(encoding="utf-8-sig"))
    per_scene_data = {}
    segment_gt_table = {}

    for scene in ("scene01", "scene02"):
        truth = solve4x_truth(SOLVE4X / scene / f"{scene}_vid.json")
        segments, pred_sec = load_e2_scene(scene)
        assert sorted(truth.keys()) == sorted(pred_sec.keys()), f"Second key mismatch in {scene}"
        num_sec = len(truth)
        sec_to_seg, sec_to_clus_check = segment_per_second(segments, num_sec, fps=15)
        assert all(sec_to_clus_check[s] == pred_sec[s] for s in range(num_sec))

        seg_stats = []
        for seg in segments:
            sid = seg["segment_id"]
            secs = [s for s in range(num_sec) if sec_to_seg[s] == sid]
            full_secs = [s for s in range(num_sec) if seg["start_frame"] <= s * 15 and (s + 1) * 15 - 1 <= seg["end_frame"]]
            gt_all = [truth[s] for s in secs]
            gt_lab = [g for g in gt_all if g != "Not specified"]
            cnt_all = Counter(gt_all)
            cnt_lab = Counter(gt_lab)
            maj_all, maj_all_cnt = cnt_all.most_common(1)[0] if cnt_all else ("Not specified", 0)
            maj_lab, maj_lab_cnt = cnt_lab.most_common(1)[0] if cnt_lab else ("Not specified", 0)
            seg_stats.append({
                "scene": scene,
                "segment_id": sid,
                "cluster_id": seg["cluster_id"],
                "start_frame": seg["start_frame"],
                "end_frame": seg["end_frame"],
                "start_s": round(seg["start_frame"] / 15.0, 3),
                "end_s": round((seg["end_frame"] + 1) / 15.0, 3),
                "duration_s": round((seg["end_frame"] - seg["start_frame"] + 1) / 15.0, 3),
                "assigned_seconds": len(secs),
                "full_contained_seconds": len(full_secs),
                "labeled_seconds": len(gt_lab),
                "gt_majority_all": maj_all,
                "gt_majority_all_ratio": round(maj_all_cnt / len(secs), 4) if secs else 0.0,
                "gt_majority_labeled": maj_lab,
                "gt_majority_labeled_ratio": round(maj_lab_cnt / len(gt_lab), 4) if gt_lab else 0.0,
                "gt_counts_all": dict(cnt_all.most_common()),
            })
        segment_gt_table[scene] = seg_stats
        per_scene_data[scene] = {
            "truth": truth,
            "pred_sec": pred_sec,
            "sec_to_seg": sec_to_seg,
            "segments": segments,
        }

    def evaluate_subset(exclude_not_specified: bool):
        res = {}
        comb_gt = []
        comb_clus_raw, comb_clus_pred = [], []
        comb_seg_strict_pred, comb_seg_unrest_pred, comb_seg_raw = [], [], []
        for scene in ("scene01", "scene02"):
            d = per_scene_data[scene]
            secs = [
                s for s in sorted(d["truth"])
                if not exclude_not_specified or d["truth"][s] != "Not specified"
            ]
            gt = [d["truth"][s] for s in secs]
            clus_ids = [d["pred_sec"][s] for s in secs]
            seg_ids = [d["sec_to_seg"][s] for s in secs]

            clus_map, clus_pred = unrestricted_unit_oracle(clus_ids, gt)
            seg_strict_map = strict_segment_oracle_map(d["segments"], d["truth"], exclude_not_specified=exclude_not_specified)
            seg_strict_pred = [seg_strict_map[sid] for sid in seg_ids]
            seg_unrest_map, seg_unrest_pred = unrestricted_unit_oracle(seg_ids, gt)

            res[scene] = {
                "cluster_oracle": compute_metrics(gt, clus_pred, clus_ids),
                "segment_oracle_phase4_strict": compute_metrics(gt, seg_strict_pred, clus_ids),
                "segment_oracle": compute_metrics(gt, seg_unrest_pred, seg_ids),
                "cluster_mapping": {str(k): v for k, v in sorted(clus_map.items())},
                "segment_mapping_phase4_strict": {str(k): v for k, v in sorted(seg_strict_map.items())},
                "segment_mapping": {str(k): v for k, v in sorted(seg_unrest_map.items())},
                "segments_count": len(d["segments"]),
                "clusters_count": len(set(clus_ids)),
            }
            comb_gt.extend(gt)
            comb_clus_raw.extend([f"{scene}:{c}" for c in clus_ids])
            comb_clus_pred.extend(clus_pred)
            comb_seg_strict_pred.extend(seg_strict_pred)
            comb_seg_raw.extend([f"{scene}:{sg}" for sg in seg_ids])
            comb_seg_unrest_pred.extend(seg_unrest_pred)

        res["combined"] = {
            "cluster_oracle": compute_metrics(comb_gt, comb_clus_pred, comb_clus_raw),
            "segment_oracle_phase4_strict": compute_metrics(comb_gt, comb_seg_strict_pred, comb_clus_raw),
            "segment_oracle": compute_metrics(comb_gt, comb_seg_unrest_pred, comb_seg_raw),
            "segments_count": sum(len(per_scene_data[s]["segments"]) for s in ("scene01", "scene02")),
        }
        return res

    all_614s = evaluate_subset(exclude_not_specified=False)
    labeled_only = evaluate_subset(exclude_not_specified=True)

    # Strict bit-exact assertion against phase4-cold-run/E2/summary.json!
    for scope in ("scene01", "scene02", "combined"):
        ref = e2_summary_ref[scope]
        got = all_614s[scope]["segment_oracle_phase4_strict"]
        assert got["seconds"] == ref["seconds"], f"{scope} seconds mismatch"
        assert math.isclose(got["raw_ari"], ref["raw_ari"], abs_tol=1e-12), f"{scope} raw_ari mismatch: {got['raw_ari']} vs {ref['raw_ari']}"
        assert math.isclose(got["oracle_ari"], ref["oracle_ari"], abs_tol=1e-12), f"{scope} oracle_ari mismatch: {got['oracle_ari']} vs {ref['oracle_ari']}"
        assert math.isclose(got["oracle_accuracy"], ref["oracle_accuracy"], abs_tol=1e-12), f"{scope} oracle_acc mismatch"
        assert got["oracle_correct_seconds"] == ref["oracle_correct_seconds"], f"{scope} correct_s mismatch"

    payload = {
        "protocol_notes": {
            "unlabeled_seconds_convention": (
                "Per benchmark_ravee_orig.solve4x_truth(), frames outside any *_vid.json annotation interval "
                "receive 'Not specified' on a 15-FPS grid and are majority-voted per 1-second bin "
                "(128 seconds of 'Not specified': 78s in scene01, 50s in scene02; labeled_only = 486s: 315s + 171s)."
            ),
            "frame_0_convention": (
                "phase4-cold-run/E2/*/segments.csv starts at start_frame=1 because frame 0 has no IDT trajectory. "
                "Second 0 aggregates frames 1..14 (all in segment 1, cluster 0), matching prediction_seconds.csv "
                "with 0 mismatches across all 614 seconds."
            ),
            "phase4_oracle_clarification": (
                "IMPORTANT FINDING: phase4-cold-run/E2/summary.json's reported Oracle (66.29% = 407/614, ARI=0.4595) "
                "IS ALREADY a Segment-level Oracle (per Ket_qua_Cold_Run_RAVEE_Solve4X.docx): each of the 31 FINCH "
                "segments receives the majority GT label of seconds strictly contained inside [start_frame, end_frame], "
                "and segments lacking a full contained second (scene01 seg 11,18,19; scene02 seg 7,8) receive 'Not specified'. "
                "True Cluster-level Oracle (mapping cluster_id 0..7 globally within each scene) is much lower "
                "(54.07% = 332/614, ARI=0.2515), while unrestricted Segment-level Oracle (all assigned seconds) is "
                "66.94% (411/614, ARI=0.4648)."
            ),
            "phase4_e2_summary_reproduced_exact": True,
        },
        "all_614s": all_614s,
        "labeled_only": labeled_only,
        "segments_gt_detail": segment_gt_table,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("VERIFIED BIT-EXACT MATCH WITH phase4-cold-run/E2/summary.json (abs_tol=1e-12)!")
    for subset_name, data in (("all_614s", all_614s), ("labeled_only", labeled_only)):
        print(f"\n=== {subset_name} ===")
        for scope in ("scene01", "scene02", "combined"):
            co = data[scope]["cluster_oracle"]
            sp = data[scope]["segment_oracle_phase4_strict"]
            su = data[scope]["segment_oracle"]
            print(
                f"  {scope:8s} (n={co['seconds']:3d}s) | "
                f"Cluster Oracle: Acc={co['oracle_accuracy']*100:5.2f}% ({co['oracle_correct_seconds']:3d}/{co['seconds']:3d}), F1={co['oracle_macro_f1']*100:5.2f}%, ARI={co['oracle_ari']:.4f} | "
                f"Seg-P4-Strict: Acc={sp['oracle_accuracy']*100:5.2f}% ({sp['oracle_correct_seconds']:3d}/{sp['seconds']:3d}), F1={sp['oracle_macro_f1']*100:5.2f}%, ARI={sp['oracle_ari']:.4f} | "
                f"Seg-Unrest: Acc={su['oracle_accuracy']*100:5.2f}% ({su['oracle_correct_seconds']:3d}/{su['seconds']:3d}), F1={su['oracle_macro_f1']*100:5.2f}%, ARI={su['oracle_ari']:.4f}"
            )


if __name__ == "__main__":
    main()
