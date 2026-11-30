"""Phase 3 (Pillar 3): Lock manual Open-vocab scores for 24 GT-activity segments and compute summary metrics."""

import csv
from datetime import datetime
import json
import math
from pathlib import Path

ROOT = Path(r"D:\Project 2026 java\RAVEE")
RESULTS_DIR = ROOT / "experiments" / "truc3" / "results"
CSV_PATH = RESULTS_DIR / "open_vocab_scoring_31segments.csv"
SUMMARY_PATH = RESULTS_DIR / "open_vocab_summary.json"

# Locked scores for the 24 segments with gt_majority_label != "Not specified"
# Format: (scene, segment_id): (score_b0, score_o1_top1, score_o1_top3)
LOCKED_SCORES = {
    ("scene01", 1): (0.0, 0.0, 0.0),
    ("scene01", 2): (0.5, 1.0, 1.0),
    ("scene01", 3): (0.5, 0.5, 0.5),
    ("scene01", 4): (0.0, 0.0, 0.0),
    ("scene01", 5): (0.5, 0.5, 0.5),
    ("scene01", 7): (0.0, 0.0, 1.0),
    ("scene01", 8): (0.0, 1.0, 1.0),
    ("scene01", 9): (0.0, 0.5, 0.5),
    ("scene01", 10): (0.5, 1.0, 1.0),
    ("scene01", 11): (0.5, 0.0, 0.5),
    ("scene01", 12): (1.0, 0.5, 0.5),
    ("scene01", 13): (0.5, 0.0, 0.0),
    ("scene01", 14): (0.5, 0.5, 0.5),
    ("scene01", 15): (0.0, 0.0, 0.0),
    ("scene01", 17): (0.0, 1.0, 1.0),
    ("scene01", 18): (1.0, 0.5, 0.5),
    ("scene01", 19): (0.0, 0.5, 0.5),
    ("scene02", 1): (0.5, 1.0, 1.0),
    ("scene02", 2): (0.0, 0.5, 0.5),
    ("scene02", 4): (0.5, 0.5, 0.5),
    ("scene02", 5): (0.0, 0.0, 0.0),
    ("scene02", 6): (0.0, 0.0, 0.0),
    ("scene02", 8): (0.5, 0.0, 0.0),
    ("scene02", 10): (0.5, 0.5, 0.5),
}

NOT_SPECIFIED_EXPECTED = {
    ("scene01", 6), ("scene01", 16), ("scene01", 20),
    ("scene02", 3), ("scene02", 7), ("scene02", 9), ("scene02", 11),
}


def fmt_score(val: float) -> str:
    return "1" if val == 1.0 else ("0" if val == 0.0 else "0.5")


def compute_group_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    total_dur = sum(float(r["duration_s"]) for r in rows)
    out = {"segments": n, "total_duration_s": round(total_dur, 3)}
    for key, col in (("b0_batch", "score_b0"), ("o1_top1", "score_o1_top1"), ("o1_top3", "score_o1_top3")):
        scores = [float(r[col]) for r in rows]
        durs = [float(r["duration_s"]) for r in rows]
        strict_cnt = sum(1 for s in scores if s == 1.0)
        useful_cnt = sum(1 for s in scores if s >= 0.5)
        score_sum = sum(scores)
        w_strict = sum(d for s, d in zip(scores, durs) if s == 1.0)
        w_useful = sum(d for s, d in zip(scores, durs) if s >= 0.5)
        w_score = sum(s * d for s, d in zip(scores, durs))
        out[key] = {
            "unweighted": {
                "strict_hit_count": strict_cnt,
                "strict_hit_pct": round(100.0 * strict_cnt / n, 2),
                "useful_hit_count": useful_cnt,
                "useful_hit_pct": round(100.0 * useful_cnt / n, 2),
                "semantic_score_sum": round(score_sum, 2),
                "semantic_score_pct": round(100.0 * score_sum / n, 2),
            },
            "duration_weighted": {
                "strict_hit_s": round(w_strict, 3),
                "strict_hit_pct": round(100.0 * w_strict / total_dur, 2),
                "useful_hit_s": round(w_useful, 3),
                "useful_hit_pct": round(100.0 * w_useful / total_dur, 2),
                "semantic_score_s": round(w_score, 3),
                "semantic_score_pct": round(100.0 * w_score / total_dur, 2),
            },
        }
    return out


def main():
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    assert len(rows) == 31, f"Expected 31 rows, got {len(rows)}"

    scored_rows = []
    skipped_keys = set()
    for r in rows:
        key = (r["scene"], int(r["segment_id"]))
        if r["gt_majority_label"] == "Not specified":
            assert key in NOT_SPECIFIED_EXPECTED, f"Unexpected Not specified key: {key}"
            r["score_b0"] = ""
            r["score_o1_top1"] = ""
            r["score_o1_top3"] = ""
            skipped_keys.add(key)
        else:
            assert key in LOCKED_SCORES, f"Missing locked score for {key}"
            sb0, st1, st3 = LOCKED_SCORES[key]
            r["score_b0"] = fmt_score(sb0)
            r["score_o1_top1"] = fmt_score(st1)
            r["score_o1_top3"] = fmt_score(st3)
            scored_rows.append(r)

    assert len(scored_rows) == 24 and skipped_keys == NOT_SPECIFIED_EXPECTED

    # Write updated CSV
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    s1_rows = [r for r in scored_rows if r["scene"] == "scene01"]
    s2_rows = [r for r in scored_rows if r["scene"] == "scene02"]

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": {
            "scoring_scale": {"0": "Incorrect / unrelated", "0.5": "Partially useful / action-level proxy for HITL", "1": "Direct semantic match to GT workflow activity"},
            "evaluated_segments": 24,
            "excluded_not_specified_segments": sorted([f"{sc}:seg{sid}" for sc, sid in NOT_SPECIFIED_EXPECTED]),
        },
        "scene01": compute_group_metrics(s1_rows),
        "scene02": compute_group_metrics(s2_rows),
        "combined": compute_group_metrics(scored_rows),
    }

    # Exact verification assertions requested by user
    comb = summary["combined"]
    assert math.isclose(comb["b0_batch"]["unweighted"]["semantic_score_pct"], 31.25, abs_tol=1e-9)
    assert math.isclose(comb["b0_batch"]["unweighted"]["semantic_score_sum"], 7.5, abs_tol=1e-9)
    assert math.isclose(comb["o1_top1"]["unweighted"]["semantic_score_pct"], 41.67, abs_tol=1e-9)
    assert math.isclose(comb["o1_top1"]["unweighted"]["semantic_score_sum"], 10.0, abs_tol=1e-9)
    assert math.isclose(comb["o1_top3"]["unweighted"]["semantic_score_pct"], 47.92, abs_tol=1e-9)
    assert math.isclose(comb["o1_top3"]["unweighted"]["semantic_score_sum"], 11.5, abs_tol=1e-9)

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("OPEN-VOCAB SCORES LOCKED AND VERIFIED EXACTLY!")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
