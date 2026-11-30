"""Phase 2B (Pillar 3): Run Closed-Set Batch Experiments (O2-Closed-Scene & O2-Closed-Global) on TwelveLabs Pegasus 1.6.

Strictly 4 Analyze requests total (2 uploads reused via api_key_namespace cache):
  1) O2-Closed-Scene  / scene01 (8 labels, process_context='Asset disbursement to clients')
  2) O2-Closed-Scene  / scene02 (8 labels, process_context='New asset inventory')
  3) O2-Closed-Global / scene01 (14 labels, process_context=None)
  4) O2-Closed-Global / scene02 (14 labels, process_context=None)

Saves checkpoint after each request; stops immediately on HTTP 422 / provider_quota.
Outputs:
  - experiments/truc3/runs/o2_closed_set_raw.json
  - experiments/truc3/results/o2_closed_set_summary.json
  - experiments/truc3/results/o2_closed_set_31segments.csv
"""

from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

os.environ["RAVEE_LABEL_PROVIDER"] = "twelvelabs"
os.environ["TWELVELABS_MODEL"] = "pegasus1.6"

ROOT = Path(r"D:\Project 2026 java\RAVEE")
OPTZ = ROOT / "RAVEE_optz"
TRUC3 = ROOT / "experiments" / "truc3"
SOLVE4X = Path(r"D:\Solve4X")
VIDEOS_DIR = TRUC3 / "videos"
E2_DIR = ROOT / "phase4-cold-run" / "E2"
CACHE_DIR = TRUC3 / "runs" / "o2_cache"
RAW_OUT = TRUC3 / "runs" / "o2_closed_set_raw.json"
SUMMARY_OUT = TRUC3 / "results" / "o2_closed_set_summary.json"
REVIEW_CSV = TRUC3 / "results" / "o2_closed_set_31segments.csv"
ORACLE_REF_PATH = TRUC3 / "oracle_reference.json"

sys.path.insert(0, str(OPTZ))
sys.path.insert(0, str(OPTZ / "toolbox"))
sys.path.insert(0, str(TRUC3))

import batch_label_suggester
from compute_oracle_reference import load_e2_scene, segment_per_second, solve4x_truth
from gemini_runtime import configuration, redact_text
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score
import twelvelabs_provider

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Non-invasive in-memory instrumentation of twelvelabs_provider
# ---------------------------------------------------------------------------
_CURRENT_TRACE = None
_ORIG_CREATE_CLIENT = twelvelabs_provider.create_client
_ORIG_CACHED_ANALYSIS = twelvelabs_provider.TwelveLabsAdapter.cached_analysis


def _safe_rate_headers(headers) -> dict:
    out = {}
    for k, v in (headers or {}).items():
        kl = k.lower()
        if any(p in kl for p in ("ratelimit", "rate-limit", "retry-after", "x-request-id", "x-usage")):
            out[kl] = redact_text(str(v), 120)
    return out


def _instrumented_create_client(credential):
    client = _ORIG_CREATE_CLIENT(credential)
    try:
        httpx_cli = client._client_wrapper.httpx_client.httpx_client
        orig_hooks = list(httpx_cli.event_hooks.get("response", []))

        def _on_response(response):
            if _CURRENT_TRACE is not None:
                rh = _safe_rate_headers(response.headers)
                if rh:
                    _CURRENT_TRACE["rate_limit_headers"].append({
                        "status": response.status_code,
                        "headers": rh,
                    })

        httpx_cli.event_hooks["response"] = orig_hooks + [_on_response]
    except Exception:
        pass

    orig_create = client.assets.create

    def wrapped_create(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            res = orig_create(*args, **kwargs)
            dt = time.perf_counter() - t0
            if _CURRENT_TRACE is not None:
                _CURRENT_TRACE["upload_called"] = True
                _CURRENT_TRACE["upload_s"] += dt
                _CURRENT_TRACE["asset_id"] = getattr(res, "id", None)
                _CURRENT_TRACE["asset_initial_status"] = getattr(res, "status", None)
            return res
        except Exception as err:
            dt = time.perf_counter() - t0
            if _CURRENT_TRACE is not None:
                _CURRENT_TRACE["upload_called"] = True
                _CURRENT_TRACE["upload_s"] += dt
                _CURRENT_TRACE["upload_error"] = redact_text(f"{type(err).__name__}: {err}", 300)
            raise

    client.assets.create = wrapped_create

    orig_retrieve = client.assets.retrieve

    def wrapped_retrieve(*args, **kwargs):
        t0 = time.perf_counter()
        res = orig_retrieve(*args, **kwargs)
        dt = time.perf_counter() - t0
        if _CURRENT_TRACE is not None:
            _CURRENT_TRACE["retrieve_calls"] += 1
            _CURRENT_TRACE["retrieve_s"] += dt
            _CURRENT_TRACE["asset_id"] = getattr(res, "id", _CURRENT_TRACE.get("asset_id"))
        return res

    client.assets.retrieve = wrapped_retrieve

    orig_analyze = client.analyze

    def wrapped_analyze(*args, **kwargs):
        t0 = time.perf_counter()
        rec = {
            "model_name": kwargs.get("model_name"),
            "start_time": kwargs.get("start_time"),
            "end_time": kwargs.get("end_time"),
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens"),
        }
        try:
            res = orig_analyze(*args, **kwargs)
            rec["latency_s"] = round(time.perf_counter() - t0, 4)
            rec["response_id"] = getattr(res, "id", None)
            rec["finish_reason"] = getattr(res, "finish_reason", None)
            rec["error"] = redact_text(getattr(res, "error", None), 300) if getattr(res, "error", None) else None
            usage = getattr(res, "usage", None)
            rec["usage"] = (
                {"input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None)}
                if usage is not None else None
            )
            raw_text = getattr(res, "data", None)
            rec["raw_data"] = raw_text
            try:
                rec["raw_json"] = json.loads(raw_text) if isinstance(raw_text, str) else None
            except Exception:
                rec["raw_json"] = None
            rec["ok"] = True
            if _CURRENT_TRACE is not None:
                _CURRENT_TRACE["analyze_attempts"].append(rec)
            return res
        except Exception as err:
            rec["latency_s"] = round(time.perf_counter() - t0, 4)
            rec["ok"] = False
            rec["status_code"] = getattr(err, "status_code", None)
            rec["body"] = getattr(err, "body", None)
            rec["exception"] = redact_text(f"{type(err).__name__}: {err}", 300)
            if _CURRENT_TRACE is not None:
                _CURRENT_TRACE["analyze_attempts"].append(rec)
            raise

    client.analyze = wrapped_analyze
    return client


def _instrumented_cached_analysis(self, stage, video_path, prompt, schema, generation, validate, *, window=None, inputs=None):
    identity = twelvelabs_provider.video_identity(video_path)
    key = twelvelabs_provider._digest({
        "version": 1, "provider": self.provider, "model": self.model,
        "video": identity, "prompt": prompt, "schema": schema, "generation": generation,
        "window": window, "inputs": inputs, "media": "full-video-asset-v1",
    })
    cache_path = self.root / stage / (key + ".json")
    if _CURRENT_TRACE is not None:
        _CURRENT_TRACE["stage"] = stage
        _CURRENT_TRACE["cache_file"] = str(cache_path)
    result = _ORIG_CACHED_ANALYSIS(self, stage, video_path, prompt, schema, generation, validate, window=window, inputs=inputs)
    if _CURRENT_TRACE is not None:
        _CURRENT_TRACE["result_cache_hit"] = bool(self.stats.get("cache_hit", False))
        if cache_path.is_file():
            try:
                entry = json.loads(cache_path.read_text(encoding="utf-8"))
                _CURRENT_TRACE["cached_raw_json"] = entry.get("response")
            except Exception:
                pass
    return result


twelvelabs_provider.create_client = _instrumented_create_client
twelvelabs_provider.TwelveLabsAdapter.cached_analysis = _instrumented_cached_analysis


def new_trace(video_duration_s: float) -> dict:
    return {
        "video_duration_s": round(video_duration_s, 3),
        "upload_called": False,
        "upload_s": 0.0,
        "upload_error": None,
        "retrieve_calls": 0,
        "retrieve_s": 0.0,
        "asset_id": None,
        "asset_initial_status": None,
        "result_cache_hit": False,
        "analyze_attempts": [],
        "rate_limit_headers": [],
        "progress_messages": [],
        "cached_raw_json": None,
    }


def extract_gt_taxonomies():
    scene_labels = {}
    for sc in ("scene01", "scene02"):
        data = json.loads((SOLVE4X / sc / f"{sc}_vid.json").read_text(encoding="utf-8-sig"))
        acts = sorted({ev["data"]["activity"] for proc in data["localisations"] for ev in proc["localisation"]})
        scene_labels[sc] = acts
    global_acts = sorted(set(scene_labels["scene01"]) | set(scene_labels["scene02"]))
    return (
        {sc: scene_labels[sc] + ["Not specified"] for sc in ("scene01", "scene02")},
        global_acts + ["Not specified"],
        scene_labels,
    )


def save_checkpoint(data: dict):
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = RAW_OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, RAW_OUT)


def eval_predictions(mode_labels: dict[str, dict[str, str]], scene_gt_only: dict[str, list[str]], oracle_ref: dict) -> dict:
    """Evaluate 1-second predictions identically to compute_oracle_reference.py."""
    per_scene_truth = {}
    per_scene_sec_to_seg = {}
    per_scene_pred_sec = {}
    for sc in ("scene01", "scene02"):
        truth = solve4x_truth(SOLVE4X / sc / f"{sc}_vid.json")
        segs, _ = load_e2_scene(sc)
        sec_to_seg, _ = segment_per_second(segs, len(truth), fps=15)
        per_scene_truth[sc] = truth
        per_scene_sec_to_seg[sc] = sec_to_seg
        per_scene_pred_sec[sc] = {s: mode_labels[sc][str(sec_to_seg[s])] for s in sorted(truth)}

    def subset_eval(exclude_not_specified: bool):
        out = {}
        comb_gt, comb_pred = [], []
        for sc in ("scene01", "scene02"):
            truth = per_scene_truth[sc]
            preds = per_scene_pred_sec[sc]
            secs = [s for s in sorted(truth) if not exclude_not_specified or truth[s] != "Not specified"]
            gt = [truth[s] for s in secs]
            pr = [preds[s] for s in secs]
            classes = sorted(set(gt))
            acc = float(accuracy_score(gt, pr))
            f1 = float(f1_score(gt, pr, labels=classes, average="macro", zero_division=0))
            wf1 = float(f1_score(gt, pr, labels=classes, average="weighted", zero_division=0))
            ari = float(adjusted_rand_score(gt, pr))
            correct = int(sum(g == p for g, p in zip(gt, pr)))
            ref_block = oracle_ref["labeled_only" if exclude_not_specified else "all_614s"][sc]
            out[sc] = {
                "seconds": len(gt),
                "accuracy": acc,
                "correct_seconds": correct,
                "macro_f1": f1,
                "weighted_f1": wf1,
                "ari": ari,
                "gap_vs_seg_oracle_p4_strict_pp": round((acc - ref_block["segment_oracle_phase4_strict"]["oracle_accuracy"]) * 100.0, 2),
                "gap_vs_seg_oracle_unrest_pp": round((acc - ref_block["segment_oracle"]["oracle_accuracy"]) * 100.0, 2),
                "delta_vs_cluster_oracle_pp": round((acc - ref_block["cluster_oracle"]["oracle_accuracy"]) * 100.0, 2),
            }
            comb_gt.extend(gt)
            comb_pred.extend(pr)

        classes = sorted(set(comb_gt))
        acc = float(accuracy_score(comb_gt, comb_pred))
        f1 = float(f1_score(comb_gt, comb_pred, labels=classes, average="macro", zero_division=0))
        wf1 = float(f1_score(comb_gt, comb_pred, labels=classes, average="weighted", zero_division=0))
        ari = float(adjusted_rand_score(comb_gt, comb_pred))
        correct = int(sum(g == p for g, p in zip(comb_gt, comb_pred)))
        ref_block = oracle_ref["labeled_only" if exclude_not_specified else "all_614s"]["combined"]
        out["combined"] = {
            "seconds": len(comb_gt),
            "accuracy": acc,
            "correct_seconds": correct,
            "macro_f1": f1,
            "weighted_f1": wf1,
            "ari": ari,
            "gap_vs_seg_oracle_p4_strict_pp": round((acc - ref_block["segment_oracle_phase4_strict"]["oracle_accuracy"]) * 100.0, 2),
            "gap_vs_seg_oracle_unrest_pp": round((acc - ref_block["segment_oracle"]["oracle_accuracy"]) * 100.0, 2),
            "delta_vs_cluster_oracle_pp": round((acc - ref_block["cluster_oracle"]["oracle_accuracy"]) * 100.0, 2),
        }
        return out

    # Segment-level stats (31 segments) & cross-process confusion
    seg_matches = 0
    not_spec_assigned = 0
    cross_process_segments = 0
    cross_process_seconds = 0
    cross_process_examples = []
    confusions_all = Counter()
    confusions_labeled = Counter()

    for sc in ("scene01", "scene02"):
        valid_scene_set = set(scene_gt_only[sc]) | {"Not specified"}
        for seg_gt in oracle_ref["segments_gt_detail"][sc]:
            sid_key = str(seg_gt["segment_id"])
            pred_lbl = mode_labels[sc][sid_key]
            if pred_lbl == seg_gt["gt_majority_all"]:
                seg_matches += 1
            if pred_lbl == "Not specified":
                not_spec_assigned += 1
            if pred_lbl not in valid_scene_set:
                cross_process_segments += 1
                cross_process_examples.append({
                    "scene": sc, "segment_id": seg_gt["segment_id"],
                    "gt_majority": seg_gt["gt_majority_all"], "predicted": pred_lbl,
                    "assigned_seconds": seg_gt["assigned_seconds"],
                })
        for s, gt_lbl in per_scene_truth[sc].items():
            pr_lbl = per_scene_pred_sec[sc][s]
            if pr_lbl not in valid_scene_set:
                cross_process_seconds += 1
            if gt_lbl != pr_lbl:
                confusions_all[(sc, gt_lbl, pr_lbl)] += 1
                if gt_lbl != "Not specified":
                    confusions_labeled[(sc, gt_lbl, pr_lbl)] += 1

    # Aggregate confusions across scenes too
    conf_pooled_all = Counter()
    conf_pooled_lab = Counter()
    for (sc, g, p), c in confusions_all.items():
        conf_pooled_all[(g, p)] += c
    for (sc, g, p), c in confusions_labeled.items():
        conf_pooled_lab[(g, p)] += c

    return {
        "all_614s": subset_eval(exclude_not_specified=False),
        "labeled_only": subset_eval(exclude_not_specified=True),
        "segment_level": {
            "total_segments": 31,
            "exact_majority_matches": seg_matches,
            "exact_majority_match_pct": round(100.0 * seg_matches / 31.0, 2),
            "not_specified_assigned_segments": not_spec_assigned,
            "cross_process_segments": cross_process_segments,
            "cross_process_segments_pct": round(100.0 * cross_process_segments / 31.0, 2),
            "cross_process_seconds": cross_process_seconds,
            "cross_process_seconds_pct": round(100.0 * cross_process_seconds / 614.0, 2),
            "cross_process_examples": cross_process_examples,
        },
        "top_confusions_all_614s": [
            {"gt": g, "pred": p, "seconds": c}
            for (g, p), c in conf_pooled_all.most_common(12)
        ],
        "top_confusions_labeled_486s": [
            {"gt": g, "pred": p, "seconds": c}
            for (g, p), c in conf_pooled_lab.most_common(12)
        ],
    }


def main():
    global _CURRENT_TRACE
    key = configuration().get("TWELVELABS_API_KEY")
    if not key:
        raise RuntimeError("Missing TWELVELABS_API_KEY in RAVEE_optz/.env")
    key_ns = twelvelabs_provider.api_key_namespace(key)
    print(f"=== TWELVELABS api_key_namespace (12 chars): {key_ns} ===", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)

    scene_taxonomies, global_taxonomy, scene_gt_only = extract_gt_taxonomies()
    video_paths = {sc: VIDEOS_DIR / f"{sc}_cam2_15fps.mp4" for sc in ("scene01", "scene02")}
    video_meta = {sc: twelvelabs_provider.video_metadata(vp) for sc, vp in video_paths.items()}

    if RAW_OUT.is_file():
        raw_log = json.loads(RAW_OUT.read_text(encoding="utf-8"))
        # Ensure we don't accidentally mix namespaces
        raw_log["meta"]["last_key_namespace"] = key_ns
    else:
        raw_log = {
            "meta": {
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "provider": os.environ["RAVEE_LABEL_PROVIDER"],
                "model": os.environ["TWELVELABS_MODEL"],
                "temperature": 0.0,
                "api_key_namespace": key_ns,
                "taxonomies": {
                    "o2_closed_scene": scene_taxonomies,
                    "o2_closed_global": global_taxonomy,
                },
                "videos": {
                    sc: {"path": str(video_paths[sc]), "size_bytes": video_paths[sc].stat().st_size, **video_meta[sc]}
                    for sc in ("scene01", "scene02")
                },
            },
            "o2_closed_scene": {},
            "o2_closed_global": {},
        }
    save_checkpoint(raw_log)

    plan = [
        ("o2_closed_scene", "scene01", scene_taxonomies["scene01"], "Asset disbursement to clients"),
        ("o2_closed_scene", "scene02", scene_taxonomies["scene02"], "New asset inventory"),
        ("o2_closed_global", "scene01", global_taxonomy, None),
        ("o2_closed_global", "scene02", global_taxonomy, None),
    ]

    for mode_key, sc, allowed_labels, proc_ctx in plan:
        raw_log.setdefault(mode_key, {})
        prev = raw_log[mode_key].get(sc)
        if prev and prev.get("status") == "ok":
            print(f"[{mode_key}] {sc}: already ok in checkpoint, skipping.", flush=True)
            continue

        segs, _ = load_e2_scene(sc)
        vp = video_paths[sc]
        print(
            f"\n[{mode_key}] START {sc}: {len(segs)} segments, {len(allowed_labels)} allowed labels, "
            f"process_context={proc_ctx!r}, video={vp.name} ({vp.stat().st_size/1048576:.2f} MiB)",
            flush=True,
        )
        _CURRENT_TRACE = new_trace(video_meta[sc]["duration"])
        stats = {}
        t0 = time.perf_counter()
        entry = {
            "mode": mode_key,
            "scene": sc,
            "api_key_namespace": key_ns,
            "segments_count": len(segs),
            "allowed_labels": allowed_labels,
            "process_context": proc_ctx,
            "temperature": 0.0,
            "status": "pending",
            "wall_s": None,
            "cleaned_labels": None,
            "raw_response_json": None,
            "error": None,
            "error_type": None,
            "error_kind": None,
            "stats": None,
            "trace": None,
        }
        quota_abort = False
        try:
            labels = batch_label_suggester.suggest_all_activities(
                vp,
                segs,
                cache_dir=CACHE_DIR,
                on_upload=lambda p, sz: True,
                progress=lambda msg: (
                    _CURRENT_TRACE["progress_messages"].append(redact_text(msg, 240)),
                    print(f"  [progress] {redact_text(msg, 200)}", flush=True),
                ),
                stats=stats,
                allowed_labels=allowed_labels,
                process_context=proc_ctx,
                temperature=0.0,
            )
            entry["status"] = "ok"
            entry["cleaned_labels"] = {str(k): v for k, v in sorted(labels.items())}
            raw_json = _CURRENT_TRACE.get("cached_raw_json")
            if raw_json is None and _CURRENT_TRACE["analyze_attempts"]:
                raw_json = _CURRENT_TRACE["analyze_attempts"][-1].get("raw_json")
            entry["raw_response_json"] = raw_json
        except Exception as err:
            entry["status"] = "error"
            entry["error_type"] = type(err).__name__
            entry["error_kind"] = getattr(err, "kind", None)
            entry["error"] = redact_text(str(err), 500)
            if _CURRENT_TRACE["analyze_attempts"]:
                entry["raw_response_json"] = _CURRENT_TRACE["analyze_attempts"][-1].get("raw_json")
            print(f"  [ERROR] {mode_key} {sc}: {entry['error_type']} ({entry['error_kind']}): {entry['error']}", flush=True)
            if entry["error_kind"] == "provider_quota" or getattr(err, "status_code", None) == 422:
                quota_abort = True
        finally:
            entry["wall_s"] = round(time.perf_counter() - t0, 4)
            entry["stats"] = dict(stats)
            entry["trace"] = _CURRENT_TRACE
            _CURRENT_TRACE = None
            raw_log[mode_key][sc] = entry
            save_checkpoint(raw_log)
            atts = entry["trace"]["analyze_attempts"]
            lat = atts[-1]["latency_s"] if atts else 0.0
            usage = atts[-1].get("usage") if atts else None
            print(
                f"[{mode_key}] DONE {sc}: status={entry['status']}, wall={entry['wall_s']}s, "
                f"upload={entry['trace']['upload_called']} ({entry['trace']['upload_s']:.2f}s), "
                f"analyze_lat={lat}s, usage={usage}, cache_hit={entry['trace']['result_cache_hit']}",
                flush=True,
            )
        if quota_abort:
            raise RuntimeError(f"ABORTED IMMEDIATELY ON QUOTA/422 at {mode_key}/{sc}: {entry['error']}")

    # All 4 requests completed -> score & export summary + 31-segment CSV
    oracle_ref = json.loads(ORACLE_REF_PATH.read_text(encoding="utf-8"))

    def system_stats(mode_key: str) -> dict:
        per_scene = {}
        tot_wall = tot_up = tot_an = 0.0
        tot_in = tot_out = tot_ok = tot_err = tot_ret = parsed = 0
        for sc in ("scene01", "scene02"):
            e = raw_log[mode_key][sc]
            tr = e["trace"]
            atts = tr["analyze_attempts"]
            ok = e["status"] == "ok"
            an_s = sum(a["latency_s"] for a in atts)
            s_in = sum((a.get("usage") or {}).get("input_tokens") or 0 for a in atts)
            s_out = sum((a.get("usage") or {}).get("output_tokens") or 0 for a in atts)
            tot_wall += e["wall_s"]
            tot_up += tr["upload_s"]
            tot_an += an_s
            tot_in += s_in
            tot_out += s_out
            tot_ok += 1 if ok else 0
            tot_err += 0 if ok else 1
            tot_ret += max(0, len(atts) - 1)
            parsed += len(e["cleaned_labels"] or {}) if ok else 0
            per_scene[sc] = {
                "status": e["status"],
                "segments": e["segments_count"],
                "wall_s": e["wall_s"],
                "upload_called": tr["upload_called"],
                "upload_s": round(tr["upload_s"], 4),
                "retrieve_calls": tr["retrieve_calls"],
                "retrieve_s": round(tr["retrieve_s"], 4),
                "analyze_attempts": len(atts),
                "analyze_latency_s": round(an_s, 4),
                "result_cache_hit": tr["result_cache_hit"],
                "input_tokens": s_in,
                "output_tokens": s_out,
                "rate_limit_headers": tr["rate_limit_headers"][-1] if tr["rate_limit_headers"] else None,
                "error": e["error"],
            }
        return {
            "per_scene": per_scene,
            "requests_ok": tot_ok,
            "requests_error": tot_err,
            "retries": tot_ret,
            "segments_parsed_ok": parsed,
            "parse_success_rate_pct": round(100.0 * parsed / 31.0, 2),
            "total_wall_s": round(tot_wall, 4),
            "total_upload_s": round(tot_up, 4),
            "total_analyze_s": round(tot_an, 4),
            "mean_analyze_latency_s": round(tot_an / 2.0, 4),
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
        }

    scene_preds = {sc: raw_log["o2_closed_scene"][sc]["cleaned_labels"] for sc in ("scene01", "scene02")}
    global_preds = {sc: raw_log["o2_closed_global"][sc]["cleaned_labels"] for sc in ("scene01", "scene02")}

    eval_scene = eval_predictions(scene_preds, scene_gt_only, oracle_ref)
    eval_global = eval_predictions(global_preds, scene_gt_only, oracle_ref)

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "provider": "twelvelabs",
        "model": "pegasus1.6",
        "temperature": 0.0,
        "api_key_namespace": key_ns,
        "o2_closed_scene": {
            "system": system_stats("o2_closed_scene"),
            "metrics": eval_scene,
        },
        "o2_closed_global": {
            "system": system_stats("o2_closed_global"),
            "metrics": eval_global,
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build 31-segment CSV
    def item_map(mode_key: str) -> dict:
        mp = {"scene01": {}, "scene02": {}}
        for sc in ("scene01", "scene02"):
            rj = raw_log[mode_key][sc].get("raw_response_json") or {}
            for it in rj.get("segments", []):
                mp[sc][str(it["segment_id"])] = it
        return mp

    s_items = item_map("o2_closed_scene")
    g_items = item_map("o2_closed_global")

    rows = []
    for sc in ("scene01", "scene02"):
        for seg_gt in oracle_ref["segments_gt_detail"][sc]:
            sid_key = str(seg_gt["segment_id"])
            gt_maj = seg_gt["gt_majority_all"]
            sl = scene_preds[sc][sid_key]
            gl = global_preds[sc][sid_key]
            si = s_items[sc].get(sid_key, {})
            gi = g_items[sc].get(sid_key, {})
            rows.append({
                "scene": sc,
                "segment_id": seg_gt["segment_id"],
                "start_s": seg_gt["start_s"],
                "end_s": seg_gt["end_s"],
                "duration_s": seg_gt["duration_s"],
                "gt_majority_label": gt_maj,
                "gt_majority_ratio": seg_gt["gt_majority_all_ratio"],
                "o2_scene_label": sl,
                "o2_scene_match": sl == gt_maj,
                "o2_scene_uncertainty": si.get("uncertainty", ""),
                "o2_scene_evidence": si.get("evidence", ""),
                "o2_global_label": gl,
                "o2_global_match": gl == gt_maj,
                "o2_global_uncertainty": gi.get("uncertainty", ""),
                "o2_global_evidence": gi.get("evidence", ""),
            })

    cols = [
        "scene", "segment_id", "start_s", "end_s", "duration_s",
        "gt_majority_label", "gt_majority_ratio",
        "o2_scene_label", "o2_scene_match", "o2_scene_uncertainty", "o2_scene_evidence",
        "o2_global_label", "o2_global_match", "o2_global_uncertainty", "o2_global_evidence",
    ]
    with REVIEW_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("\n=== SAVED ALL PHASE 2B OUTPUTS ===")
    print("  RAW    :", RAW_OUT)
    print("  SUMMARY:", SUMMARY_OUT)
    print("  CSV    :", REVIEW_CSV)


if __name__ == "__main__":
    main()
