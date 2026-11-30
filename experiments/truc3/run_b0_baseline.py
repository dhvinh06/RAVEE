"""Step 3 & 4 (Pillar 3, Phase 1): Run unmodified RAVEE_optz B0 Baseline (B0-Batch + B0-Indiv) on TwelveLabs Pegasus 1.6.

Strictly read-only with respect to RAVEE_optz and RAVEE_org.
Captures upload time, analyze latency, retries, usage tokens, rate-limit headers (non-secret),
full raw JSON per segment, and produces:
  - experiments/truc3/runs/b0_baseline_raw.json
  - experiments/truc3/results/b0_summary.json
  - experiments/truc3/results/b0_review_31segments.csv
"""

from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

# Force TwelveLabs Pegasus 1.6 without touching RAVEE_optz/.env
os.environ["RAVEE_LABEL_PROVIDER"] = "twelvelabs"
os.environ["TWELVELABS_MODEL"] = "pegasus1.6"

ROOT = Path(r"D:\Project 2026 java\RAVEE")
OPTZ = ROOT / "RAVEE_optz"
TRUC3 = ROOT / "experiments" / "truc3"
VIDEOS_DIR = TRUC3 / "videos"
E2_DIR = ROOT / "phase4-cold-run" / "E2"
CACHE_DIR = TRUC3 / "runs" / "b0_cache"
RAW_OUT = TRUC3 / "runs" / "b0_baseline_raw.json"
SUMMARY_OUT = TRUC3 / "results" / "b0_summary.json"
REVIEW_CSV = TRUC3 / "results" / "b0_review_31segments.csv"
ORACLE_REF_PATH = TRUC3 / "oracle_reference.json"

sys.path.insert(0, str(OPTZ))
sys.path.insert(0, str(OPTZ / "toolbox"))

import batch_label_suggester
from gemini_runtime import redact_text
import label_suggester
import twelvelabs_provider

# Reconfigure stdout to UTF-8 to avoid Windows cp1252 issues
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

    # Attach non-secret response header hook if httpx client is accessible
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

    # Wrap assets.create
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

    # Wrap assets.retrieve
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

    # Wrap client.analyze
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
            if usage is not None:
                rec["usage"] = {
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                }
            else:
                rec["usage"] = None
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
            rec["exception"] = redact_text(f"{type(err).__name__}: {err}", 300)
            if _CURRENT_TRACE is not None:
                _CURRENT_TRACE["analyze_attempts"].append(rec)
            raise

    client.analyze = wrapped_analyze
    return client


def _instrumented_cached_analysis(self, stage, video_path, prompt, schema, generation, validate, *, window=None, inputs=None):
    # Capture cached payload too if cache_hit happens!
    identity = twelvelabs_provider.video_identity(video_path)
    key = twelvelabs_provider._digest({
        "version": 1, "provider": self.provider, "model": self.model,
        "video": identity, "prompt": prompt, "schema": schema, "generation": generation,
        "window": window, "inputs": inputs, "media": "full-video-asset-v1",
    })
    cache_path = self.root / stage / (key + ".json")
    if _CURRENT_TRACE is not None:
        _CURRENT_TRACE["stage"] = stage
        _CURRENT_TRACE["window"] = list(window) if window is not None else None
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
        "window": None,
        "analyze_attempts": [],
        "rate_limit_headers": [],
        "progress_messages": [],
        "cached_raw_json": None,
    }


def load_segments(scene: str) -> list[dict]:
    path = E2_DIR / scene / "segments.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [
            {
                "segment_id": int(r["segment"]),
                "cluster_id": int(r["cluster"]),
                "start_frame": int(r["start_frame"]),
                "end_frame": int(r["end_frame"]),
            }
            for r in csv.DictReader(f)
        ]


def save_checkpoint(data: dict):
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = RAW_OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, RAW_OUT)


def norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def run_b0():
    global _CURRENT_TRACE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)

    # Load existing checkpoint if resuming
    if RAW_OUT.is_file():
        raw_log = json.loads(RAW_OUT.read_text(encoding="utf-8"))
    else:
        raw_log = {
            "meta": {
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "provider": os.environ["RAVEE_LABEL_PROVIDER"],
                "model": os.environ["TWELVELABS_MODEL"],
                "ffprobe_on_path": shutil.which("ffprobe"),
                "cache_dir": str(CACHE_DIR),
            },
            "b0_batch": {},
            "b0_indiv": {"scene01": {}, "scene02": {}},
        }

    # Pre-read video durations
    video_paths = {sc: VIDEOS_DIR / f"{sc}_cam2_15fps.mp4" for sc in ("scene01", "scene02")}
    video_meta = {sc: twelvelabs_provider.video_metadata(vp) for sc, vp in video_paths.items()}
    raw_log["meta"]["videos"] = {
        sc: {
            "path": str(video_paths[sc]),
            "size_bytes": video_paths[sc].stat().st_size,
            **video_meta[sc],
        }
        for sc in ("scene01", "scene02")
    }
    save_checkpoint(raw_log)

    # -----------------------------------------------------------------------
    # 1. B0-Batch: run scene02 (33.22 MiB, 11 segs) first as canary, then scene01 (68.03 MiB, 20 segs)
    # -----------------------------------------------------------------------
    for sc in ("scene02", "scene01"):
        if sc in raw_log["b0_batch"] and raw_log["b0_batch"][sc].get("status") == "ok":
            print(f"[B0-Batch] {sc}: already completed in checkpoint, skipping.", flush=True)
            continue
        segs = load_segments(sc)
        vp = video_paths[sc]
        print(f"\n[B0-Batch] START {sc}: {len(segs)} segments, video={vp.name} ({vp.stat().st_size/1048576:.2f} MiB)", flush=True)
        _CURRENT_TRACE = new_trace(video_meta[sc]["duration"])
        stats = {}
        t0 = time.perf_counter()
        entry = {
            "scene": sc,
            "segments_count": len(segs),
            "status": "pending",
            "wall_s": None,
            "cleaned_labels": None,
            "raw_response_json": None,
            "error": None,
            "error_type": None,
            "stats": None,
            "trace": None,
        }
        try:
            labels = batch_label_suggester.suggest_all_activities(
                vp,
                segs,
                cache_dir=CACHE_DIR,
                on_upload=lambda p, sz: True,
                progress=lambda msg: (_CURRENT_TRACE["progress_messages"].append(redact_text(msg, 240)), print(f"  [progress] {redact_text(msg, 200)}", flush=True)),
                stats=stats,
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
            entry["error"] = redact_text(str(err), 500)
            if _CURRENT_TRACE["analyze_attempts"]:
                entry["raw_response_json"] = _CURRENT_TRACE["analyze_attempts"][-1].get("raw_json")
            print(f"  [ERROR] B0-Batch {sc}: {entry['error_type']}: {entry['error']}", flush=True)
        finally:
            entry["wall_s"] = round(time.perf_counter() - t0, 4)
            entry["stats"] = dict(stats)
            entry["trace"] = _CURRENT_TRACE
            _CURRENT_TRACE = None
            raw_log["b0_batch"][sc] = entry
            save_checkpoint(raw_log)
            attempts = entry["trace"]["analyze_attempts"]
            lat = attempts[-1]["latency_s"] if attempts else 0.0
            print(
                f"[B0-Batch] DONE {sc}: status={entry['status']}, wall={entry['wall_s']}s, "
                f"upload_called={entry['trace']['upload_called']} ({entry['trace']['upload_s']:.2f}s), "
                f"analyze_lat={lat}s, attempts={len(attempts)}, cache_hit={entry['trace']['result_cache_hit']}",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # 2. B0-Indiv: run all 31 segments sequentially (scene01 1..20, scene02 1..11)
    # -----------------------------------------------------------------------
    for sc in ("scene01", "scene02"):
        segs = load_segments(sc)
        vp = video_paths[sc]
        raw_log["b0_indiv"].setdefault(sc, {})
        print(f"\n[B0-Indiv] START {sc}: {len(segs)} segments (reusing asset cache)", flush=True)
        for seg in segs:
            sid_key = str(seg["segment_id"])
            if sid_key in raw_log["b0_indiv"][sc] and raw_log["b0_indiv"][sc][sid_key].get("status") == "ok":
                print(f"  [B0-Indiv] {sc} seg {sid_key}: already ok in checkpoint, skipping.", flush=True)
                continue
            _CURRENT_TRACE = new_trace(video_meta[sc]["duration"])
            t0 = time.perf_counter()
            rec = {
                "scene": sc,
                "segment_id": seg["segment_id"],
                "cluster_id": seg["cluster_id"],
                "start_frame": seg["start_frame"],
                "end_frame": seg["end_frame"],
                "status": "pending",
                "wall_s": None,
                "cleaned_label": None,
                "raw_response_json": None,
                "error": None,
                "error_type": None,
                "error_kind": None,
                "trace": None,
            }
            try:
                lbl = label_suggester.suggest_activity(
                    vp,
                    seg["start_frame"],
                    seg["end_frame"],
                    cache_dir=CACHE_DIR,
                    on_upload=lambda p, sz: True,
                    progress=lambda msg: _CURRENT_TRACE["progress_messages"].append(redact_text(msg, 240)),
                )
                rec["status"] = "ok"
                rec["cleaned_label"] = lbl
                raw_json = _CURRENT_TRACE.get("cached_raw_json")
                if raw_json is None and _CURRENT_TRACE["analyze_attempts"]:
                    raw_json = _CURRENT_TRACE["analyze_attempts"][-1].get("raw_json")
                rec["raw_response_json"] = raw_json
            except Exception as err:
                rec["status"] = "error"
                rec["error_type"] = type(err).__name__
                rec["error_kind"] = getattr(err, "kind", None)
                rec["error"] = redact_text(str(err), 500)
                if _CURRENT_TRACE["analyze_attempts"]:
                    rec["raw_response_json"] = _CURRENT_TRACE["analyze_attempts"][-1].get("raw_json")
                if hasattr(err, "diagnostics"):
                    rec["diagnostics"] = err.diagnostics
            finally:
                rec["wall_s"] = round(time.perf_counter() - t0, 4)
                rec["trace"] = _CURRENT_TRACE
                was_live = bool(_CURRENT_TRACE["analyze_attempts"])
                _CURRENT_TRACE = None
                raw_log["b0_indiv"][sc][sid_key] = rec
                save_checkpoint(raw_log)
                attempts = rec["trace"]["analyze_attempts"]
                lat = attempts[-1]["latency_s"] if attempts else 0.0
                win = rec["trace"]["window"]
                print(
                    f"  [B0-Indiv] {sc} seg {seg['segment_id']:2d}/{len(segs)} (cl={seg['cluster_id']}, fr={seg['start_frame']}-{seg['end_frame']}): "
                    f"status={rec['status']}, wall={rec['wall_s']}s, lat={lat}s, win={win}, "
                    f"label={rec['cleaned_label']!r}" + (f" ERR={rec['error_type']}:{rec['error'][:100]}" if rec["error"] else ""),
                    flush=True,
                )
                if was_live:
                    time.sleep(1.0)

    build_summary_and_review(raw_log)


def build_summary_and_review(raw_log: dict):
    oracle_ref = json.loads(ORACLE_REF_PATH.read_text(encoding="utf-8"))
    review_rows = []

    # Build lookup for B0-Batch per-segment raw items
    batch_items = {"scene01": {}, "scene02": {}}
    batch_cleaned = {"scene01": {}, "scene02": {}}
    for sc in ("scene01", "scene02"):
        b = raw_log["b0_batch"].get(sc, {})
        batch_cleaned[sc] = b.get("cleaned_labels") or {}
        raw_j = b.get("raw_response_json") or {}
        for item in raw_j.get("segments", []) if isinstance(raw_j, dict) else []:
            if isinstance(item, dict) and "segment_id" in item:
                batch_items[sc][str(item["segment_id"])] = item

    # Build CSV rows across all 31 segments
    for sc in ("scene01", "scene02"):
        for seg_gt in oracle_ref["segments_gt_detail"][sc]:
            sid_key = str(seg_gt["segment_id"])
            b_item = batch_items[sc].get(sid_key, {})
            b_lbl = batch_cleaned[sc].get(sid_key, "")
            if not b_lbl and raw_log["b0_batch"].get(sc, {}).get("status") != "ok":
                b_lbl = f"[ERROR: {raw_log['b0_batch'][sc].get('error_type')}]"

            i_rec = raw_log["b0_indiv"].get(sc, {}).get(sid_key, {})
            i_item = i_rec.get("raw_response_json") or {}
            i_lbl = i_rec.get("cleaned_label") or (f"[ERROR: {i_rec.get('error_type')}]" if i_rec.get("status") == "error" else "")

            gt_detail_str = "; ".join(f"{k}: {v}s" for k, v in seg_gt["gt_counts_all"].items())
            review_rows.append({
                "scene": sc,
                "segment_id": seg_gt["segment_id"],
                "cluster_id": seg_gt["cluster_id"],
                "start_s": seg_gt["start_s"],
                "end_s": seg_gt["end_s"],
                "duration_s": seg_gt["duration_s"],
                "gt_majority_label": seg_gt["gt_majority_all"],
                "gt_majority_ratio": seg_gt["gt_majority_all_ratio"],
                "gt_labels_detail": gt_detail_str,
                "b0_batch_label": b_lbl,
                "b0_batch_uncertainty": b_item.get("uncertainty", ""),
                "b0_batch_evidence": b_item.get("evidence", ""),
                "b0_indiv_label": i_lbl,
                "b0_indiv_uncertainty": i_item.get("uncertainty", ""),
                "b0_indiv_bow_action": i_item.get("bow_action", ""),
                "b0_indiv_evidence": i_item.get("evidence", ""),
            })

    cols = [
        "scene", "segment_id", "cluster_id", "start_s", "end_s", "duration_s",
        "gt_majority_label", "gt_majority_ratio", "gt_labels_detail",
        "b0_batch_label", "b0_batch_uncertainty", "b0_batch_evidence",
        "b0_indiv_label", "b0_indiv_uncertainty", "b0_indiv_bow_action", "b0_indiv_evidence",
    ]
    with REVIEW_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(review_rows)

    # Compute summary stats for B0-Batch and B0-Indiv
    def agg_batch():
        per_scene = {}
        all_labels, all_bow, all_unc = [], [], []
        exact_seg, norm_seg = 0, 0
        total_segs = 31
        parsed_segs = 0
        total_wall, total_upload, total_analyze = 0.0, 0.0, 0.0
        total_req_ok, total_req_err, total_retries = 0, 0, 0
        in_tok, out_tok = 0, 0
        for sc in ("scene01", "scene02"):
            b = raw_log["b0_batch"][sc]
            tr = b["trace"]
            atts = tr["analyze_attempts"]
            ok = b["status"] == "ok"
            total_wall += b["wall_s"]
            total_upload += tr["upload_s"]
            analyze_s = sum(a["latency_s"] for a in atts)
            total_analyze += analyze_s
            total_req_ok += 1 if ok else 0
            total_req_err += 0 if ok else 1
            total_retries += max(0, len(atts) - 1)
            s_in = sum((a.get("usage") or {}).get("input_tokens") or 0 for a in atts)
            s_out = sum((a.get("usage") or {}).get("output_tokens") or 0 for a in atts)
            in_tok += s_in
            out_tok += s_out
            per_scene[sc] = {
                "status": b["status"],
                "segments": b["segments_count"],
                "wall_s": b["wall_s"],
                "upload_called": tr["upload_called"],
                "upload_s": round(tr["upload_s"], 4),
                "retrieve_calls": tr["retrieve_calls"],
                "retrieve_s": round(tr["retrieve_s"], 4),
                "analyze_attempts": len(atts),
                "analyze_latency_s": round(analyze_s, 4),
                "result_cache_hit": tr["result_cache_hit"],
                "input_tokens": s_in,
                "output_tokens": s_out,
                "error": b["error"],
            }
            if ok:
                for seg_gt in oracle_ref["segments_gt_detail"][sc]:
                    sid_key = str(seg_gt["segment_id"])
                    lbl = batch_cleaned[sc][sid_key]
                    item = batch_items[sc].get(sid_key, {})
                    parsed_segs += 1
                    all_labels.append(lbl)
                    all_bow.append(item.get("bow_action", ""))
                    all_unc.append(item.get("uncertainty", ""))
                    if lbl == seg_gt["gt_majority_all"]:
                        exact_seg += 1
                    if norm_label(lbl) == norm_label(seg_gt["gt_majority_all"]):
                        norm_seg += 1
        unclear_cnt = sum(1 for x in all_labels if x == "Unclear activity")
        bow_non_na = sum(1 for x in all_bow if x and x != "not_applicable")
        return {
            "per_scene": per_scene,
            "requests_total": 2,
            "requests_ok": total_req_ok,
            "requests_error": total_req_err,
            "retries": total_retries,
            "segments_parsed_ok": parsed_segs,
            "parse_success_rate_pct": round(100.0 * parsed_segs / total_segs, 2),
            "total_wall_s": round(total_wall, 4),
            "total_upload_s": round(total_upload, 4),
            "total_analyze_s": round(total_analyze, 4),
            "mean_analyze_latency_s": round(total_analyze / max(1, total_req_ok + total_req_err), 4),
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "unclear_count": unclear_cnt,
            "unclear_rate_pct": round(100.0 * unclear_cnt / max(1, parsed_segs), 2),
            "unique_labels_count": len(set(all_labels)),
            "unique_labels": sorted(set(all_labels)),
            "uncertainty_distribution": dict(Counter(all_unc)),
            "bow_action_distribution": dict(Counter(all_bow)),
            "bow_non_not_applicable_count": bow_non_na,
            "bow_non_not_applicable_pct": round(100.0 * bow_non_na / max(1, parsed_segs), 2),
            "exact_string_match_segments": exact_seg,
            "normalized_string_match_segments": norm_seg,
            "exact_match_pct": round(100.0 * exact_seg / total_segs, 2),
            "normalized_match_pct": round(100.0 * norm_seg / total_segs, 2),
        }

    def agg_indiv():
        per_scene = {}
        all_labels, all_bow, all_unc = [], [], []
        exact_seg, norm_seg = 0, 0
        total_segs = 31
        parsed_segs = 0
        total_wall, total_upload, total_analyze = 0.0, 0.0, 0.0
        total_req_ok, total_req_err, total_retries = 0, 0, 0
        in_tok, out_tok = 0, 0
        ffprobe_fallback_count = 0
        errors_detail = []
        for sc in ("scene01", "scene02"):
            s_wall, s_an, s_ok, s_err, s_ret = 0.0, 0.0, 0, 0, 0
            s_in, s_out = 0, 0
            for seg_gt in oracle_ref["segments_gt_detail"][sc]:
                sid_key = str(seg_gt["segment_id"])
                rec = raw_log["b0_indiv"][sc][sid_key]
                tr = rec["trace"]
                atts = tr["analyze_attempts"]
                ok = rec["status"] == "ok"
                s_wall += rec["wall_s"]
                total_upload += tr["upload_s"]
                an_s = sum(a["latency_s"] for a in atts)
                s_an += an_s
                s_ok += 1 if ok else 0
                s_err += 0 if ok else 1
                s_ret += max(0, len(atts) - 1)
                s_in += sum((a.get("usage") or {}).get("input_tokens") or 0 for a in atts)
                s_out += sum((a.get("usage") or {}).get("output_tokens") or 0 for a in atts)
                if tr.get("window") is None:
                    ffprobe_fallback_count += 1
                if ok:
                    parsed_segs += 1
                    lbl = rec["cleaned_label"]
                    item = rec.get("raw_response_json") or {}
                    all_labels.append(lbl)
                    all_bow.append(item.get("bow_action", ""))
                    all_unc.append(item.get("uncertainty", ""))
                    if lbl == seg_gt["gt_majority_all"]:
                        exact_seg += 1
                    if norm_label(lbl) == norm_label(seg_gt["gt_majority_all"]):
                        norm_seg += 1
                else:
                    errors_detail.append({
                        "scene": sc, "segment_id": seg_gt["segment_id"],
                        "error_type": rec["error_type"], "error_kind": rec["error_kind"],
                        "error": rec["error"],
                    })
            total_wall += s_wall
            total_analyze += s_an
            total_req_ok += s_ok
            total_req_err += s_err
            total_retries += s_ret
            in_tok += s_in
            out_tok += s_out
            per_scene[sc] = {
                "segments": len(oracle_ref["segments_gt_detail"][sc]),
                "ok": s_ok, "error": s_err, "retries": s_ret,
                "wall_s": round(s_wall, 4),
                "analyze_total_s": round(s_an, 4),
                "mean_analyze_latency_s": round(s_an / max(1, s_ok + s_err), 4),
                "input_tokens": s_in, "output_tokens": s_out,
            }
        unclear_cnt = sum(1 for x in all_labels if x == "Unclear activity")
        bow_non_na = sum(1 for x in all_bow if x and x != "not_applicable")
        return {
            "per_scene": per_scene,
            "requests_total": total_segs,
            "requests_ok": total_req_ok,
            "requests_error": total_req_err,
            "retries": total_retries,
            "segments_parsed_ok": parsed_segs,
            "parse_success_rate_pct": round(100.0 * parsed_segs / total_segs, 2),
            "ffprobe_full_video_fallback_count": ffprobe_fallback_count,
            "total_wall_s": round(total_wall, 4),
            "total_upload_s": round(total_upload, 4),
            "total_analyze_s": round(total_analyze, 4),
            "mean_analyze_latency_s": round(total_analyze / max(1, total_segs), 4),
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "unclear_count": unclear_cnt,
            "unclear_rate_pct": round(100.0 * unclear_cnt / max(1, parsed_segs), 2),
            "unique_labels_count": len(set(all_labels)),
            "unique_labels": sorted(set(all_labels)),
            "uncertainty_distribution": dict(Counter(all_unc)),
            "bow_action_distribution": dict(Counter(all_bow)),
            "bow_non_not_applicable_count": bow_non_na,
            "bow_non_not_applicable_pct": round(100.0 * bow_non_na / max(1, parsed_segs), 2),
            "exact_string_match_segments": exact_seg,
            "normalized_string_match_segments": norm_seg,
            "exact_match_pct": round(100.0 * exact_seg / total_segs, 2),
            "normalized_match_pct": round(100.0 * norm_seg / total_segs, 2),
            "errors_detail": errors_detail,
        }

    # Compute second-level exact/normalized match against 614s and 486s labeled_only
    sys.path.insert(0, str(TRUC3))
    from compute_oracle_reference import solve4x_truth, load_e2_scene, segment_per_second
    sec_scores = {}
    for mode_name, getter in [
        ("b0_batch", lambda sc, sid: batch_cleaned[sc].get(str(sid), "Unclear activity")),
        ("b0_indiv", lambda sc, sid: (raw_log["b0_indiv"][sc].get(str(sid), {}).get("cleaned_label") or "Unclear activity")),
    ]:
        all_exact = all_norm = all_tot = 0
        lab_exact = lab_norm = lab_tot = 0
        for sc in ("scene01", "scene02"):
            truth = solve4x_truth(Path(rf"D:\Solve4X\{sc}\{sc}_vid.json"))
            segs, _ = load_e2_scene(sc)
            sec_to_seg, _ = segment_per_second(segs, len(truth), 15)
            for s, gt_lbl in truth.items():
                pred_lbl = getter(sc, sec_to_seg[s])
                all_tot += 1
                if pred_lbl == gt_lbl: all_exact += 1
                if norm_label(pred_lbl) == norm_label(gt_lbl): all_norm += 1
                if gt_lbl != "Not specified":
                    lab_tot += 1
                    if pred_lbl == gt_lbl: lab_exact += 1
                    if norm_label(pred_lbl) == norm_label(gt_lbl): lab_norm += 1
        sec_scores[mode_name] = {
            "all_614s_exact_pct": round(100.0 * all_exact / all_tot, 2),
            "all_614s_norm_pct": round(100.0 * all_norm / all_tot, 2),
            "labeled_486s_exact_pct": round(100.0 * lab_exact / lab_tot, 2),
            "labeled_486s_norm_pct": round(100.0 * lab_norm / lab_tot, 2),
        }

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "provider": raw_log["meta"]["provider"],
        "model": raw_log["meta"]["model"],
        "ffprobe_on_path": raw_log["meta"]["ffprobe_on_path"],
        "b0_batch": agg_batch(),
        "b0_indiv": agg_indiv(),
        "second_level_string_match": sec_scores,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SAVED SUMMARY & REVIEW CSV ===")
    print("  RAW    :", RAW_OUT)
    print("  SUMMARY:", SUMMARY_OUT)
    print("  REVIEW :", REVIEW_CSV)


if __name__ == "__main__":
    run_b0()
