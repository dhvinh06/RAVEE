"""Phase 2C (Pillar 3): Run O2-Closed-Guided (2 reqs), O1-Open-Opt (2 reqs), and O2-Repeat (4 reqs) on Pegasus 1.6.

Strictly 8 live Analyze requests total, 0 uploads (100% asset cache hit from o2_cache):
  Block 1 (2 reqs): O2-Closed-Guided (scene01, scene02) with domain glossary in process_context
  Block 2 (2 reqs): O1-Open-Opt (scene01, scene02) open-vocab + include_alternatives=True
  Block 3 (4 reqs): O2-Repeat (run2, run3 for both scenes of best_config between O2-Closed-Scene & O2-Closed-Guided)
                    with local response cache bypassed (asset_id cache preserved) and strict live API assertions.

Outputs:
  - experiments/truc3/runs/phase2c_raw.json
  - experiments/truc3/results/phase2c_summary.json
  - experiments/truc3/results/o2_guided_31segments.csv
  - experiments/truc3/results/open_vocab_scoring_31segments.csv
"""

from collections import Counter
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

os.environ["RAVEE_LABEL_PROVIDER"] = "twelvelabs"
os.environ["TWELVELABS_MODEL"] = "pegasus1.6"

ROOT = Path(r"D:\Project 2026 java\RAVEE")
OPTZ = ROOT / "RAVEE_optz"
TRUC3 = ROOT / "experiments" / "truc3"
SOLVE4X = Path(r"D:\Solve4X")
VIDEOS_DIR = TRUC3 / "videos"
CACHE_DIR = TRUC3 / "runs" / "o2_cache"  # Reuse verified asset_id cache from Phase 2B
RAW_OUT = TRUC3 / "runs" / "phase2c_raw.json"
SUMMARY_OUT = TRUC3 / "results" / "phase2c_summary.json"
GUIDED_CSV = TRUC3 / "results" / "o2_guided_31segments.csv"
OPENVOCAB_CSV = TRUC3 / "results" / "open_vocab_scoring_31segments.csv"
ORACLE_REF_PATH = TRUC3 / "oracle_reference.json"
PHASE2B_SUMMARY_PATH = TRUC3 / "results" / "o2_closed_set_summary.json"
PHASE2B_RAW_PATH = TRUC3 / "runs" / "o2_closed_set_raw.json"
B0_REVIEW_CSV = TRUC3 / "results" / "b0_review_31segments.csv"

sys.path.insert(0, str(OPTZ))
sys.path.insert(0, str(OPTZ / "toolbox"))
sys.path.insert(0, str(TRUC3))

import batch_label_suggester
from compute_oracle_reference import load_e2_scene, segment_per_second, solve4x_truth
from gemini_runtime import configuration, redact_text
from run_o2_closed_set import eval_predictions, extract_gt_taxonomies
import twelvelabs_provider

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Exact user-specified domain glossaries for Block 1 (O2-Closed-Guided)
GUIDED_CONTEXTS = {
    "scene01": (
        "Process: Asset disbursement to clients. Activity definitions: "
        "Enter room = Person enters the room through the doorway; "
        "Leave room = Person exits the room through the doorway; "
        "Chat = People converse with each other without actively handling or logging an asset; "
        "Pick asset from warehouse = Retrieving an asset from storage shelves or cabinets; "
        "Check asset quality = Visually or physically inspecting an asset's condition before disbursement; "
        "Check-Out asset to user = Operating a computer/laptop at the desk to record the asset checkout in the system; "
        "Handover asset to user = Physically handing/passing the asset directly to the recipient; "
        "Not specified = Idle waiting, empty walking, or transitions where none of the listed activities predominate."
    ),
    "scene02": (
        "Process: New asset inventory. Activity definitions: "
        "Pick asset from warehouse = Retrieving an asset from storage shelves or cabinets; "
        "Pick asset from self service desk = Picking up an asset from a self-service desk or counter; "
        "Unpack asset = Opening a box/packaging or removing an asset from its package; "
        "Install and configure asset = Physically setting up, plugging in cables, installing, or configuring the device; "
        "Test asset quality and functionality = Physically inspecting, powering on, or testing the hardware asset itself to verify it works; "
        "Create system entry for asset = Typing on a computer/laptop at the desk to register or enter the new asset into the inventory system; "
        "Move asset to storage = Carrying an asset and placing/storing it onto shelves or storage space; "
        "Not specified = Idle waiting, empty walking, or transitions where none of the listed activities predominate."
    ),
}

SCENE_PROCESS_NAMES = {
    "scene01": "Asset disbursement to clients",
    "scene02": "New asset inventory",
}

# ---------------------------------------------------------------------------
# Non-invasive in-memory instrumentation of twelvelabs_provider
# (Supports optional local response cache bypass while preserving asset_id cache!)
# ---------------------------------------------------------------------------
_CURRENT_TRACE = None
_BYPASS_RESULT_CACHE = False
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
    if _BYPASS_RESULT_CACHE:
        # Bypass ONLY local response cache; self.analyze() STILL calls self.asset() -> reuses TwelveLabs asset_id cache!
        self.stats.update(cache_hit=False)
        if _CURRENT_TRACE is not None:
            _CURRENT_TRACE["stage"] = stage
            _CURRENT_TRACE["result_cache_bypassed"] = True
        response = self.analyze(video_path, prompt, schema, generation, window=window, identity=identity)
        result = validate(response)
        if _CURRENT_TRACE is not None:
            _CURRENT_TRACE["result_cache_hit"] = False
        return result

    key = twelvelabs_provider._digest({
        "version": 1, "provider": self.provider, "model": self.model,
        "video": identity, "prompt": prompt, "schema": schema, "generation": generation,
        "window": window, "inputs": inputs, "media": "full-video-asset-v1",
    })
    cache_path = self.root / stage / (key + ".json")
    if _CURRENT_TRACE is not None:
        _CURRENT_TRACE["stage"] = stage
        _CURRENT_TRACE["result_cache_bypassed"] = False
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
        "result_cache_bypassed": False,
        "result_cache_hit": False,
        "analyze_attempts": [],
        "rate_limit_headers": [],
        "progress_messages": [],
        "cached_raw_json": None,
    }


def save_checkpoint(data: dict):
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = RAW_OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, RAW_OUT)


def run_batch_call(
    *,
    tag: str,
    scene: str,
    video_path: Path,
    video_duration_s: float,
    segments: list[dict],
    key_ns: str,
    allowed_labels,
    process_context,
    include_alternatives: bool,
    bypass_result_cache: bool,
) -> dict:
    global _CURRENT_TRACE, _BYPASS_RESULT_CACHE
    print(
        f"\n[{tag}] START {scene}: {len(segments)} segs, allowed={len(allowed_labels) if allowed_labels else None}, "
        f"alts={include_alternatives}, bypass_cache={bypass_result_cache}",
        flush=True,
    )
    _CURRENT_TRACE = new_trace(video_duration_s)
    _BYPASS_RESULT_CACHE = bypass_result_cache
    stats = {}
    t0 = time.perf_counter()
    entry = {
        "tag": tag,
        "scene": scene,
        "api_key_namespace": key_ns,
        "segments_count": len(segments),
        "allowed_labels": list(allowed_labels) if allowed_labels else None,
        "process_context": process_context,
        "include_alternatives": include_alternatives,
        "temperature": 0.0,
        "bypass_result_cache": bypass_result_cache,
        "status": "pending",
        "wall_s": None,
        "cleaned_output": None,
        "raw_response_json": None,
        "error": None,
        "error_type": None,
        "error_kind": None,
        "stats": None,
        "trace": None,
    }
    quota_abort = False
    try:
        res = batch_label_suggester.suggest_all_activities(
            video_path,
            segments,
            cache_dir=CACHE_DIR,
            on_upload=lambda p, sz: True,
            progress=lambda msg: (
                _CURRENT_TRACE["progress_messages"].append(redact_text(msg, 240)),
                print(f"  [progress] {redact_text(msg, 180)}", flush=True),
            ),
            stats=stats,
            allowed_labels=allowed_labels,
            process_context=process_context,
            temperature=0.0,
            include_alternatives=include_alternatives,
        )
        entry["status"] = "ok"
        entry["cleaned_output"] = {str(k): v for k, v in sorted(res.items())}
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
        print(f"  [ERROR] {tag} {scene}: {entry['error_type']} ({entry['error_kind']}): {entry['error']}", flush=True)
        if entry["error_kind"] == "provider_quota" or getattr(err, "status_code", None) == 422:
            quota_abort = True
    finally:
        _BYPASS_RESULT_CACHE = False
        entry["wall_s"] = round(time.perf_counter() - t0, 4)
        entry["stats"] = dict(stats)
        entry["trace"] = _CURRENT_TRACE
        _CURRENT_TRACE = None
        atts = entry["trace"]["analyze_attempts"]
        lat = atts[-1]["latency_s"] if atts else 0.0
        usage = atts[-1].get("usage") if atts else None
        print(
            f"[{tag}] DONE {scene}: status={entry['status']}, wall={entry['wall_s']}s, "
            f"upload={entry['trace']['upload_called']} ({entry['trace']['upload_s']:.2f}s), "
            f"lat={lat}s, usage={usage}, cache_hit={entry['trace']['result_cache_hit']}, "
            f"bypass={entry['trace']['result_cache_bypassed']}",
            flush=True,
        )
    if quota_abort:
        raise RuntimeError(f"ABORTED IMMEDIATELY ON QUOTA/422 at {tag}/{scene}: {entry['error']}")
    return entry


def req_summary_row(entry: dict) -> dict:
    tr = entry["trace"]
    atts = tr["analyze_attempts"]
    lat = round(sum(a["latency_s"] for a in atts), 4)
    in_tok = sum((a.get("usage") or {}).get("input_tokens") or 0 for a in atts)
    out_tok = sum((a.get("usage") or {}).get("output_tokens") or 0 for a in atts)
    return {
        "tag": entry["tag"],
        "scene": entry["scene"],
        "status": entry["status"],
        "upload_called": tr["upload_called"],
        "upload_s": round(tr["upload_s"], 4),
        "analyze_latency_s": lat,
        "wall_s": entry["wall_s"],
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "result_cache_hit": tr["result_cache_hit"],
        "result_cache_bypassed": tr["result_cache_bypassed"],
        "live_api_verified": bool(atts and lat > 1.0 and in_tok > 0 and not tr["result_cache_hit"]),
        "retries": max(0, len(atts) - 1),
        "rate_limit_remaining_duration": (
            tr["rate_limit_headers"][-1]["headers"].get("x-ratelimit-duration-remaining")
            if tr["rate_limit_headers"] else None
        ),
        "error": entry["error"],
    }


def main():
    key = configuration().get("TWELVELABS_API_KEY")
    if not key:
        raise RuntimeError("Missing TWELVELABS_API_KEY")
    key_ns = twelvelabs_provider.api_key_namespace(key)
    print(f"=== TWELVELABS api_key_namespace (12 chars): {key_ns} ===", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)

    scene_taxonomies, _, scene_gt_only = extract_gt_taxonomies()
    video_paths = {sc: VIDEOS_DIR / f"{sc}_cam2_15fps.mp4" for sc in ("scene01", "scene02")}
    video_meta = {sc: twelvelabs_provider.video_metadata(vp) for sc, vp in video_paths.items()}
    segs_by_scene = {sc: load_e2_scene(sc)[0] for sc in ("scene01", "scene02")}

    if RAW_OUT.is_file():
        raw_log = json.loads(RAW_OUT.read_text(encoding="utf-8"))
        raw_log["meta"]["last_key_namespace"] = key_ns
    else:
        raw_log = {
            "meta": {
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "provider": "twelvelabs",
                "model": "pegasus1.6",
                "temperature": 0.0,
                "api_key_namespace": key_ns,
            },
            "o2_closed_guided": {},
            "o1_open_opt": {},
            "o2_repeat": {"best_config": None, "run2": {}, "run3": {}},
        }
    save_checkpoint(raw_log)

    # -----------------------------------------------------------------------
    # BLOCK 1: O2-Closed-Guided (2 requests)
    # -----------------------------------------------------------------------
    for sc in ("scene01", "scene02"):
        prev = raw_log["o2_closed_guided"].get(sc)
        if prev and prev.get("status") == "ok":
            print(f"[o2_closed_guided] {sc}: already ok in checkpoint, skipping.", flush=True)
            continue
        entry = run_batch_call(
            tag="o2_closed_guided",
            scene=sc,
            video_path=video_paths[sc],
            video_duration_s=video_meta[sc]["duration"],
            segments=segs_by_scene[sc],
            key_ns=key_ns,
            allowed_labels=scene_taxonomies[sc],
            process_context=GUIDED_CONTEXTS[sc],
            include_alternatives=False,
            bypass_result_cache=False,
        )
        raw_log["o2_closed_guided"][sc] = entry
        save_checkpoint(raw_log)

    # -----------------------------------------------------------------------
    # BLOCK 2: O1-Open-Opt (2 requests, include_alternatives=True)
    # -----------------------------------------------------------------------
    for sc in ("scene01", "scene02"):
        prev = raw_log["o1_open_opt"].get(sc)
        if prev and prev.get("status") == "ok":
            print(f"[o1_open_opt] {sc}: already ok in checkpoint, skipping.", flush=True)
            continue
        entry = run_batch_call(
            tag="o1_open_opt",
            scene=sc,
            video_path=video_paths[sc],
            video_duration_s=video_meta[sc]["duration"],
            segments=segs_by_scene[sc],
            key_ns=key_ns,
            allowed_labels=None,
            process_context=SCENE_PROCESS_NAMES[sc],
            include_alternatives=True,
            bypass_result_cache=False,
        )
        raw_log["o1_open_opt"][sc] = entry
        save_checkpoint(raw_log)

    # -----------------------------------------------------------------------
    # Evaluate Block 1 & compare with Phase 2B O2-Closed-Scene to pick best_config
    # -----------------------------------------------------------------------
    oracle_ref = json.loads(ORACLE_REF_PATH.read_text(encoding="utf-8"))
    phase2b_summary = json.loads(PHASE2B_SUMMARY_PATH.read_text(encoding="utf-8"))
    phase2b_raw = json.loads(PHASE2B_RAW_PATH.read_text(encoding="utf-8"))

    guided_preds = {sc: raw_log["o2_closed_guided"][sc]["cleaned_output"] for sc in ("scene01", "scene02")}
    eval_guided = eval_predictions(guided_preds, scene_gt_only, oracle_ref)

    scene_acc = phase2b_summary["o2_closed_scene"]["metrics"]["all_614s"]["combined"]["accuracy"]
    guided_acc = eval_guided["all_614s"]["combined"]["accuracy"]
    if guided_acc >= scene_acc:
        best_config = "o2_closed_guided"
        best_contexts = GUIDED_CONTEXTS
        run1_preds = guided_preds
        run1_metrics = eval_guided
    else:
        best_config = "o2_closed_scene"
        best_contexts = SCENE_PROCESS_NAMES
        run1_preds = {sc: phase2b_raw["o2_closed_scene"][sc]["cleaned_labels"] for sc in ("scene01", "scene02")}
        run1_metrics = phase2b_summary["o2_closed_scene"]["metrics"]

    raw_log["o2_repeat"]["best_config"] = best_config
    raw_log["o2_repeat"]["selection_scores_all_614s"] = {
        "o2_closed_scene_acc": scene_acc,
        "o2_closed_guided_acc": guided_acc,
    }
    save_checkpoint(raw_log)
    print(
        f"\n=== BLOCK 3 SELECTION: o2_closed_scene={scene_acc*100:.2f}% vs o2_closed_guided={guided_acc*100:.2f}% "
        f"--> best_config = {best_config} ===",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # BLOCK 3: O2-Repeat (4 live requests: run2 & run3, bypassing local response cache!)
    # -----------------------------------------------------------------------
    for run_name in ("run2", "run3"):
        raw_log["o2_repeat"].setdefault(run_name, {})
        for sc in ("scene01", "scene02"):
            prev = raw_log["o2_repeat"][run_name].get(sc)
            if prev and prev.get("status") == "ok":
                print(f"[o2_repeat_{run_name}] {sc}: already ok in checkpoint, skipping.", flush=True)
                continue
            entry = run_batch_call(
                tag=f"o2_repeat_{run_name}",
                scene=sc,
                video_path=video_paths[sc],
                video_duration_s=video_meta[sc]["duration"],
                segments=segs_by_scene[sc],
                key_ns=key_ns,
                allowed_labels=scene_taxonomies[sc],
                process_context=best_contexts[sc],
                include_alternatives=False,
                bypass_result_cache=True,
            )
            # Strict live-API verification for repeat runs!
            row = req_summary_row(entry)
            if not row["live_api_verified"]:
                raise RuntimeError(f"REPEAT LIVE-API ASSERTION FAILED for {run_name}/{sc}: {row}")
            raw_log["o2_repeat"][run_name][sc] = entry
            save_checkpoint(raw_log)

    # -----------------------------------------------------------------------
    # Compute all summaries & export CSVs
    # -----------------------------------------------------------------------
    run2_preds = {sc: raw_log["o2_repeat"]["run2"][sc]["cleaned_output"] for sc in ("scene01", "scene02")}
    run3_preds = {sc: raw_log["o2_repeat"]["run3"][sc]["cleaned_output"] for sc in ("scene01", "scene02")}
    run2_metrics = eval_predictions(run2_preds, scene_gt_only, oracle_ref)
    run3_metrics = eval_predictions(run3_preds, scene_gt_only, oracle_ref)

    runs_preds = {"run1": run1_preds, "run2": run2_preds, "run3": run3_preds}
    runs_metrics = {"run1": run1_metrics, "run2": run2_metrics, "run3": run3_metrics}

    # Pairwise segment agreement (31 segments) & pairwise second agreement (614 seconds)
    sec_to_seg_map = {}
    for sc in ("scene01", "scene02"):
        truth = solve4x_truth(SOLVE4X / sc / f"{sc}_vid.json")
        segs, _ = load_e2_scene(sc)
        sec_to_seg_map[sc], _ = segment_per_second(segs, len(truth), fps=15)

    def seq_31(preds):
        out = []
        for sc in ("scene01", "scene02"):
            for seg in oracle_ref["segments_gt_detail"][sc]:
                out.append(preds[sc][str(seg["segment_id"])])
        return out

    def seq_614(preds):
        out = []
        for sc in ("scene01", "scene02"):
            for s in sorted(sec_to_seg_map[sc]):
                out.append(preds[sc][str(sec_to_seg_map[sc][s])])
        return out

    pairs = [("run1", "run2"), ("run1", "run3"), ("run2", "run3")]
    pw_seg = {}
    pw_sec = {}
    for a, b in pairs:
        sa, sb = seq_31(runs_preds[a]), seq_31(runs_preds[b])
        seg_eq = sum(x == y for x, y in zip(sa, sb))
        pw_seg[f"{a}_vs_{b}"] = {"agree": seg_eq, "total": 31, "pct": round(100.0 * seg_eq / 31.0, 2)}
        ta, tb = seq_614(runs_preds[a]), seq_614(runs_preds[b])
        sec_eq = sum(x == y for x, y in zip(ta, tb))
        pw_sec[f"{a}_vs_{b}"] = {"agree": sec_eq, "total": 614, "pct": round(100.0 * sec_eq / 614.0, 2)}

    def mean_std(vals):
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return {"mean": round(m, 6), "std": round(sd, 6)}

    repeat_stats = {}
    for subset in ("all_614s", "labeled_only"):
        repeat_stats[subset] = {}
        for scope in ("scene01", "scene02", "combined"):
            repeat_stats[subset][scope] = {
                metric: mean_std([runs_metrics[r][subset][scope][metric] for r in ("run1", "run2", "run3")])
                for metric in ("accuracy", "macro_f1", "ari")
            }

    # O1-Open-Opt auto stats
    o1_top1_list = []
    o1_unclear = 0
    o1_has_alts = 0
    o1_alt_counts = []
    o1_items_raw = {"scene01": {}, "scene02": {}}
    for sc in ("scene01", "scene02"):
        rj = raw_log["o1_open_opt"][sc].get("raw_response_json") or {}
        for it in rj.get("segments", []):
            o1_items_raw[sc][str(it["segment_id"])] = it
        for sid_key, val in raw_log["o1_open_opt"][sc]["cleaned_output"].items():
            lbl = val["label"]
            alts = val["alternatives"]
            o1_top1_list.append(lbl)
            if lbl == "Unclear activity":
                o1_unclear += 1
            if alts:
                o1_has_alts += 1
            o1_alt_counts.append(len(alts))

    o1_auto_stats = {
        "segments_total": 31,
        "segments_parsed_ok": len(o1_top1_list),
        "parse_success_rate_pct": round(100.0 * len(o1_top1_list) / 31.0, 2),
        "unclear_count": o1_unclear,
        "unclear_rate_pct": round(100.0 * o1_unclear / max(1, len(o1_top1_list)), 2),
        "unique_top1_labels_count": len(set(o1_top1_list)),
        "unique_top1_labels": sorted(set(o1_top1_list)),
        "segments_with_alternatives": o1_has_alts,
        "segments_with_alternatives_pct": round(100.0 * o1_has_alts / 31.0, 2),
        "mean_alternatives_per_segment": round(statistics.mean(o1_alt_counts), 2) if o1_alt_counts else 0.0,
    }

    # Collect all 8 request telemetry rows
    all_8_requests = [
        req_summary_row(raw_log["o2_closed_guided"]["scene01"]),
        req_summary_row(raw_log["o2_closed_guided"]["scene02"]),
        req_summary_row(raw_log["o1_open_opt"]["scene01"]),
        req_summary_row(raw_log["o1_open_opt"]["scene02"]),
        req_summary_row(raw_log["o2_repeat"]["run2"]["scene01"]),
        req_summary_row(raw_log["o2_repeat"]["run2"]["scene02"]),
        req_summary_row(raw_log["o2_repeat"]["run3"]["scene01"]),
        req_summary_row(raw_log["o2_repeat"]["run3"]["scene02"]),
    ]

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "provider": "twelvelabs",
        "model": "pegasus1.6",
        "temperature": 0.0,
        "api_key_namespace": key_ns,
        "requests_8": all_8_requests,
        "o2_closed_guided": eval_guided,
        "o1_open_opt": o1_auto_stats,
        "o2_repeat": {
            "best_config": best_config,
            "selection_scores_all_614s": raw_log["o2_repeat"]["selection_scores_all_614s"],
            "runs": {
                r: {
                    "all_614s": runs_metrics[r]["all_614s"],
                    "labeled_only": runs_metrics[r]["labeled_only"],
                    "segment_exact_matches": runs_metrics[r]["segment_level"]["exact_majority_matches"],
                }
                for r in ("run1", "run2", "run3")
            },
            "mean_std": repeat_stats,
            "pairwise_segment_agreement": {
                "pairs": pw_seg,
                "mean_pct": round(statistics.mean(v["pct"] for v in pw_seg.values()), 2),
            },
            "pairwise_second_agreement": {
                "pairs": pw_sec,
                "mean_pct": round(statistics.mean(v["pct"] for v in pw_sec.values()), 2),
            },
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export o2_guided_31segments.csv
    guided_items_raw = {"scene01": {}, "scene02": {}}
    for sc in ("scene01", "scene02"):
        rj = raw_log["o2_closed_guided"][sc].get("raw_response_json") or {}
        for it in rj.get("segments", []):
            guided_items_raw[sc][str(it["segment_id"])] = it
    scene_preds_2b = {sc: phase2b_raw["o2_closed_scene"][sc]["cleaned_labels"] for sc in ("scene01", "scene02")}

    guided_rows = []
    for sc in ("scene01", "scene02"):
        for seg_gt in oracle_ref["segments_gt_detail"][sc]:
            sid_key = str(seg_gt["segment_id"])
            gt_maj = seg_gt["gt_majority_all"]
            gl = guided_preds[sc][sid_key]
            sl = scene_preds_2b[sc][sid_key]
            gi = guided_items_raw[sc].get(sid_key, {})
            guided_rows.append({
                "scene": sc,
                "segment_id": seg_gt["segment_id"],
                "start_s": seg_gt["start_s"],
                "end_s": seg_gt["end_s"],
                "duration_s": seg_gt["duration_s"],
                "gt_majority_label": gt_maj,
                "gt_majority_ratio": seg_gt["gt_majority_all_ratio"],
                "o2_scene_label": sl,
                "o2_scene_match": sl == gt_maj,
                "o2_guided_label": gl,
                "o2_guided_match": gl == gt_maj,
                "o2_guided_uncertainty": gi.get("uncertainty", ""),
                "o2_guided_evidence": gi.get("evidence", ""),
            })
    with GUIDED_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(guided_rows[0].keys()))
        w.writeheader()
        w.writerows(guided_rows)

    # Export open_vocab_scoring_31segments.csv (exact requested columns!)
    b0_map = {}
    with B0_REVIEW_CSV.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            b0_map[(r["scene"], int(r["segment_id"]))] = r["b0_batch_label"]

    ov_rows = []
    for sc in ("scene01", "scene02"):
        for seg_gt in oracle_ref["segments_gt_detail"][sc]:
            sid = seg_gt["segment_id"]
            sid_key = str(sid)
            val = raw_log["o1_open_opt"][sc]["cleaned_output"][sid_key]
            it = o1_items_raw[sc].get(sid_key, {})
            ov_rows.append({
                "scene": sc,
                "segment_id": sid,
                "start_s": seg_gt["start_s"],
                "end_s": seg_gt["end_s"],
                "duration_s": seg_gt["duration_s"],
                "gt_majority_label": seg_gt["gt_majority_all"],
                "gt_majority_ratio": seg_gt["gt_majority_all_ratio"],
                "b0_batch_label": b0_map.get((sc, sid), ""),
                "o1_top1_label": val["label"],
                "o1_alternatives": " | ".join(val["alternatives"]),
                "o1_evidence": it.get("evidence", ""),
                "score_b0": "",
                "score_o1_top1": "",
                "score_o1_top3": "",
            })
    ov_cols = [
        "scene", "segment_id", "start_s", "end_s", "duration_s",
        "gt_majority_label", "gt_majority_ratio",
        "b0_batch_label", "o1_top1_label", "o1_alternatives", "o1_evidence",
        "score_b0", "score_o1_top1", "score_o1_top3",
    ]
    with OPENVOCAB_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ov_cols)
        w.writeheader()
        w.writerows(ov_rows)

    print("\n=== SAVED ALL PHASE 2C OUTPUTS ===")
    print("  RAW       :", RAW_OUT)
    print("  SUMMARY   :", SUMMARY_OUT)
    print("  GUIDED CSV:", GUIDED_CSV)
    print("  OV CSV    :", OPENVOCAB_CSV)


if __name__ == "__main__":
    main()
