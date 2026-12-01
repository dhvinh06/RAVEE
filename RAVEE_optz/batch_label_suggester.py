"""One video, all FINCH segments, one Gemini generation; no labels committed.

This cache and prompt are deliberately independent of individual V3 suggestions
and semantic aggregation. Media are sent inline without encoding or Files uploads.
"""
from copy import deepcopy
import hashlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import cv2
from ai_providers import get_provider, create_adapter

from gemini_runtime import (RequestSession, create_client, generate_with_retry,
                            generation_config, get_model, resolve_credential,
                            redact_text, InvalidResponseError)
from label_suggester import (
    _ACTIVITY_SCHEMA, _clean_label, _response_metadata,
    _validate_temperature, build_activity_schema, normalize_allowed_labels,
)


_CACHE_DIR = Path(__file__).resolve().parent / 'temp' / 'batch_label_cache'
_VERSION = 2
# Keep the base64-encoded video plus prompt below a conservative 100 MB envelope.
_MAX_VIDEO_BYTES = 64 * 1024 * 1024
_MAX_TEXT_BYTES = 1024 * 1024
_VIDEO_SAMPLE_FPS = 3.0
_DEFAULT_TEMPERATURE = 0.0
_MIME_TYPES = {'.mp4': 'video/mp4', '.m4v': 'video/mp4', '.avi': 'video/avi',
               '.mov': 'video/mov', '.mpeg': 'video/mpeg', '.mpg': 'video/mpg',
               '.webm': 'video/webm', '.wmv': 'video/wmv', '.3gp': 'video/3gpp',
               '.flv': 'video/x-flv'}

_PROMPT = """Label EVERY supplied FINCH segment of this video at a consistent workflow/activity level in a single response.
Return exactly one result per segment_id, including uncertain segments. IDs refer
to chronological segments, never cluster IDs. Boundaries are inclusive source
frames; start_seconds and end_seconds_exclusive map each segment strictly onto the video timeline.
For each segment, anchor tightly to [start_seconds, end_seconds_exclusive] and identify the
dominant observable workflow/business activity occurring inside that interval.
Do not fragment a coherent workflow activity into minor posture shifts or isolated micro hand motions,
and do not replace it with the overall goal of the full video.
Use adjacent video only for continuity and disambiguation; never drift onto actions occurring before
start_seconds or after end_seconds_exclusive. Do not merge segments or move their boundaries.
Use concise, reusable English verb + object activity labels (1 to 10 words, at most 100 characters)
and reuse the exact same label wording whenever the same workflow activity recurs across segments.
Ground evidence strictly in directly visible actors, objects, locations, and state changes inside
that exact segment; never hallucinate objects or unseen actions.
If visibility or evidence is insufficient, use 'Unclear activity', high uncertainty, target_visible false,
and an honest explanation. Return only the JSON object specified by the response schema, with no markdown or commentary.
"""

_CLOSED_SET_PROMPT = """Classify EVERY supplied FINCH segment of this video using ONLY the provided allowed_labels taxonomy in a single response.
Return exactly one result per segment_id, preserving all segment boundaries without merging or shifting them.
IDs refer to chronological segments, never cluster IDs. Boundaries are inclusive source frames;
start_seconds and end_seconds_exclusive map each segment strictly onto the video timeline.
For each segment, inspect strictly the interval [start_seconds, end_seconds_exclusive] and select
the SINGLE activity from allowed_labels that occupies the majority of that segment's duration.
Use surrounding footage only to resolve actor/object continuity; do NOT drift onto actions occurring
before start_seconds or after end_seconds_exclusive.
Ground evidence strictly in directly visible actors, objects, locations, and state transitions inside
that exact segment; never invent objects or actions that are not clearly visible.
If a segment consists mainly of idle waiting, empty walking/transitions, or has no listed workflow
activity predominating, choose 'Not specified' (when present in allowed_labels) rather than guessing.
Return ONLY the JSON object specified by the response schema, with label matching an exact string from
allowed_labels and no markdown or commentary.
"""


def build_batch_prompt(*, allowed_labels=None, process_context=None, include_alternatives=False):
    canonical = normalize_allowed_labels(allowed_labels)
    prompt = _CLOSED_SET_PROMPT if canonical is not None else _PROMPT
    if canonical is not None:
        prompt += 'ALLOWED LABELS (choose ONLY exact strings from this list): ' + json.dumps(list(canonical)) + '\n'
    if include_alternatives:
        prompt += (
            'For each segment, also populate alternatives with up to 2 concise plausible alternative '
            'activity labels ordered by plausibility (excluding the primary label; empty array if none).\n'
        )
    if process_context and str(process_context).strip():
        prompt += 'PROCESS CONTEXT: ' + ' '.join(str(process_context).split()) + '\n'
    return prompt


def segment_boundaries(segments):
    """Use stable 1-based GUI IDs; repeated cluster IDs remain separate segments."""
    if not segments:
        raise ValueError('Suggest All requires at least one segment')
    records, seen, previous_end = [], set(), -1
    for index, segment in enumerate(segments):
        values = (segment.get('segment_id', index + 1), segment['start_frame'], segment['end_frame'])
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
            raise ValueError('Segment IDs and frame boundaries must be integers')
        identifier, start, end = map(int, values)
        if identifier < 1 or identifier in seen or start <= previous_end or end < start:
            raise ValueError('Segment IDs must be unique and positive; boundaries must be ordered and nonoverlapping')
        records.append(dict(segment_id=identifier, start_frame=start, end_frame=end))
        seen.add(identifier)
        previous_end = end
    return records


def _schema(records, *, allowed_labels=None, include_alternatives=False):
    item = build_activity_schema(allowed_labels=allowed_labels, include_alternatives=include_alternatives)
    item['properties']['segment_id'] = {'type': 'integer', 'enum': [r['segment_id'] for r in records]}
    item['required'].append('segment_id')
    return {'type': 'object', 'properties': {'segments': {'type': 'array', 'items': item,
            'minItems': len(records), 'maxItems': len(records)}},
            'required': ['segments'], 'additionalProperties': False}


def _generation_config(model, types, records, *, allowed_labels=None, temperature=None, include_alternatives=False):
    temp = _validate_temperature(temperature, _DEFAULT_TEMPERATURE)
    per_segment_tokens = 320 if include_alternatives else 256
    return generation_config(model, types, dict(temperature=temp,
        max_output_tokens=min(65536, max(2048, per_segment_tokens * len(records) + 1024))),
        _schema(records, allowed_labels=allowed_labels, include_alternatives=include_alternatives))


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Duplicate JSON field')
        result[name] = value
    return result


def _validate_response(response, records, model, *, allowed_labels=None, include_alternatives=False):
    """Validate the complete batch atomically; never accept a partial ID map."""
    canonical_allowed = normalize_allowed_labels(allowed_labels)
    item_schema = build_activity_schema(allowed_labels=canonical_allowed, include_alternatives=include_alternatives)
    expected_item_fields = set(item_schema['required']) | {'segment_id'}
    metadata = _response_metadata(response)
    if (metadata['blocked'] or metadata['truncated'] or
            any(reason not in (None, 'STOP', 'FINISH_REASON_UNSPECIFIED')
                for reason in metadata['finish_reasons'])):
        raise InvalidResponseError('Batch response blocked, truncated or unfinished')
    try:
        text = response.text
        payload = json.loads(text, object_pairs_hook=_unique_object)
    except (AttributeError, ValueError, TypeError):
        raise InvalidResponseError('Batch response must contain valid JSON') from None
    if redact_text(text, None) != text:
        raise InvalidResponseError('Batch response contains credential-like content')
    if not isinstance(payload, dict) or set(payload) != {'segments'} or not isinstance(payload['segments'], list):
        raise InvalidResponseError('Batch response must contain a segments array')
    expected = {record['segment_id'] for record in records}
    if len(payload['segments']) != len(expected):
        raise InvalidResponseError('Batch response must contain one label for every segment ID')
    labels = {}
    for item in payload['segments']:
        if not isinstance(item, dict) or set(item) != expected_item_fields:
            raise InvalidResponseError('Batch segment fields do not match the declared schema')
        identifier = item['segment_id']
        if type(identifier) is not int or identifier not in expected or identifier in labels:
            raise InvalidResponseError('Batch response contains a duplicate, unknown or invalid segment ID')
        activity = {key: value for key, value in item.items() if key != 'segment_id'}
        labels[identifier] = _clean_label(SimpleNamespace(text=json.dumps(activity)), model=model,
                                          allowed_labels=canonical_allowed,
                                          include_alternatives=include_alternatives)
    if set(labels) != expected:
        raise InvalidResponseError('Batch response is missing segment IDs')
    return labels, payload


def _video_identity(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return dict(sha256=digest.hexdigest(), size=path.stat().st_size)


def _video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot read video metadata for Suggest All')
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not all(math.isfinite(value) and value > 0 for value in (fps, count)):
            raise ValueError('Suggest All requires valid video FPS and frame count')
        return float(fps), int(count)
    finally:
        cap.release()


def suggest_all_activities(video_path, segments, *, cache_dir=None, on_daily_quota=None,
                           progress=None, stats=None, on_upload=None,
                           allowed_labels=None, process_context=None, temperature=None,
                           include_alternatives=False,
                           force_refresh: bool = False, refresh_suggestions: bool = False):
    """Return {segment_id: suggested label} (or {segment_id: {'label', 'alternatives'}} when include_alternatives=True).

    Run on a worker. A cold batch makes one generation request for all segments;
    only shared transient retries or a user-approved quota recovery may replay it.
    Oversized/unsupported media fail without splitting into per-segment requests.
    """
    canonical_allowed = normalize_allowed_labels(allowed_labels)
    effective_temp = _validate_temperature(temperature, _DEFAULT_TEMPERATURE)
    bypass_cache = bool(force_refresh or refresh_suggestions)
    if get_provider('label') == 'twelvelabs':
        return _suggest_pegasus_batch(video_path, segments, cache_dir, on_daily_quota,
                                      progress, stats, on_upload,
                                      allowed_labels=canonical_allowed,
                                      process_context=process_context,
                                      temperature=effective_temp,
                                      include_alternatives=include_alternatives,
                                      force_refresh=bypass_cache)
    from google.genai import types
    notify = progress or (lambda message: None)
    report = stats if stats is not None else {}
    report.update(api_calls=0, cache_hit=False)
    records = segment_boundaries(segments)
    path = Path(video_path)
    model = get_model('label')
    prompt = build_batch_prompt(
        allowed_labels=canonical_allowed,
        process_context=process_context,
        include_alternatives=include_alternatives,
    )
    if canonical_allowed is None and temperature is None and not include_alternatives:
        config = _generation_config(model, types, records)
    else:
        config = _generation_config(model, types, records, allowed_labels=canonical_allowed,
                                    temperature=effective_temp, include_alternatives=include_alternatives)
    notify('Refreshing batch suggestions (bypassing local cache)...' if bypass_cache else 'Checking the batch suggestion cache...')
    identity = _video_identity(path)
    cache_input = dict(version=_VERSION, video=identity, boundaries=records,
        model=model, prompt=prompt, generation=config.model_dump(mode='json', exclude_none=True),
        allowed_labels=list(canonical_allowed) if canonical_allowed else None,
        process_context=process_context, include_alternatives=bool(include_alternatives),
        media=dict(mode='full_video_inline', sample_fps=_VIDEO_SAMPLE_FPS,
                   mime_type=_MIME_TYPES.get(path.suffix.lower())))
    key = hashlib.sha256(json.dumps(cache_input, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir) if cache_dir is not None else _CACHE_DIR
    cached = directory / f'{key}.json'
    if not bypass_cache:
        try:
            entry = json.loads(cached.read_text(encoding='utf-8'))
            if entry['key'] == key and entry['complete'] is True:
                raw = json.dumps(entry['response'], sort_keys=True)
                if entry['sha256'] == hashlib.sha256(raw.encode()).hexdigest():
                    labels, _ = _validate_response(SimpleNamespace(text=raw), records, model,
                                                   allowed_labels=canonical_allowed,
                                                   include_alternatives=include_alternatives)
                    report['cache_hit'] = True
                    notify('Batch suggestions loaded from cache; review before committing.')
                    return labels
        except (OSError, KeyError, ValueError, TypeError, InvalidResponseError):
            pass  # Corrupt/incomplete entries never become partial suggestions.
    mime_type = _MIME_TYPES.get(path.suffix.lower())
    if mime_type is None:
        raise ValueError('Suggest All does not support this video container; use individual suggestions or a supported video')
    if identity['size'] > _MAX_VIDEO_BYTES:
        raise ValueError('Suggest All inline video limit is 64 MiB. Use individual suggestions or a smaller video; no batch request sent')
    fps, frame_count = _video_info(path)
    if records[-1]['end_frame'] >= frame_count:
        raise ValueError('Segment boundary extends beyond the current video')
    timeline = [dict(record, start_seconds=record['start_frame'] / fps,
                     end_seconds_exclusive=(record['end_frame'] + 1) / fps) for record in records]
    manifest = json.dumps(dict(fps=fps, frame_count=frame_count, segments=timeline))
    if len((prompt + manifest).encode()) > _MAX_TEXT_BYTES:
        raise ValueError('Too many segment boundaries for one safe inline request')
    notify(f'Preparing one request for all {len(records)} segments...')
    media = path.read_bytes()
    if len(media) != identity['size'] or hashlib.sha256(media).hexdigest() != identity['sha256']:
        raise ValueError('Video changed while preparing Suggest All; retry explicitly')
    parts = [types.Part(text=prompt), types.Part(text=manifest),
             types.Part(inline_data=types.Blob(data=media, mime_type=mime_type),
                        video_metadata=types.VideoMetadata(fps=_VIDEO_SAMPLE_FPS))]
    credential = resolve_credential()
    notify(f'Generating {len(records)} segment labels in one batch...')
    try:
        with RequestSession(credential, on_daily_quota, factory=create_client) as client:
            response = generate_with_retry(client, dict(model=model,
                contents=types.Content(parts=parts), config=config), progress=notify, stats=report)
    except Exception as error:
        raise RuntimeError('Suggest All failed: ' + redact_text(error, 300)) from None
    labels, payload = _validate_response(response, records, model,
                                         allowed_labels=canonical_allowed,
                                         include_alternatives=include_alternatives)
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, sort_keys=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                prefix=f'{key}_', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(dict(key=key, complete=True, response=payload,
                           sha256=hashlib.sha256(raw.encode()).hexdigest()), stream)
        os.replace(temporary, cached)
    except OSError:
        notify('Batch suggestions ready; cache could not be saved. Review remains available.')
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return labels


def _suggest_pegasus_batch(video_path, segments, cache_dir, on_daily_quota, progress, stats, on_upload,
                           *, allowed_labels=None, process_context=None, temperature=_DEFAULT_TEMPERATURE,
                           include_alternatives=False, force_refresh=False):
    from twelvelabs_provider import video_metadata, timeline, generation_settings
    records = segment_boundaries(segments)
    metadata = video_metadata(video_path)
    manifest = dict(video=metadata, segments=timeline(records, metadata))
    base_prompt = build_batch_prompt(
        allowed_labels=allowed_labels,
        process_context=process_context,
        include_alternatives=include_alternatives,
    )
    prompt = base_prompt + '\n' + json.dumps(manifest)
    report = stats if stats is not None else {}
    report.update(api_calls=0, cache_hit=False)
    root = Path(cache_dir) / 'twelvelabs' if cache_dir is not None else None
    adapter = create_adapter('label', cache_dir=root, on_daily_quota=on_daily_quota,
                             on_upload=on_upload, progress=progress, stats=report)
    per_segment_tokens = 320 if include_alternatives else 256
    schema = _schema(records, allowed_labels=allowed_labels, include_alternatives=include_alternatives)
    try:
        return adapter.cached_analysis('batch', video_path, prompt, schema,
            generation_settings(min(65536, max(2048, per_segment_tokens * len(records) + 1024)),
                                temperature=temperature),
            lambda response: _validate_response(response, records, adapter.model,
                                                allowed_labels=allowed_labels,
                                                include_alternatives=include_alternatives)[0],
            inputs=dict(records=records, allowed_labels=list(allowed_labels) if allowed_labels else None,
                        process_context=process_context, include_alternatives=bool(include_alternatives)),
            force_refresh=force_refresh)
    finally:
        adapter.close()
