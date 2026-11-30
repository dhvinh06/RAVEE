"""Offline Phase 2A upgrade tests (0 API calls, mocked SDK/cv2/ffprobe only).

Verifies all 5 Phase 2A requirements:
1. API-key 12-char SHA-256 namespace isolation for TwelveLabs asset_id cache (never stores raw key).
2. OpenCV header-only fallback when ffprobe is missing on PATH so Pegasus uses bounded [start_time, end_time].
3. Closed-set JSON schema enum + exact preservation of 'Chat' and 'Check-Out asset to user' + batch temperature=0.0.
4. Open-vocab 1..10 word validator + alternatives list (max 2) when include_alternatives=True.
5. Complete removal of legacy bow_action / tie_new / tighten_existing / adjust_existing from prompts & schemas.
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import batch_label_suggester as batch
import gemini_runtime as runtime
import label_suggester as labels
import twelvelabs_provider as tl


SOLVE4X_LABELS = [
    'Chat',
    'Check asset quality',
    'Check-Out asset to user',
    'Enter room',
    'Handover asset to user',
    'Leave room',
    'Pick asset from warehouse',
    'Not specified',
]


def _sdk_resp(obj):
    return SimpleNamespace(data=json.dumps(obj), finish_reason='stop', error=None)


class Phase2AUpgradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='ravee_phase2a_')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / 'solve4x_clip.mp4'
        self.video.write_bytes(b'synthetic-video-payload-for-offline-tests')
        self.cache = self.root / 'tl_cache'
        self.config = {
            'TWELVELABS_API_KEY': 'tlk_test_account_alpha_secret',
            'TWELVELABS_MODEL': 'pegasus1.6',
            'RAVEE_LABEL_PROVIDER': 'twelvelabs',
            'RAVEE_AGGREGATION_PROVIDER': 'twelvelabs',
        }
        self.client = Mock()
        self.assets = {}

        def _create_asset(**kwargs):
            asset_id = f'asset-{len(self.assets) + 1}'
            rec = SimpleNamespace(
                id=asset_id,
                status='ready',
                user_metadata=json.loads(kwargs['user_metadata']),
            )
            self.assets[asset_id] = rec
            return rec

        self.client.assets.create.side_effect = _create_asset
        self.client.assets.retrieve.side_effect = lambda aid, **_: self.assets[aid]
        self.factory = Mock(return_value=self.client)

        sdk = ModuleType('twelvelabs')
        sdk.TwelveLabs = Mock(return_value=self.client)
        types_mod = ModuleType('twelvelabs.types')
        types_mod.VideoContext_AssetId = lambda **kw: SimpleNamespace(**kw)
        types_mod.SyncResponseFormat = lambda **kw: SimpleNamespace(**kw)

        for target, attr, repl in (
            (runtime, 'configuration', Mock(return_value=self.config)),
            (tl, 'configuration', Mock(return_value=self.config)),
            (tl, 'create_client', self.factory),
            (tl, '_CACHE_DIR', self.cache),
            (tl.time, 'sleep', Mock()),
        ):
            p = patch.object(target, attr, repl)
            p.start()
            self.addCleanup(p.stop)
        p_mod = patch.dict(sys.modules, {'twelvelabs': sdk, 'twelvelabs.types': types_mod})
        p_mod.start()
        self.addCleanup(p_mod.stop)

    # 1. API-key 12-char SHA-256 cache namespace isolation (no raw key stored)
    def test_asset_cache_key_changes_with_api_key_and_never_stores_raw_key(self):
        identity = tl.video_identity(self.video)

        # Drop a legacy flat cache file in assets/ to verify zero collision
        assets_dir = self.cache / 'assets'
        assets_dir.mkdir(parents=True, exist_ok=True)
        legacy_file = assets_dir / ('0' * 64 + '.json')
        legacy_file.write_text(json.dumps({'asset_id': 'stale-legacy'}), encoding='utf-8')

        key_a = 'tlk_test_account_alpha_secret'
        key_b = 'tlk_test_account_beta_secret'
        ns_a = hashlib.sha256(key_a.encode('utf-8')).hexdigest()[:12]
        ns_b = hashlib.sha256(key_b.encode('utf-8')).hexdigest()[:12]
        self.assertNotEqual(ns_a, ns_b)

        self.config['TWELVELABS_API_KEY'] = key_a
        adapter_a = tl.TwelveLabsAdapter(cache_dir=self.cache)
        path_a = adapter_a.asset_cache_path(identity)
        aid_a = adapter_a.asset(self.video, identity)
        self.assertTrue(path_a.name.startswith(ns_a + '_'))

        self.config['TWELVELABS_API_KEY'] = key_b
        adapter_b = tl.TwelveLabsAdapter(cache_dir=self.cache)
        path_b = adapter_b.asset_cache_path(identity)
        aid_b = adapter_b.asset(self.video, identity)
        self.assertTrue(path_b.name.startswith(ns_b + '_'))

        self.assertNotEqual(path_a, path_b)
        self.assertNotEqual(aid_a, aid_b)
        self.assertEqual(self.client.assets.create.call_count, 2)
        self.client.assets.retrieve.assert_not_called()

        # Verify raw keys NEVER appear in any filename or file content on disk
        for f in assets_dir.glob('*.json'):
            content = f.read_text(encoding='utf-8')
            self.assertNotIn(key_a, f.name)
            self.assertNotIn(key_b, f.name)
            self.assertNotIn(key_a, content)
            self.assertNotIn(key_b, content)

    # 2. Missing ffprobe falls back to header-only cv2.VideoCapture -> bounded Pegasus window
    def test_missing_ffprobe_falls_back_to_cv2_and_enables_windowed_analyze(self):
        cap = Mock()
        cap.isOpened.return_value = True
        props = {
            tl.cv2.CAP_PROP_FPS: 15.0,
            tl.cv2.CAP_PROP_FRAME_COUNT: 900,
            tl.cv2.CAP_PROP_FRAME_WIDTH: 1280,
            tl.cv2.CAP_PROP_FRAME_HEIGHT: 720,
        }
        cap.get.side_effect = lambda p: props[p]

        self.client.analyze.return_value = _sdk_resp({
            'label': 'Check asset quality',
            'evidence': 'Operator inspects the laptop screen and chassis at the desk.',
            'uncertainty': 'low',
            'target_visible': True,
        })

        with patch.object(tl.shutil, 'which', return_value=None), \
             patch.object(tl.cv2, 'VideoCapture', return_value=cap):
            meta = tl.video_metadata(self.video)
            self.assertEqual(meta['fps'], 15.0)
            self.assertEqual(meta['frame_count'], 900)
            self.assertEqual(meta['duration'], 60.0)
            self.assertEqual(meta['start_time'], 0.0)
            cap.read.assert_not_called()

            result = labels.suggest_activity(self.video, 150, 299)
            self.assertEqual(result, 'Check asset quality')
            req = self.client.analyze.call_args.kwargs
            # Segment is [10.0s, 20.0s), default ±3s context -> [7.0s, 23.0s]
            self.assertAlmostEqual(req['start_time'], 7.0)
            self.assertAlmostEqual(req['end_time'], 23.0)

        # When both ffprobe and cv2 fail, _container_start_time returns None safely
        bad_cap = Mock()
        bad_cap.isOpened.return_value = False
        with patch.object(tl.shutil, 'which', return_value=None), \
             patch.object(tl.cv2, 'VideoCapture', return_value=bad_cap):
            self.assertIsNone(tl._container_start_time(self.video))

    # 3. Closed-set JSON schema enum + preserves 'Chat' and 'Check-Out asset to user' + batch temperature=0.0
    def test_closed_set_enum_preserves_exact_solve4x_labels_and_default_temp_zero(self):
        records = [
            {'segment_id': 1, 'start_frame': 1, 'end_frame': 149},
            {'segment_id': 2, 'start_frame': 150, 'end_frame': 299},
            {'segment_id': 3, 'start_frame': 300, 'end_frame': 449},
        ]
        meta = dict(fps=15.0, frame_count=450, duration=30.0, width=1280, height=720, start_time=0.0)
        self.client.analyze.return_value = _sdk_resp({
            'segments': [
                {
                    'segment_id': 1,
                    'label': 'Chat',
                    'evidence': 'Client and IT staff talk at the desk.',
                    'uncertainty': 'low',
                    'target_visible': True,
                },
                {
                    'segment_id': 2,
                    'label': 'Check-Out asset to user',
                    'evidence': 'Staff registers laptop checkout on workstation.',
                    'uncertainty': 'low',
                    'target_visible': True,
                },
                {
                    'segment_id': 3,
                    'label': 'Not specified',
                    'evidence': 'Empty room waiting interval.',
                    'uncertainty': 'high',
                    'target_visible': False,
                },
            ]
        })

        with patch.object(tl, 'video_metadata', return_value=meta):
            res = batch.suggest_all_activities(
                self.video,
                records,
                allowed_labels=SOLVE4X_LABELS,
                process_context='IT asset disbursement office workflow',
            )

        self.assertEqual(res, {1: 'Chat', 2: 'Check-Out asset to user', 3: 'Not specified'})
        req = self.client.analyze.call_args.kwargs
        self.assertEqual(req['temperature'], 0.0)
        self.assertIn('IT asset disbursement office workflow', req['prompt'])
        item_schema = req['response_format'].json_schema['properties']['segments']['items']
        self.assertEqual(item_schema['properties']['label']['enum'], SOLVE4X_LABELS)
        self.assertNotIn('bow_action', item_schema['properties'])

        # Case-insensitive canonical lookup in _clean_label preserves exact Solve4X strings
        for raw_lbl, expected in (('chat', 'Chat'), ('check-out asset to user', 'Check-Out asset to user')):
            resp = SimpleNamespace(text=json.dumps({
                'label': raw_lbl,
                'evidence': 'Visible inside the segment.',
                'uncertainty': 'low',
                'target_visible': True,
            }))
            self.assertEqual(
                labels._clean_label(resp, model='pegasus1.6', allowed_labels=SOLVE4X_LABELS),
                expected,
            )

        # Reject out-of-enum label in closed-set mode
        bad = SimpleNamespace(text=json.dumps({
            'label': 'Typing on laptop',
            'evidence': 'Typing visible.',
            'uncertainty': 'low',
            'target_visible': True,
        }))
        with self.assertRaises(labels.ActivityResponseError):
            labels._clean_label(bad, model='pegasus1.6', allowed_labels=SOLVE4X_LABELS)

    # 4. Open-vocab accepts 1..10 words & returns alternatives when include_alternatives=True
    def test_open_vocab_word_limits_and_alternatives_mode(self):
        # 1 word and 8 words (which failed in B0!) and 10 words must all pass
        for raw_lbl, expected in (
            ('Chat.', 'Chat'),
            ('Sitting down at desk and typing on laptop', 'Sitting down at desk and typing on laptop'),
            ('One two three four five six seven eight nine ten', 'One two three four five six seven eight nine ten'),
        ):
            resp = SimpleNamespace(text=json.dumps({
                'label': raw_lbl,
                'evidence': 'Clearly visible inside the target interval.',
                'uncertainty': 'low',
                'target_visible': True,
            }))
            self.assertEqual(labels._clean_label(resp, model='pegasus1.6'), expected)

        # 11 words must fail
        too_long = SimpleNamespace(text=json.dumps({
            'label': 'One two three four five six seven eight nine ten eleven',
            'evidence': 'Clearly visible.',
            'uncertainty': 'low',
            'target_visible': True,
        }))
        with self.assertRaises(labels.ActivityResponseError):
            labels._clean_label(too_long, model='pegasus1.6')

        # include_alternatives=True in batch mode
        records = [{'segment_id': 1, 'start_frame': 1, 'end_frame': 149}]
        meta = dict(fps=15.0, frame_count=150, duration=10.0, width=1280, height=720, start_time=0.0)
        self.client.analyze.return_value = _sdk_resp({
            'segments': [{
                'segment_id': 1,
                'label': 'Check out laptop',
                'alternatives': ['Register asset on computer', 'Configure workstation laptop'],
                'evidence': 'Operator logs the laptop details at the desk.',
                'uncertainty': 'low',
                'target_visible': True,
            }]
        })
        with patch.object(tl, 'video_metadata', return_value=meta):
            res = batch.suggest_all_activities(
                self.video,
                records,
                temperature=0.2,
                include_alternatives=True,
            )
        self.assertEqual(res[1], {
            'label': 'Check out laptop',
            'alternatives': ['Register asset on computer', 'Configure workstation laptop'],
        })
        req = self.client.analyze.call_args.kwargs
        self.assertEqual(req['temperature'], 0.2)
        item_schema = req['response_format'].json_schema['properties']['segments']['items']
        self.assertIn('alternatives', item_schema['properties'])
        self.assertIn('alternatives', item_schema['required'])

    # 5. Zero legacy bow_action / tie_new / tighten_existing / adjust_existing in prompts & schemas
    def test_no_legacy_bow_action_in_prompts_or_schemas(self):
        legacy_terms = ('bow_action', 'tie_new', 'tighten_existing', 'adjust_existing', 'tie ribbon bow')
        prompts = [
            labels.build_individual_prompt(),
            labels.build_individual_prompt(allowed_labels=SOLVE4X_LABELS, process_context='Office workflow'),
            batch.build_batch_prompt(),
            batch.build_batch_prompt(allowed_labels=SOLVE4X_LABELS, process_context='Office workflow', include_alternatives=True),
        ]
        for text in prompts:
            low = text.lower()
            for term in legacy_terms:
                self.assertNotIn(term, low)
        schemas = [
            labels.build_activity_schema(),
            labels.build_activity_schema(allowed_labels=SOLVE4X_LABELS),
            labels.build_activity_schema(include_alternatives=True),
            batch._schema([{'segment_id': 1, 'start_frame': 0, 'end_frame': 14}]),
        ]
        for schema in schemas:
            dumped = json.dumps(schema).lower()
            for term in legacy_terms:
                self.assertNotIn(term, dumped)


if __name__ == '__main__':
    unittest.main()
