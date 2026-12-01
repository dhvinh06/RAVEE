"""Offline tests for Label Suggester Refresh (individual & batch, Gemini & TwelveLabs, GUI)."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from threading import Event, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import batch_label_suggester as batch
import gemini_runtime as runtime
import label_suggester as labels
import twelvelabs_provider as tl
from gui import gui_elements as gui
from tests.test_batch_label_suggestions import BatchFixture, boundaries, payload, response
from tests.test_process_model_and_labels_v3 import capture as mock_capture, response as v3_response
from tests.test_quota_recovery import Desktop, Failure as GeminiFailure, owner
from tests.test_twelvelabs_provider import Failure as TlFailure, PegasusFixture, activity, sdk_response


def refreshed_payload(records, prefix='Refreshed object'):
    return {'segments': [dict(segment_id=r['segment_id'], label=f'{prefix} {r["segment_id"]}',
        evidence='Fresh visual evidence inside this exact segment.', uncertainty='low',
        target_visible=True) for r in records]}


def refreshed_response(records, prefix='Refreshed object'):
    return SimpleNamespace(text=json.dumps(refreshed_payload(records, prefix=prefix)))


class GeminiBackendRefreshTests(BatchFixture):
    def test_batch_force_refresh_bypasses_cache_overwrites_on_success_and_preserves_on_error(self):
        # 1. Cold call populates cache.
        stats = {}
        first = self.suggest(stats=stats)
        self.assertEqual(first[1], 'Move object 1')
        self.assertEqual(stats['api_calls'], 1)
        self.assertFalse(stats['cache_hit'])
        cache_files = list(self.cache.glob('*.json'))
        self.assertEqual(len(cache_files), 1)
        initial_bytes = cache_files[0].read_bytes()

        # 2. Normal call (force_refresh=False) hits cache with 0 API calls.
        self.create_client.reset_mock()
        stats = {}
        self.assertEqual(self.suggest(stats=stats, force_refresh=False), first)
        self.assertEqual(stats['api_calls'], 0)
        self.assertTrue(stats['cache_hit'])
        self.create_client.assert_not_called()

        # 3. force_refresh=True when provider fails: bypasses cache, raises, preserves old cache untouched.
        self.raw.models.generate_content.side_effect = RuntimeError('provider error')
        with self.assertRaisesRegex(RuntimeError, 'Suggest All failed'):
            self.suggest(force_refresh=True)
        self.assertEqual(cache_files[0].read_bytes(), initial_bytes)

        # 4. force_refresh=True when provider returns invalid response: preserves old cache untouched.
        bad = payload(self.records)
        bad['segments'].pop()
        self.raw.models.generate_content.side_effect = None
        self.raw.models.generate_content.return_value = SimpleNamespace(text=json.dumps(bad))
        with self.assertRaises(runtime.InvalidResponseError):
            self.suggest(force_refresh=True)
        self.assertEqual(cache_files[0].read_bytes(), initial_bytes)

        # 5. Old cache is still valid and hit on normal call after failed refreshes.
        self.create_client.reset_mock()
        stats = {}
        self.assertEqual(self.suggest(stats=stats), first)
        self.assertTrue(stats['cache_hit'])
        self.assertEqual(stats['api_calls'], 0)
        self.create_client.assert_not_called()

        # 6. force_refresh=True when provider succeeds: overwrites cache with new result.
        self.raw.models.generate_content.return_value = refreshed_response(self.records)
        stats = {}
        second = self.suggest(stats=stats, force_refresh=True)
        self.assertEqual(second[1], 'Refreshed object 1')
        self.assertEqual(stats['api_calls'], 1)
        self.assertFalse(stats['cache_hit'])
        self.assertNotEqual(cache_files[0].read_bytes(), initial_bytes)

        # 7. Subsequent normal call hits updated cache with 0 API calls.
        self.create_client.reset_mock()
        stats = {}
        self.assertEqual(self.suggest(stats=stats), second)
        self.assertTrue(stats['cache_hit'])
        self.assertEqual(stats['api_calls'], 0)
        self.create_client.assert_not_called()

    def test_batch_refresh_suggestions_alias_matches_semantic_aggregation_convention(self):
        self.suggest()
        self.raw.models.generate_content.return_value = refreshed_response(self.records, prefix='Aliased object')
        stats = {}
        result = self.suggest(stats=stats, refresh_suggestions=True)
        self.assertEqual(result[1], 'Aliased object 1')
        self.assertEqual(stats['api_calls'], 1)
        self.assertFalse(stats['cache_hit'])

    def test_individual_gemini_accepts_force_refresh_and_refresh_suggestions_backward_compatibly(self):
        raw = Mock()
        raw.models.generate_content.side_effect = [
            v3_response(label='Position bracket'),
            v3_response(label='Tighten bracket'),
            v3_response(label='Inspect bracket'),
        ]
        with patch.object(labels, 'create_client', side_effect=lambda credential: owner(raw)), \
             patch.object(labels.cv2, 'VideoCapture', side_effect=lambda _: mock_capture()), \
             patch.object(labels, '_make_clip', return_value=b'synthetic clip'):
            self.assertEqual(labels.suggest_activity('synthetic.avi', 0, 14), 'Position bracket')
            self.assertEqual(labels.suggest_activity('synthetic.avi', 0, 14, force_refresh=True), 'Tighten bracket')
            self.assertEqual(labels.suggest_activity('synthetic.avi', 0, 14, refresh_suggestions=True), 'Inspect bracket')
        self.assertEqual(raw.models.generate_content.call_count, 3)


class TwelveLabsRefreshAndAssetReuseTests(PegasusFixture):
    def test_individual_force_refresh_bypasses_response_cache_preserves_on_error_and_reuses_asset(self):
        # 1. Cold call uploads asset once and caches individual response.
        first = labels.suggest_activity(self.video, 0, 14)
        self.assertEqual(first, 'Move object')
        self.factory.assert_called_once()
        self.client.assets.create.assert_called_once()
        self.client.analyze.assert_called_once()
        self.assertEqual(len(self.assets), 1)
        cache_files = list((tl._CACHE_DIR / 'individual').glob('*.json'))
        asset_files = list((tl._CACHE_DIR / 'assets').glob('*.json'))
        self.assertEqual(len(cache_files), 1)
        self.assertEqual(len(asset_files), 1)
        initial_response_bytes = cache_files[0].read_bytes()
        initial_asset_bytes = asset_files[0].read_bytes()

        # 2. Normal call (force_refresh=False) hits local response cache (0 new SDK calls).
        self.assertEqual(labels.suggest_activity(self.video, 0, 14, force_refresh=False), 'Move object')
        self.factory.assert_called_once()
        self.client.analyze.assert_called_once()
        self.client.assets.create.assert_called_once()

        # 3. force_refresh=True with API error: bypasses response cache, reuses asset, preserves old response cache.
        prev_factory = self.factory.call_count
        prev_analyze = self.client.analyze.call_count
        self.client.analyze.side_effect = TlFailure(503)
        with self.assertRaises(tl.TwelveLabsError):
            labels.suggest_activity(self.video, 0, 14, force_refresh=True)
        self.assertEqual(self.factory.call_count, prev_factory + 1)
        self.assertEqual(self.client.analyze.call_count, prev_analyze + 3)
        self.assertEqual(cache_files[0].read_bytes(), initial_response_bytes)
        self.assertEqual(asset_files[0].read_bytes(), initial_asset_bytes)
        self.client.assets.create.assert_called_once()  # Never re-uploaded!
        self.client.assets.retrieve.assert_called_once_with('asset-1', request_options=tl._REQUEST_OPTIONS)

        # 4. Subsequent normal call still hits intact old response cache (0 new SDK calls).
        prev_factory = self.factory.call_count
        prev_analyze = self.client.analyze.call_count
        self.assertEqual(labels.suggest_activity(self.video, 0, 14), 'Move object')
        self.assertEqual(self.factory.call_count, prev_factory)
        self.assertEqual(self.client.analyze.call_count, prev_analyze)

        # 5. force_refresh=True with fresh response: reuses asset_id, calls analyze again, overwrites response cache.
        self.client.analyze.side_effect = None
        fresh = dict(activity(), label='Tighten screw')
        self.client.analyze.return_value = sdk_response(fresh)
        prev_analyze = self.client.analyze.call_count
        prev_retrieve = self.client.assets.retrieve.call_count
        second = labels.suggest_activity(self.video, 0, 14, force_refresh=True)
        self.assertEqual(second, 'Tighten screw')
        self.assertEqual(self.client.analyze.call_count, prev_analyze + 1)
        self.client.assets.create.assert_called_once()  # Asset still NOT re-uploaded!
        self.assertEqual(self.client.assets.retrieve.call_count, prev_retrieve + 1)
        self.client.assets.retrieve.assert_called_with('asset-1', request_options=tl._REQUEST_OPTIONS)
        self.assertEqual(self.client.analyze.call_args.kwargs['video'].asset_id, 'asset-1')
        self.assertNotEqual(cache_files[0].read_bytes(), initial_response_bytes)
        self.assertEqual(asset_files[0].read_bytes(), initial_asset_bytes)

        # 6. Subsequent normal call hits the newly refreshed response cache (0 new SDK calls).
        prev_factory = self.factory.call_count
        prev_analyze = self.client.analyze.call_count
        self.assertEqual(labels.suggest_activity(self.video, 0, 14), 'Tighten screw')
        self.assertEqual(self.factory.call_count, prev_factory)
        self.assertEqual(self.client.analyze.call_count, prev_analyze)
        self.client.assets.create.assert_called_once()
        self.assertEqual(len(self.assets), 1)

    def test_batch_force_refresh_bypasses_response_cache_preserves_on_error_and_reuses_asset(self):
        records = boundaries(4)
        # 1. Cold batch uploads asset once and caches batch response.
        stats = {}
        first = self.batch(records, stats=stats)
        self.assertEqual(first[1], 'Move object 1')
        self.assertEqual(stats['api_calls'], 1)
        self.assertFalse(stats['cache_hit'])
        self.factory.assert_called_once()
        self.client.assets.create.assert_called_once()
        self.client.analyze.assert_called_once()
        self.assertEqual(len(self.assets), 1)
        cache_files = list((tl._CACHE_DIR / 'batch').glob('*.json'))
        asset_files = list((tl._CACHE_DIR / 'assets').glob('*.json'))
        self.assertEqual(len(cache_files), 1)
        self.assertEqual(len(asset_files), 1)
        initial_response_bytes = cache_files[0].read_bytes()
        initial_asset_bytes = asset_files[0].read_bytes()

        # 2. Normal batch call hits response cache (0 new SDK calls).
        stats = {}
        self.assertEqual(batch.suggest_all_activities(self.video, records, stats=stats), first)
        self.assertTrue(stats['cache_hit'])
        self.assertEqual(stats['api_calls'], 0)
        self.factory.assert_called_once()
        self.client.analyze.assert_called_once()
        self.client.assets.create.assert_called_once()

        # 3. force_refresh=True on provider error keeps old batch cache and asset cache intact.
        prev_factory = self.factory.call_count
        prev_analyze = self.client.analyze.call_count
        self.client.analyze.side_effect = TlFailure(503)
        with self.assertRaises(tl.TwelveLabsError):
            batch.suggest_all_activities(self.video, records, force_refresh=True)
        self.assertEqual(self.factory.call_count, prev_factory + 1)
        self.assertEqual(self.client.analyze.call_count, prev_analyze + 3)
        self.assertEqual(cache_files[0].read_bytes(), initial_response_bytes)
        self.assertEqual(asset_files[0].read_bytes(), initial_asset_bytes)
        self.client.assets.create.assert_called_once()  # Never re-uploaded!
        self.client.assets.retrieve.assert_called_once_with('asset-1', request_options=tl._REQUEST_OPTIONS)

        # 4. Normal call still reads preserved old batch cache (0 new SDK calls).
        prev_factory = self.factory.call_count
        prev_analyze = self.client.analyze.call_count
        stats = {}
        self.assertEqual(batch.suggest_all_activities(self.video, records, stats=stats), first)
        self.assertTrue(stats['cache_hit'])
        self.assertEqual(self.factory.call_count, prev_factory)
        self.assertEqual(self.client.analyze.call_count, prev_analyze)

        # 5. force_refresh=True on success reuses asset_id, calls analyze again, and overwrites batch cache.
        self.client.analyze.side_effect = None
        self.client.analyze.return_value = sdk_response(refreshed_payload(records))
        prev_analyze = self.client.analyze.call_count
        prev_retrieve = self.client.assets.retrieve.call_count
        stats = {}
        second = batch.suggest_all_activities(self.video, records, stats=stats, force_refresh=True)
        self.assertEqual(second[1], 'Refreshed object 1')
        self.assertFalse(stats['cache_hit'])
        self.assertEqual(stats['api_calls'], 1)
        self.assertEqual(self.client.analyze.call_count, prev_analyze + 1)
        self.client.assets.create.assert_called_once()  # Asset still NOT re-uploaded!
        self.assertEqual(self.client.assets.retrieve.call_count, prev_retrieve + 1)
        self.client.assets.retrieve.assert_called_with('asset-1', request_options=tl._REQUEST_OPTIONS)
        self.assertEqual(self.client.analyze.call_args.kwargs['video'].asset_id, 'asset-1')
        self.assertNotEqual(cache_files[0].read_bytes(), initial_response_bytes)
        self.assertEqual(asset_files[0].read_bytes(), initial_asset_bytes)

        # 6. Subsequent normal call hits updated batch cache (0 new SDK calls).
        prev_factory = self.factory.call_count
        prev_analyze = self.client.analyze.call_count
        stats = {}
        self.assertEqual(batch.suggest_all_activities(self.video, records, stats=stats), second)
        self.assertTrue(stats['cache_hit'])
        self.assertEqual(self.factory.call_count, prev_factory)
        self.assertEqual(self.client.analyze.call_count, prev_analyze)
        self.client.assets.create.assert_called_once()
        self.assertEqual(len(self.assets), 1)


class GuiRefreshTests(BatchFixture):
    def setUp(self):
        super().setUp()
        self.records = boundaries(3)
        self.raw.models.generate_content.return_value = response(self.records)

    @staticmethod
    def label_box(desktop):
        return next(w for w in desktop.widgets if w.kind == 'Combobox' and w.options.get('state') == 'normal')

    def finish_manually(self, desktop, count=3):
        entry = self.label_box(desktop)
        for identifier in range(1, count + 1):
            entry.value = f'Human segment {identifier}'
            desktop.find('Button', 'Commit & Finish' if identifier == count else 'Commit & Next').options['command']()

    def test_refresh_buttons_layout_pass_force_refresh_lock_state_and_preserve_on_error(self):
        desktop = Desktop()
        indiv_started, indiv_release = Event(), Event()
        batch_started, batch_release = Event(), Event()
        indiv_calls, batch_calls = [], []

        def fake_individual(video_path, start_frame, end_frame, **kwargs):
            self.assertNotEqual(current_thread().name, 'MainThread')
            indiv_calls.append((start_frame, end_frame, dict(kwargs)))
            if len(indiv_calls) == 2:
                indiv_started.set()
                if not indiv_release.wait(2):
                    raise AssertionError('GUI did not stay responsive during individual refresh')
                return 'Refreshed individual'
            if len(indiv_calls) == 3:
                raise RuntimeError('503 temporary individual failure')
            return 'Initial individual'

        def fake_batch(video_path, segs, **kwargs):
            self.assertNotEqual(current_thread().name, 'MainThread')
            batch_calls.append((deepcopy(segs), dict(kwargs)))
            if len(batch_calls) == 2:
                batch_started.set()
                if not batch_release.wait(2):
                    raise AssertionError('GUI did not stay responsive during batch refresh')
                return {1: 'Refreshed batch 1', 2: 'Refreshed batch 2', 3: 'Refreshed batch 3'}
            if len(batch_calls) == 3:
                raise RuntimeError('503 temporary batch failure')
            return {1: 'Initial batch 1', 2: 'Initial batch 2', 3: 'Initial batch 3'}

        def exercise():
            entry, tree = self.label_box(desktop), desktop.find('Treeview')
            suggest_btn = desktop.find('Button', 'Suggest label')
            suggest_all_btn = desktop.find('Button', 'Suggest All')
            refresh_btn = desktop.find('Button', 'Refresh label')
            refresh_all_btn = desktop.find('Button', 'Refresh All')

            # Layout check: row 0 has Suggest label + Suggest All; row 1 has Refresh label + Refresh All.
            self.assertEqual(suggest_btn.grid.call_args.kwargs['row'], 0)
            self.assertEqual(suggest_all_btn.grid.call_args.kwargs['row'], 0)
            self.assertEqual(refresh_btn.grid.call_args.kwargs['row'], 1)
            self.assertEqual(refresh_all_btn.grid.call_args.kwargs['row'], 1)
            self.assertEqual(refresh_btn.grid.call_args.kwargs['column'], 0)
            self.assertEqual(refresh_all_btn.grid.call_args.kwargs['column'], 1)
            self.assertEqual(refresh_btn.options['state'], 'normal')
            self.assertEqual(refresh_all_btn.options['state'], 'normal')

            # --- Individual Suggest -> Individual Refresh (busy lock + force_refresh=True + draft preserved) ---
            desktop.click('Suggest label')
            desktop.until(lambda: suggest_btn.options.get('text') == 'Use suggestion'
                          and suggest_btn.options['state'] == 'normal')
            self.assertEqual(indiv_calls[0][:2], (0, 14))
            self.assertIs(indiv_calls[0][2]['force_refresh'], False)
            self.assertIs(indiv_calls[0][2]['include_alternatives'], True)

            entry.value = 'User draft in progress'
            desktop.click('Refresh label')
            desktop.until(indiv_started.is_set)
            self.assertEqual(suggest_btn.options['state'], 'disabled')
            self.assertEqual(suggest_all_btn.options['state'], 'disabled')
            self.assertEqual(refresh_btn.options['state'], 'disabled')
            self.assertEqual(refresh_all_btn.options['state'], 'disabled')
            # Programmatic double clicks must be blocked while in flight.
            refresh_btn.options['command']()
            refresh_all_btn.options['command']()
            suggest_all_btn.options['command']()
            self.assertEqual(len(indiv_calls), 2)
            self.assertEqual(len(batch_calls), 0)
            indiv_release.set()
            desktop.until(lambda: refresh_btn.options['state'] == 'normal')
            self.assertEqual(indiv_calls[1][:2], (0, 14))
            self.assertIs(indiv_calls[1][2]['force_refresh'], True)
            self.assertIs(indiv_calls[1][2]['include_alternatives'], True)
            self.assertIn('on_daily_quota', indiv_calls[1][2])
            self.assertIn('on_upload', indiv_calls[1][2])
            # User draft and LABEL were never overwritten asynchronously.
            self.assertEqual(entry.value, 'User draft in progress')
            self.assertEqual(gui.LABEL, {})

            # Clicking Use suggestion now inserts the refreshed individual label.
            desktop.click('Use suggestion')
            self.assertEqual(entry.value, 'Refreshed individual')

            # --- Individual Refresh failure preserves previous suggestion and user draft ---
            entry.value = 'Draft before error'
            desktop.click('Refresh label')
            desktop.until(lambda: len(indiv_calls) == 3 and refresh_btn.options['state'] == 'normal')
            self.assertIs(indiv_calls[2][2]['force_refresh'], True)
            self.assertEqual(entry.value, 'Draft before error')
            self.assertEqual(suggest_btn.options['text'], 'Use suggestion')
            desktop.click('Use suggestion')
            self.assertEqual(entry.value, 'Refreshed individual')

            # --- Batch Suggest All -> Batch Refresh All (busy lock + force_refresh=True + draft preserved) ---
            entry.value = 'Draft before batch'
            desktop.click('Suggest All')
            desktop.until(lambda: len(batch_calls) == 1
                          and desktop.find('Button', 'Use batch suggestion').options['state'] == 'normal')
            self.assertIs(batch_calls[0][1]['force_refresh'], False)
            self.assertIs(batch_calls[0][1]['include_alternatives'], True)

            desktop.click('Refresh All')
            desktop.until(batch_started.is_set)
            self.assertEqual(suggest_btn.options['state'], 'disabled')
            self.assertEqual(suggest_all_btn.options['state'], 'disabled')
            self.assertEqual(refresh_btn.options['state'], 'disabled')
            self.assertEqual(refresh_all_btn.options['state'], 'disabled')
            refresh_btn.options['command']()
            refresh_all_btn.options['command']()
            self.assertEqual(len(batch_calls), 2)
            batch_release.set()
            desktop.until(lambda: refresh_all_btn.options['state'] == 'normal')
            self.assertIs(batch_calls[1][1]['force_refresh'], True)
            self.assertIs(batch_calls[1][1]['include_alternatives'], True)
            self.assertIn('on_daily_quota', batch_calls[1][1])
            self.assertIn('on_upload', batch_calls[1][1])
            self.assertEqual(entry.value, 'Draft before batch')
            latest = {call.args[0]: call.kwargs['values'] for call in tree.item.call_args_list}
            self.assertEqual(latest['0'][3], 'Refreshed batch 1')
            self.assertEqual(latest['2'][3], 'Refreshed batch 3')

            # --- Batch Refresh All failure preserves previous batch suggestions and user draft ---
            desktop.click('Refresh All')
            desktop.until(lambda: len(batch_calls) == 3 and refresh_all_btn.options['state'] == 'normal')
            self.assertIs(batch_calls[2][1]['force_refresh'], True)
            self.assertEqual(entry.value, 'Draft before batch')
            desktop.click('Use batch suggestion')
            self.assertEqual(entry.value, 'Refreshed batch 1')
            self.assertEqual(gui.LABEL, {})

            self.finish_manually(desktop, count=3)

        desktop.root.mainloop.side_effect = exercise
        try:
            with desktop.patch(gui), \
                 patch.object(gui, 'suggest_activity', side_effect=fake_individual), \
                 patch.object(gui, 'suggest_all_activities', side_effect=fake_batch):
                gui.label_video_clusters(str(self.video), self.records)
        finally:
            indiv_release.set()
            batch_release.set()

    def test_quota_manual_disables_refresh_buttons_and_cancel_reenables_them(self):
        for action in ('manual', 'cancel'):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                runtime._SESSION_CREDENTIAL_NAME = None
                self.cache = Path(directory) / 'cache'
                desktop = Desktop()
                self.raw.models.generate_content.side_effect = GeminiFailure(429, 'RequestsPerDay')
                original = batch.suggest_all_activities

                def exercise():
                    refresh_btn = desktop.find('Button', 'Refresh label')
                    refresh_all_btn = desktop.find('Button', 'Refresh All')
                    desktop.click('Refresh All')
                    desktop.until(lambda: any(w.kind == 'Toplevel' for w in desktop.widgets))
                    desktop.click('Continue manually' if action == 'manual' else 'Cancel')
                    desktop.until(lambda: any(w.kind == 'StringVar' and
                        w.value.startswith('Suggest All unavailable') for w in desktop.widgets))
                    expected_state = 'disabled' if action == 'manual' else 'normal'
                    self.assertEqual(refresh_btn.options['state'], expected_state)
                    self.assertEqual(refresh_all_btn.options['state'], expected_state)
                    if action == 'manual':
                        # Direct invocation stays blocked after Continue manually.
                        refresh_btn.options['command']()
                        refresh_all_btn.options['command']()
                        self.assertEqual(self.raw.models.generate_content.call_count, 1)
                    self.finish_manually(desktop, count=3)

                desktop.root.mainloop.side_effect = exercise
                self.raw.models.generate_content.reset_mock()
                with desktop.patch(gui), patch.object(gui, 'suggest_all_activities',
                        side_effect=lambda *a, **kw: original(*a, cache_dir=self.cache, **kw)):
                    gui.label_video_clusters(str(self.video), self.records)


class GuiComboboxAlternativesTests(BatchFixture):
    def setUp(self):
        super().setUp()
        self.records = boundaries(2)

    @staticmethod
    def label_box(desktop):
        return next(w for w in desktop.widgets if w.kind == 'Combobox' and w.options.get('state') == 'normal')

    def test_combobox_normal_state_autofills_top1_populates_alternatives_and_allows_free_typing(self):
        desktop = Desktop()
        indiv_kwargs = []
        batch_kwargs = []

        def fake_individual(video_path, start_frame, end_frame, **kwargs):
            indiv_kwargs.append(dict(kwargs))
            return {'label': 'Cut ribbon', 'alternatives': ['Trim ribbon', 'Measure ribbon']}

        def fake_batch(video_path, segs, **kwargs):
            batch_kwargs.append(dict(kwargs))
            return {
                1: {'label': 'Cut ribbon', 'alternatives': ['Snip ribbon', 'Hold ribbon']},
                2: {'label': 'Tie bow', 'alternatives': ['Tighten bow', 'Adjust bow']},
            }

        def exercise():
            # (a) label_entry is a Combobox with state='normal' and empty initial values.
            box = self.label_box(desktop)
            self.assertEqual(box.kind, 'Combobox')
            self.assertEqual(box.options['state'], 'normal')
            self.assertEqual(box.options['values'], [])
            self.assertIn('<<ComboboxSelected>>', box.bindings)
            self.assertIn('<KeyRelease>', box.bindings)

            # (b) Individual suggestion returns Top-1 + alternatives -> values=[top1, alt1, alt2], text=top1.
            desktop.click('Suggest label')
            desktop.until(lambda: box.get() == 'Cut ribbon')
            self.assertIs(indiv_kwargs[0]['include_alternatives'], True)
            self.assertEqual(box.options['values'], ['Cut ribbon', 'Trim ribbon', 'Measure ribbon'])
            self.assertEqual(box.get(), 'Cut ribbon')
            box.icursor.assert_called_with('end')
            self.assertEqual(gui.LABEL, {})  # Auto-fill never auto-commits.

            # Selecting an alternative from dropdown updates draft via <<ComboboxSelected>>.
            box.set('Trim ribbon')
            box.bindings['<<ComboboxSelected>>'](None)
            self.assertEqual(box.get(), 'Trim ribbon')
            self.assertEqual(gui.LABEL, {})

            # Clearing text to empty clears dropdown values so box behaves like plain entry.
            box.set('')
            box.bindings['<KeyRelease>'](None)
            self.assertEqual(box.options['values'], [])

            # (c) Free manual typing outside values returns exact user string and commits normally.
            box.set('Custom manual workflow step')
            box.bindings['<KeyRelease>'](None)
            self.assertEqual(box.get(), 'Custom manual workflow step')
            desktop.click('Commit & Next')
            self.assertEqual(gui.LABEL[1], 'Custom manual workflow step')

            # Batch suggestion populates segment 2 automatically with Top-1 + alternatives.
            desktop.click('Suggest All')
            desktop.until(lambda: box.get() == 'Tie bow')
            self.assertIs(batch_kwargs[0]['include_alternatives'], True)
            self.assertEqual(box.options['values'], ['Tie bow', 'Tighten bow', 'Adjust bow'])
            self.assertEqual(box.get(), 'Tie bow')
            desktop.click('Commit & Finish')
            self.assertEqual(gui.LABEL[2], 'Tie bow')

        desktop.root.mainloop.side_effect = exercise
        with desktop.patch(gui), \
             patch.object(gui, 'suggest_activity', side_effect=fake_individual), \
             patch.object(gui, 'suggest_all_activities', side_effect=fake_batch):
            gui.label_video_clusters(str(self.video), self.records)

        self.assertEqual(gui.LABEL, {1: 'Custom manual workflow step', 2: 'Tie bow'})


if __name__ == '__main__':
    unittest.main()
