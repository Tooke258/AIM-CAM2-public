from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2/'maixcam2_capture_app'), str(V2/'tools'),
                str(V2/'maixcam2_viewfinder_app'), str(V2/'maixcam2_glint_app')]
import capture_core as core
from material_dataset import MaterialDataset
from prepare_capture_app import prepare
from capture_ui import render, hit
from preview_core import Viewport
import capture_ui


def sample_metadata(roi, count):
    return dict(schema='aim-material-nv21-v1', state='incomplete', source_size=[1920, 1080],
                pixel_format='NV21', settings=core.validate_settings(dict(roi=roi)),
                stop_reason='user_stop', requested_duration_completed=False,
                timestamp_event='camera.read() return, not exposure')


class FakeClock:
    def __init__(self):
        self.now = 100_000_000

    def __call__(self):
        return self.now


class FakeCamera:
    def __init__(self, clock, job_getter, stop_after=3, fail_after=None, timeouts=False):
        self.clock, self.job_getter = clock, job_getter
        self.stop_after, self.fail_after, self.timeouts = stop_after, fail_after, timeouts
        self.raw = np.zeros((1620, 1920), np.uint8)
        self.controls = dict(fake=True)
        self.packets = []
        self.closed = False

    def drain(self, count):
        pass

    def read(self):
        if self.fail_after is not None and len(self.packets) >= self.fail_after:
            raise RuntimeError('injected camera failure')
        start = self.clock.now
        self.clock.now += 33_333_333
        if self.timeouts:
            return None
        self.raw.fill(len(self.packets)+1)
        packet = core.FramePacket(self.raw, self.raw, start, self.clock.now)
        self.packets.append(packet)
        if len(self.packets) >= self.stop_after:
            self.job_getter().stop()
        return packet

    def close(self):
        self.closed = True
        self.raw.fill(99)  # Saved frames must survive SDK buffer reuse/free.


class MaterialCaptureTests(unittest.TestCase):
    def test_memory_plan_and_full_width_roi(self):
        plan = core.make_plan(dict(roi=[0, 460, 1920, 260]), 2*1024*core.MIB)
        self.assertEqual(plan['frame_bytes'], 748800)
        self.assertEqual(plan['capacity'], 452)
        limited = core.make_plan(dict(roi=[0, 0, 1920, 1080], fps=60, seconds=60), 1024*core.MIB)
        self.assertTrue(limited['capacity_limited'])
        self.assertLessEqual(limited['allocated_bytes'], 512*core.MIB)
        self.assertGreaterEqual(limited['capacity'], 60)
        with self.assertRaises(ValueError):
            core.make_plan({}, 200*core.MIB)

    def test_settings_reject_invalid_modes_and_exposure(self):
        for values in [dict(roi=[1, 0, 100, 100]), dict(fps=120), dict(seconds=0),
                       dict(ram_mib=32), dict(fps=60, exposure_us=20000), dict(gain=True)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                core.validate_settings(values)

    def test_shared_roi_import_is_read_only_and_local_settings_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared, local = Path(tmp)/'shared.json', Path(tmp)/'local.json'
            shared.write_text('{"roi_x":0,"roi_y":460,"roi_w":1920,"roi_h":260,"future":42}')
            before = shared.read_bytes()
            settings, _ = core.load_settings(local, shared)
            self.assertEqual(settings['roi'], [0, 460, 1920, 260])
            core.atomic_json(local, dict(settings, roi=[400, 460, 1300, 260]))
            reloaded, _ = core.load_settings(local, shared)
            self.assertEqual(reloaded['roi'], [400, 460, 1300, 260])
            self.assertEqual(shared.read_bytes(), before)

    def test_raw_crop_matches_full_nv21_conversion_and_owns_pixels(self):
        rng = np.random.default_rng(42)
        raw = rng.integers(0, 256, size=(1620, 1920), dtype=np.uint8)
        for roi in ([0, 460, 1920, 260], [310, 410, 1300, 260], [1856, 1016, 64, 64]):
            x, y, w, h = roi
            target = np.empty((h*3//2, w), np.uint8)
            core.copy_nv21(raw, roi, target)
            expected = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)[y:y+h, x:x+w]
            np.testing.assert_array_equal(cv2.cvtColor(target, cv2.COLOR_YUV2BGR_NV21), expected)
            self.assertFalse(np.shares_memory(target, raw))
        with self.assertRaises(ValueError):
            core.copy_nv21(raw[:, ::2], [0, 0, 64, 64], np.empty((96, 64), np.uint8))

    def test_committed_session_roundtrip_and_damage_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            roi = [100, 200, 64, 64]
            pixels = np.arange(3*96*64, dtype=np.uint8).reshape(3, 96, 64)
            timing = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.int64)
            result = core.save_session(tmp, pixels, timing, 3, sample_metadata(roi, 3))
            dataset = MaterialDataset(tmp, verify_hashes=True)
            self.assertEqual(dataset.report()['frames'], 3)
            for row, image in dataset.frames():
                np.testing.assert_array_equal(image, pixels[row['frame_id']])
            self.assertEqual(result['payload_sha256'], hashlib.sha256(pixels.tobytes()).hexdigest())
            with self.assertRaises(ValueError):
                core.save_session(tmp, pixels, timing, 3, sample_metadata(roi, 3))
            payload = Path(tmp)/'frames.nv21'
            data = bytearray(payload.read_bytes()); data[5] ^= 1; payload.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                MaterialDataset(tmp, verify_hashes=True)

    def test_reject_index_corruption_even_without_hash_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            core.save_session(tmp, np.zeros((2, 96, 64), np.uint8),
                              np.array([[1, 2, 3], [4, 5, 6]]), 2, sample_metadata([0, 0, 64, 64], 2))
            index = Path(tmp)/'frames.jsonl'
            lines = [json.loads(s) for s in index.read_text().splitlines()]
            lines[1]['offset_bytes'] = 0
            index.write_text('\n'.join(json.dumps(x) for x in lines)+'\n')
            with self.assertRaisesRegex(ValueError, 'offset'):
                MaterialDataset(tmp)

    def run_job(self, tmp, **camera_kwargs):
        clock = FakeClock()
        holder = {}
        camera = FakeCamera(clock, lambda: holder['job'], **camera_kwargs)
        job = core.CaptureJob(tmp, dict(roi=[0, 0, 64, 64], seconds=1), lambda _: camera,
                              memory_probe=lambda: 1024*core.MIB, clock=clock, countdown_seconds=0)
        holder['job'] = job
        job.start()
        job.thread.join(timeout=10)
        self.assertFalse(job.thread.is_alive())
        return job, camera

    def test_worker_stops_saves_and_releases_sdk_owners(self):
        with tempfile.TemporaryDirectory() as tmp:
            # No writer may run while the read loop is consuming SDK images.
            real_save = core.save_session
            def checked_save(*args, **kwargs):
                self.assertTrue(camera.closed)
                return real_save(*args, **kwargs)
            clock = FakeClock(); holder = {}
            camera = FakeCamera(clock, lambda: holder['job'])
            job = core.CaptureJob(tmp, dict(roi=[0, 0, 64, 64], seconds=1), lambda _: camera,
                                  memory_probe=lambda: 1024*core.MIB, clock=clock, countdown_seconds=0)
            holder['job'] = job
            with patch.object(core, 'save_session', side_effect=checked_save):
                job.start(); job.thread.join(10)
            self.assertEqual(job.snapshot()['state'], 'DONE')
            self.assertEqual(job.count, 3)
            self.assertTrue(all(p.owner is None and p.raw is None for p in camera.packets))
            dataset = MaterialDataset(job.directory, verify_hashes=True)
            self.assertEqual(dataset.meta['stop_reason'], 'user_stop')
            self.assertFalse(dataset.meta['exposure_timestamp_valid'])
            for row, pixels in dataset.frames():
                self.assertTrue(np.all(pixels == row['frame_id']+1))
            self.assertIsNone(job.buffer)

    def test_camera_failure_keeps_successful_partial_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            job, camera = self.run_job(tmp, fail_after=2, stop_after=100)
            self.assertTrue(camera.closed)
            self.assertEqual(job.snapshot()['state'], 'DONE')
            dataset = MaterialDataset(job.directory, verify_hashes=True)
            self.assertEqual(dataset.count, 2)
            self.assertEqual(dataset.meta['stop_reason'], 'capture_error')
            self.assertIn('injected', dataset.meta['capture_error'])
            self.assertFalse(dataset.meta['requested_duration_completed'])

    def test_read_timeouts_are_not_invented_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            job, _ = self.run_job(tmp, timeouts=True)
            dataset = MaterialDataset(job.directory, verify_hashes=True)
            self.assertEqual(dataset.count, 0)
            self.assertEqual(dataset.meta['read_timeouts'], 3)
            self.assertEqual(list(dataset.frames()), [])

    def test_ram_capacity_stops_without_overwriting_old_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock(); holder = {}
            camera = FakeCamera(clock, lambda: holder['job'], stop_after=10000)
            job = core.CaptureJob(tmp, dict(roi=[0, 0, 64, 64], seconds=120), lambda _: camera,
                                  memory_probe=lambda: 257*core.MIB, clock=clock, countdown_seconds=0)
            holder['job'] = job
            job.start(); job.thread.join(10)
            self.assertEqual(job.snapshot()['state'], 'DONE')
            dataset = MaterialDataset(job.directory, True)
            self.assertEqual(dataset.meta['stop_reason'], 'ram_capacity')
            self.assertFalse(dataset.meta['requested_duration_completed'])
            self.assertEqual(dataset.count, dataset.meta['plan']['capacity'])
            self.assertTrue(np.all(next(dataset.frames())[1] == 1))

    def test_save_failure_retains_ram_and_retry_does_not_reopen_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(core, 'save_session', side_effect=OSError('injected full storage')):
                job, camera = self.run_job(tmp)
            self.assertEqual(job.snapshot()['state'], 'SAVE_FAILED')
            self.assertIsNotNone(job.buffer)
            self.assertTrue(camera.closed)
            with self.assertRaises(ValueError):
                MaterialDataset(job.directory)
            self.assertTrue(job.retry_save())
            job.thread.join(10)
            self.assertEqual(job.snapshot()['state'], 'DONE')
            self.assertIsNone(job.buffer)
            self.assertEqual(MaterialDataset(job.directory, True).count, 3)

    def test_failed_save_after_payload_rename_can_be_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            roi = [0, 0, 64, 64]
            pixels = np.ones((2, 96, 64), np.uint8)
            timings = np.array([[1, 2, 3], [4, 5, 6]])
            meta = sample_metadata(roi, 2)
            core.atomic_json(Path(tmp)/'session.json', meta)
            original_replace = Path.replace
            def fail_index(source, target):
                if source.name == 'frames.jsonl.part':
                    raise OSError('injected rename failure')
                return original_replace(source, target)
            with patch.object(Path, 'replace', fail_index), self.assertRaises(OSError):
                core.save_session(tmp, pixels, timings, 2, meta)
            self.assertTrue((Path(tmp)/'frames.nv21').exists())
            self.assertEqual(json.loads((Path(tmp)/'session.json').read_text())['state'], 'incomplete')
            core.save_session(tmp, pixels, timings, 2, meta)
            self.assertEqual(MaterialDataset(tmp, True).count, 2)

    def test_ui_stop_and_retry_are_available_and_do_not_overlap_roi(self):
        settings = core.validate_settings({})
        view = Viewport()
        for page, state in [('preview', ''), ('config', ''), ('confirm', ''),
                            ('capture', 'RECORDING'), ('capture', 'SAVING'),
                            ('capture', 'SAVE_FAILED'), ('capture', 'DONE')]:
            canvas, buttons = render(page, settings, status=dict(state=state), viewport=view)
            self.assertEqual(canvas.shape, (480, 640, 3))
            if state == 'RECORDING':
                self.assertEqual(hit(buttons, 300, 440), 'stop')
            if state == 'SAVING':
                self.assertEqual(buttons, [])
            if state == 'SAVE_FAILED':
                self.assertEqual(hit(buttons, 300, 440), 'retry')
        _, buttons = render('preview', settings, viewport=view)
        self.assertIsNone(hit(buttons, 300, 200))
        self.assertEqual(hit(buttons, 520, 450), 'confirm')

    def test_package_is_standalone_and_contains_no_tracker_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)/'stage'
            prepared = prepare(stage)
            manifest = json.loads((stage/'manifest.json').read_text())
            self.assertEqual(manifest['app_id'], core.APP_ID)
            self.assertFalse(prepared['models_included'])
            self.assertFalse(any(p.suffix in ('.so', '.axmodel', '.mud') for p in stage.rglob('*')))
            for name, digest in manifest['files'].items():
                self.assertEqual(hashlib.sha256((stage/name).read_bytes()).hexdigest(), digest)
            spec = importlib.util.spec_from_file_location('capture_main_test', stage/'main.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.verify_assets()
            self.assertEqual(module.arguments([]).data_root, Path('/maixapp/share/aim_material_capture'))

    def test_touch_workflow_releases_preview_before_capture_and_restores_controls(self):
        spec = importlib.util.spec_from_file_location('material_main_integration', V2/'maixcam2_capture_app/main.py')
        entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
        holder = {'active_cameras': 0, 'isp': '1', 'lamp': 0, 'render': None, 'touch_phase': 0, 'reads': 0}
        clock = FakeClock()
        class Backend(FakeCamera):
            def __init__(self, settings):
                if holder['active_cameras']:
                    raise AssertionError('Preview/capture camera overlap')
                holder['active_cameras'] += 1
                super().__init__(clock, lambda: holder['job'])

            def preview_read(self, window):
                return np.zeros((360, 640, 3), np.uint8)

            def close(self):
                super().close()
                holder['active_cameras'] -= 1

        class Job(core.CaptureJob):
            def __init__(self, *args):
                super().__init__(*args, memory_probe=lambda: 1024*core.MIB,
                                 clock=clock, countdown_seconds=0)
                holder['job'] = self

        class Display:
            def width(self): return 640
            def height(self): return 480
            def set_backlight(self, value): pass
            def show(self, image): return 0
            def close(self): pass

        class Touch:
            def read(self):
                holder['reads'] += 1
                if holder['reads'] > 500:
                    raise AssertionError('UI workflow did not terminate')
                phases = [(420, 450, True), (420, 450, False),
                          (550, 450, True), (550, 450, False),
                          (470, 440, True), (470, 440, False)]
                phase = holder['touch_phase']
                if holder['render'] and phase < len(phases):
                    holder['touch_phase'] += 1
                    return phases[phase]
                if holder['render'] == ('capture', 'DONE'):
                    return 470, 440, True
                return 0, 0, False
            def close(self): pass

        class Light:
            def value(self, value=None):
                if value is not None: holder['lamp'] = int(value)
                return holder['lamp']

        def draw(page, settings, **kwargs):
            holder['render'] = (page, kwargs.get('status', {}).get('state', ''))
            return render(page, settings, **kwargs)

        fake_app = types.SimpleNamespace(set_app_id=lambda _: None, set_exit_flag=lambda _: None,
            need_exit=lambda: False, get_sys_config_kv=lambda *_: holder['isp'],
            set_sys_config_kv=lambda section, name, value: holder.update(isp=value) or 0)
        fake_maix = types.SimpleNamespace(app=fake_app, display=types.SimpleNamespace(Display=Display),
            touchscreen=types.SimpleNamespace(TouchScreen=Touch),
            image=types.SimpleNamespace(Format=types.SimpleNamespace(FMT_RGB888=1), from_bytes=lambda *a: a),
            err=types.SimpleNamespace(check_raise=lambda value: None))
        fake_fcntl = types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *_: None)
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)/'recorder'
            shared = Path(tmp)/'shared.json'
            shared.write_text('{"roi_x":0,"roi_y":460,"roi_w":1920,"roi_h":260}')
            before = shared.read_bytes()
            # Redirect the shared hardware-lock path for this fully simulated run.
            original_path = entry.Path
            def local_path(path):
                return original_path(tmp)/'camera.lock' if str(path).endswith('.capture.lock') else original_path(path)
            with patch.dict(sys.modules, {'maix': fake_maix, 'fcntl': fake_fcntl}), \
                 patch.object(entry, 'verify_assets'), patch.object(entry, 'CaptureCamera', Backend), \
                 patch.object(entry, 'CaptureJob', Job), patch.object(entry, 'available_memory', return_value=1024*core.MIB), \
                 patch.object(entry, 'Path', side_effect=local_path), \
                 patch.object(capture_ui, 'render', side_effect=draw), \
                 patch('camera_light.get_light', return_value=Light()):
                entry.run(types.SimpleNamespace(data_root=data_root, shared_settings=shared))
            self.assertEqual(holder['active_cameras'], 0)
            self.assertEqual(holder['isp'], '1')
            self.assertEqual(holder['lamp'], 0)
            self.assertEqual(holder['job'].snapshot()['state'], 'DONE')
            dataset = MaterialDataset(holder['job'].directory, True)
            self.assertTrue(dataset.meta['context']['body_lamp_on'])
            self.assertEqual(dataset.count, 3)
            self.assertEqual(shared.read_bytes(), before)
            self.assertTrue(json.loads((data_root/'last-exit.json').read_text())['ai_isp_restored'])


if __name__ == '__main__':
    unittest.main()
