from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,unittest,json
import numpy as np

V2=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V2/'tools'),str(V2/'maixcam2_capture_app')]
import parallel_glint_app_baseline as baseline


class BaselineTests(unittest.TestCase):
    def test_explicit_exposure_override_preserves_frozen_profile(self):
        profile=baseline.load_profile()
        before=json.dumps(profile,sort_keys=True)
        for value in (2500,2750,3000):
            args=SimpleNamespace(front_library=Path('/app/lib/front.so'),exposure_override_us=value)
            out=baseline.baseline_arguments(args,profile)
            self.assertEqual((out.exposure_us,out.gain,out.fps),(value,1024,60))
        for value in (True,2500.,2000,3500):
            with self.subTest(value=value),self.assertRaises(ValueError):
                baseline.baseline_arguments(SimpleNamespace(exposure_override_us=value),profile)
        self.assertEqual(json.dumps(profile,sort_keys=True),before)

    def test_profile_overrides_legacy_exposure_without_losing_user_options(self):
        profile=json.loads((V2/'configs/cam2-native30-cpu1-baseline-20261204.json').read_text(encoding='utf-8'))
        args=SimpleNamespace(fps=60,exposure_us=8000,gain=2048,producer_nice=0,
            front_library=Path('/app/lib/libaim_nv21_front.so'),roi=[0,460,1920,260],
            seconds=0,preview_hz=1,screen_preview=True,result_port=18800,light='keep')
        out=baseline.baseline_arguments(args,profile)
        self.assertEqual((out.fps,out.exposure_us,out.gain),(30,3000,1024))
        self.assertEqual((out.producer_nice,out.capture_nice,out.result_nice),(-10,-10,-10))
        self.assertEqual((out.result_wakeup,out.result_handoff_ms,out.warmup_frames,out.warmup_state),('socket',0,8,'preserve'))
        self.assertEqual((out.seconds,out.preview_hz,out.result_port,out.light),(0,1,18800,'keep'))
        self.assertEqual(out.roi,[0,460,1920,260]);self.assertTrue(out.screen_preview)
        self.assertTrue(out.freeze_cycle_gc);self.assertFalse(out.defer_cycle_gc)

    def test_roi_translation_preserves_full_image_prior_and_original_lane(self):
        p=baseline.load_profile();original,lane=baseline.transformed_prior(p,[300,500,1450,160])
        self.assertEqual(lane,p['tracking']['lane_roi'])
        translated,new_lane=baseline.transformed_prior(p,[0,460,1920,260])
        for x in (50,400,900,1400):
            self.assertAlmostEqual(original.y(x)+500,translated.y(x+300)+460,places=10)
        self.assertEqual(new_lane,[345,69,1739,150])
        with self.assertRaisesRegex(ValueError,'excludes'):baseline.transformed_prior(p,[0,0,64,64])

    def test_packet_is_released_even_when_roi_copy_fails(self):
        source=baseline.Native30Source.__new__(baseline.Native30Source)
        class Packet:
            raw=np.zeros((96,64),np.uint8);read_return_ns=200;read_start_ns=100;closed=False
            def close(self):self.closed=True
        packet=Packet();source.owner=SimpleNamespace(read=lambda:packet)
        source.writer=SimpleNamespace(extract=lambda _:(_ for _ in ()).throw(RuntimeError('copy failed')))
        with self.assertRaisesRegex(RuntimeError,'copy failed'):source.read()
        self.assertTrue(packet.closed)

    def test_requested_stop_only_converts_the_known_interrupted_read(self):
        for stopping in (False,True):
            for message in (': Buffer empty: read camera failed\n\n','unrelated runtime failure'):
                with self.subTest(stopping=stopping,message=message):
                    source=baseline.Native30Source.__new__(baseline.Native30Source)
                    source.app=SimpleNamespace(need_exit=lambda:stopping)
                    source.owner=SimpleNamespace(read=lambda:(_ for _ in ()).throw(RuntimeError(message)))
                    expected=StopIteration if stopping and 'Buffer empty' in message else RuntimeError
                    with self.assertRaises(expected):source.read()
        for stopping in (False,True):
            source=baseline.Native30Source.__new__(baseline.Native30Source)
            source.app=SimpleNamespace(need_exit=lambda:stopping);source.owner=SimpleNamespace(read=lambda:None)
            with self.assertRaises(StopIteration if stopping else RuntimeError):source.read()

    def test_capture_light_restores_after_close_failure_and_ui_keep_is_untouched(self):
        source=baseline.Native30Source.__new__(baseline.Native30Source)
        source.owner=SimpleNamespace(close=lambda:(_ for _ in ()).throw(RuntimeError('close failed')))
        source.previous_light=0;values=[];source.lamp=SimpleNamespace(value=lambda v:values.append(v))
        with self.assertRaisesRegex(RuntimeError,'close failed'):source.close()
        self.assertEqual(values,[0]);self.assertIsNone(source.owner)
        source.close();self.assertEqual(values,[0])
        source.previous_light=None;source.close();self.assertEqual(values,[0])

    def test_sdk_initialization_mask_and_light_restore_on_startup_failure(self):
        profile=json.loads((V2/'configs/cam2-native30-cpu1-baseline-20261204.json').read_text(encoding='utf-8'))
        for rate,fail in ((30,False),(30,True),(60,False),(60,True)):
            profile['capture'].update(source_fps=rate,result_hz=rate)
            mask=[{1}];lamp=[0];owner=SimpleNamespace(controls={},close=lambda:None)
            def affinity(_pid,value):mask[0]=set(value)
            def camera(_settings):
                self.assertEqual(mask[0],{0,1})
                self.assertEqual((_settings['fps'],_settings['source_fps']),(rate,rate))
                if fail:raise RuntimeError('camera init failed')
                return owner
            def light(value=None):
                if value is not None:lamp[0]=value
                return lamp[0]
            args=SimpleNamespace(roi=[300,500,1450,160],light='on',sdk_init_affinity=[0,1],
                exposure_us=3000,gain=1024,screen_preview=False,preview_hz=0)
            with self.subTest(fail=fail),patch.dict(sys.modules,maix=SimpleNamespace(app=SimpleNamespace(need_exit=lambda:False)),camera_light=SimpleNamespace(get_light=lambda:SimpleNamespace(value=light))),\
                 patch.object(baseline,'CaptureCamera',side_effect=camera),patch.object(baseline,'Nv21RoiWriter'),\
                 patch.object(baseline.os,'sched_getaffinity',side_effect=lambda _:set(mask[0]),create=True),\
                 patch.object(baseline.os,'sched_setaffinity',side_effect=affinity,create=True):
                if fail:
                    with self.assertRaisesRegex(RuntimeError,'camera init failed'):baseline.Native30Source(args,profile)
                else:
                    source=baseline.Native30Source(args,profile)
                    self.assertEqual(lamp[0],True);source.close()
                self.assertEqual(mask[0],{1});self.assertEqual(lamp[0],0)

    def test_factory_applies_the_gate_without_a_fixed_endpoint_seed(self):
        profile=json.loads((V2/'configs/cam2-native30-cpu1-baseline-20261204.json').read_text(encoding='utf-8'))
        args=SimpleNamespace(front_library=Path('/app/lib/front.so'),roi=[300,500,1450,160])
        with patch.object(baseline.pipeline,'parse_arguments',return_value=args),patch.object(baseline.pipeline,'run') as run:
            baseline.main()
        factory=run.call_args.kwargs['tracker_factory']
        tracker=factory([0,0,1450,160],detector=lambda *a:None)
        self.assertEqual(tracker.corridor,[45,29,1439,110])
        self.assertIsNone(tracker.point);self.assertIsNone(tracker.last_frame)
        self.assertEqual(type(tracker.detector).__name__,'CenterlineGlintDetector')
        self.assertAlmostEqual(tracker.config.nominal_frame_interval_s,1/60)

    def test_default_native60_profile_and_invalid_rate_rejection(self):
        p=baseline.load_profile()
        self.assertEqual(baseline.profile_rate(p),60)
        for rate,result,reads in [(True,True,1),(45,45,1),(60,30,1),(60,60,2)]:
            with self.subTest(rate=rate,result=result,reads=reads):
                p['capture'].update(source_fps=rate,result_hz=result,reads_per_output=reads)
                with self.assertRaises(ValueError):baseline.profile_rate(p)


if __name__=='__main__':unittest.main()
