"""Coordinate and cache contracts for actual-NPU benchmark postprocessing."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_glint_pipeline import Postprocess, processing_span_ms
from white_glint import GlintConfig, detect_white_glint
from dataclasses import asdict
from tracking_runtime import compact_observation,CaptureGcWindow
from stage_profile import StageProfile


class PipelinePostTests(unittest.TestCase):
    def setUp(self):
        self.fixture = dict(crop_xywh=[400, 440, 1300, 260], scene_xyxy=[440, 480, 1660, 660],
                            detector_config=asdict(GlintConfig(threshold=240, minimum_peak=245, close_kernel=1)))
        self.sample = dict(frame=12, time_s=.4, pts=6144, time_base=[1, 15360])
        self.image = np.full((260, 1300, 3), 80, np.uint8)
        self.image[117:122, 97:102] = 252
        # local box [75,95,125,145], so full-image center is [500,560].
        s = 320/1300
        self.raw = np.array([[75*s, 95*s+128, 50*s, 50*s, .8]])

    def test_restores_full_coordinates_and_uses_only_current_glint(self):
        calls = []
        def probe(im, c, cfg):
            calls.append(c)
            return detect_white_glint(im, c, cfg)
        result = Postprocess(self.fixture, probe)(self.sample, self.image, self.raw)
        np.testing.assert_allclose(calls[0]['box'], [75, 95, 125, 145])
        np.testing.assert_allclose(result['coarse_center'], [500, 560])
        np.testing.assert_allclose(result['raw_glint_center'], [499, 559])
        self.assertFalse(result['measurement_valid'])
        self.assertFalse(result['prediction_used'])

    def test_multi_proposal_probe_cache_avoids_second_detection(self):
        calls = []
        def probe(im, c, cfg):
            calls.append(c)
            return detect_white_glint(im, c, cfg)
        second = self.raw.copy()
        second[0, 0] += 50
        result = Postprocess(self.fixture, probe)(self.sample, self.image, np.vstack([self.raw, second]))
        self.assertTrue(result['gate_applied'])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result['glint_calls'], 2)
        self.assertIsNotNone(result['raw_glint_center'])

    def test_missing_current_npu_box_never_reuses_previous_glint(self):
        post = Postprocess(self.fixture, detect_white_glint)
        self.assertIsNotNone(post(self.sample, self.image, self.raw)['raw_glint_center'])
        next_sample = dict(self.sample, frame=13, pts=6656, time_s=.433333333)
        result = post(next_sample, self.image, np.empty((0, 5)))
        self.assertIsNone(result['raw_glint_center'])
        self.assertEqual(result['reason'], 'no_current_associated_box')
    def test_duplicate_current_component_reuses_probe_without_extra_detection(self):
        raw=self.raw.copy();raw[0,2:4]*=1.25;raw[0,:2]-=self.raw[0,2:4]*.125;raw[0,4]=.7
        objects=np.vstack([self.raw,raw])
        result=Postprocess(dict(self.fixture,diagnostics=True,identity_audit=True),detect_white_glint)(self.sample,self.image,objects)
        self.assertEqual(result['duplicate_glint_boxes'],1)
        self.assertEqual(result['glint_calls'],2)
        np.testing.assert_allclose(result['raw_glint_center'],[499,559])
        self.assertFalse(result['measurement_valid']);self.assertFalse(result['angle_valid'])
        self.assertFalse(result['identity_evidence']['same_prior_legacy_lock']['current_target_observed'])
        legacy=Postprocess(dict(self.fixture,merge_shared_glint=False),detect_white_glint)(self.sample,self.image,objects)
        self.assertIsNone(legacy['raw_glint_center'])

    def test_processing_throughput_excludes_report_and_process_shutdown(self):
        rows = [dict(offer_ns=1000000000, done_ns=1020000000),
                dict(offer_ns=1010000000, done_ns=1030000000)]
        self.assertEqual(processing_span_ms(rows), 30.)
        with self.assertRaises(ValueError):
            processing_span_ms(rows[::-1])

    def test_live_diagnostics_keep_boxes_and_glint_in_source_coordinates(self):
        result = Postprocess(dict(self.fixture, diagnostics=True), detect_white_glint)(self.sample, self.image, self.raw)
        np.testing.assert_allclose(result['chosen_coarse']['box'], [475, 535, 525, 585])
        self.assertEqual(result['chosen_coarse']['center'], result['coarse_center'])
        self.assertEqual(result['glint']['center'], result['raw_glint_center'])
        np.testing.assert_allclose(result['glint']['center'], [499, 559])

    def test_compact_trace_preserves_tracking_across_motion_missing_and_multiple_proposals(self):
        fixture=dict(self.fixture,diagnostics=True)
        full=Postprocess(fixture,detect_white_glint)
        compact=Postprocess(fixture,detect_white_glint)
        for i in range(60):
            shift=i//3
            image=np.full_like(self.image,80);image[117:122,97+shift:102+shift]=252
            raw=self.raw.copy();raw[0,0]+=shift*320/1300
            if i%11==0:raw=np.empty((0,5))
            elif i%7==0:
                extra=raw.copy();extra[0,0]+=50
                raw=np.vstack([raw,extra])
            sample=dict(frame=i,time_s=i/30,pts=i*512,time_base=[1,15360])
            a=full(sample,image,raw);b=compact_observation(compact(sample,image,raw))
            ignored={'candidates','glint','nms_scene_ms','post_ms','native_inner_ms'}
            self.assertEqual({k:v for k,v in a.items() if k not in ignored},
                             {k:v for k,v in b.items() if k not in ignored})

    def test_cycle_gc_schedule_preserves_all_measurements_and_states(self):
        results=[]
        for defer in [False,True]:
            post=Postprocess(dict(self.fixture,diagnostics=True),detect_white_glint)
            rows=[];window=CaptureGcWindow(defer)
            try:
                window.start()
                for i in range(60):
                    shift=i//3
                    image=np.full_like(self.image,80);image[117:122,97+shift:102+shift]=252
                    raw=self.raw.copy();raw[0,0]+=shift*320/1300
                    if i%11==0:raw=np.empty((0,5))
                    elif i%7==0:
                        extra=raw.copy();extra[0,0]+=50;raw=np.vstack([raw,extra])
                    row=compact_observation(post(dict(frame=i,time_s=i/30,pts=i*512,time_base=[1,15360]),image,raw))
                    rows.append({k:v for k,v in row.items() if k not in {'nms_scene_ms','post_ms','native_inner_ms'}})
            finally:window.finish()
            results.append(rows)
        self.assertEqual(results[0],results[1])

    def test_optional_stage_clocks_preserve_state_and_coordinates(self):
        results=[]
        for enabled in [False,True]:
            profile=StageProfile(snapshot=lambda:{}) if enabled else None
            post=Postprocess(dict(self.fixture,diagnostics=True),detect_white_glint,profile)
            rows=[]
            for i in range(30):
                shift=i//3;image=np.full_like(self.image,80);image[117:122,97+shift:102+shift]=252
                raw=self.raw.copy();raw[0,0]+=shift*320/1300
                if i%11==0:raw=np.empty((0,5))
                elif i%7==0:
                    extra=raw.copy();extra[0,0]+=50;raw=np.vstack([raw,extra])
                if profile:profile.begin(i)
                row=compact_observation(post(dict(frame=i,time_s=i/30,pts=i*512,time_base=[1,15360]),image,raw))
                if profile:
                    timing=profile.finish();self.assertIn('post_lock_select',timing['stages'])
                rows.append({k:v for k,v in row.items() if k not in {'nms_scene_ms','post_ms','native_inner_ms'}})
            results.append(rows)
        self.assertEqual(results[0],results[1])


if __name__ == '__main__':
    unittest.main()
