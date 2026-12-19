from pathlib import Path
import hashlib
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2/'tools'), str(V2/'maixcam2_capture_app')]
from capture_core import save_session, validate_settings
from replay_dataset import ReplayDataset, missing_runs, summarize_rows
from tracking_replay_metrics import compare_rows, evaluate_annotations
from run_tracking_replay import freeze_runtime, run_source
from render_tracking_replay import timelines, render
from pc_yolo26_backend import PcYolo26


def historical(path, frames=(0, 1, 2), total=3):
    path.mkdir()
    summary = dict(completed=True, frames=total, capped_previews=0,
                   config=dict(roi=[100, 200, 64, 64], fps_requested=30))
    (path/'summary.json').write_text(json.dumps(summary))
    obs = [dict(frame=i, pts=100000+i*33000000) for i in range(total)]
    samples = [dict(frame=f, source_ns=obs[f]['pts'], preview_index=i) for i, f in enumerate(frames)]
    (path/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in obs))
    (path/'preview-samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in samples))
    (path/'preview.raw').write_bytes(np.zeros((len(frames), 96, 64), np.uint8).tobytes())


def row(frame, timestamp, point, state=None):
    return dict(frame_id=frame, read_return_ns=timestamp, point_full=point,
                state=state or ('TRACKING' if point is not None else 'LOST'),
                stage='LOCAL' if point is not None else 'NONE', reason='test',
                algorithm_ms=1., frame_conversion_ms=.1, evidence={})


class TrackingReplayTests(unittest.TestCase):
    def test_historical_full_sequence_preserves_frames_and_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';historical(path)
            source=ReplayDataset(path)
            self.assertTrue(source.continuous)
            self.assertEqual(source.kind,'historical-continuous')
            self.assertEqual(source.roi,[100,200,64,64])
            self.assertEqual([r['frame_id'] for r,p in source.frames()],[0,1,2])
            with ReplayDataset(path) as other:
                self.assertEqual(source.identity,other.identity)
            self.assertFalse(source.manifest()['exposure_timestamp_valid'])
            source.close()
            with self.assertRaisesRegex(RuntimeError,'closed'):next(source.frames())
            (path/'preview.raw').rename(path/'released.raw')

    def test_sparse_event_material_is_rejected_for_continuous_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';historical(path,frames=(0,2),total=3)
            with self.assertRaisesRegex(ValueError,'Sparse'):ReplayDataset(path)
            source=ReplayDataset(path,allow_sparse=True)
            self.assertFalse(source.continuous)
            self.assertEqual(source.kind,'historical-sparse-events')
            source.close()

    def test_raw_size_and_source_timestamp_corruption_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';historical(path)
            data=(path/'preview.raw').read_bytes();(path/'preview.raw').write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError,'bytes'):ReplayDataset(path)
            (path/'preview.raw').write_bytes(data)
            samples=[json.loads(s) for s in (path/'preview-samples.jsonl').read_text().splitlines()]
            samples[1]['source_ns']+=1
            (path/'preview-samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in samples))
            with self.assertRaisesRegex(ValueError,'Sparse|ownership'):ReplayDataset(path)

    def test_new_capture_format_is_accepted_without_time_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings=validate_settings(dict(roi=[100,200,64,64]))
            meta=dict(schema='aim-material-nv21-v1',settings=settings,pixel_format='NV21',source_size=[1920,1080],
                      stop_reason='user_stop',requested_duration_completed=False,timestamp_event='read return')
            save_session(tmp,np.zeros((2,96,64),np.uint8),np.array([[1,2,3],[4,5,6]]),2,meta)
            source=ReplayDataset(tmp)
            self.assertEqual(source.kind,'material-v1')
            self.assertEqual([r['read_return_ns'] for r,p in source.frames()],[2,5])
            source.close()

    def test_input_changes_are_detected_after_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';historical(path)
            with ReplayDataset(path) as source:
                self.assertTrue(source.verify_unchanged())
                (path/'summary.json').write_text((path/'summary.json').read_text()+' ')
                with self.assertRaisesRegex(ValueError,'changed'):source.verify_unchanged()

    def test_material_excluded_by_intake_cannot_silently_become_benchmark(self):
        source=types.SimpleNamespace(intake_review={'use_as_tracking_benchmark':False})
        with self.assertRaisesRegex(ValueError,'diagnostic'):
            run_source(types.SimpleNamespace(role='development'),source)

    def test_missing_spans_use_actual_times_and_separate_startup(self):
        times=[0,10,30,60,100,180]
        rows=[row(i,t*1000000,[1.,2.] if i in (1,4) else None) for i,t in enumerate(times)]
        runs=missing_runs(rows)
        self.assertEqual([r['frames'] for r in runs],[1,2,1])
        self.assertTrue(runs[0]['leading']);self.assertTrue(runs[-1]['trailing'])
        self.assertEqual(runs[1]['missing_timestamp_span_ms'],30)
        self.assertEqual(runs[1]['bounded_observation_gap_ms'],90)
        summary=summarize_rows(rows)
        self.assertEqual(summary['longest_missing_frames'],2)
        self.assertIsNone(summary['identity_correct_rate'])

    def test_pairwise_refuses_to_compare_different_frames_or_times(self):
        with self.assertRaises(ValueError):compare_rows([row(0,1,None)],[row(0,2,None)])
        with self.assertRaises(ValueError):compare_rows([row(0,1,None)],[])

    def test_pairwise_differences_do_not_claim_correctness(self):
        a=[row(0,1,[0.,0.]),row(1,2,None),row(2,3,[0.,0.])]
        b=[row(0,1,[3.,4.]),row(1,2,[1.,2.]),row(2,3,None)]
        result=compare_rows(a,b)
        self.assertEqual(result['point_difference_px']['maximum'],5)
        self.assertEqual(result['left_only'],[2]);self.assertEqual(result['right_only'],[1])
        self.assertFalse(result['truth_based'])

    def test_unreviewed_auto_cases_cannot_become_ground_truth(self):
        result=evaluate_annotations([row(0,1,[100.,100.])],
            [dict(frame_id=0,read_return_ns=1,review_status='unreviewed',glint_center_full=[0.,0.])])
        self.assertEqual(result['reviewed_frames'],0)
        self.assertIsNone(result['glint_center_error_px'])
        with self.assertRaisesRegex(ValueError,'manual'):
            evaluate_annotations([row(0,1,[1.,1.])],[dict(frame_id=0,read_return_ns=1,review_status='reviewed',reference_kind='algorithm')])

    def test_reviewed_cases_score_miss_and_identity_separately(self):
        rows=[row(0,1,None),row(1,2,[10.,10.])]
        labels=[dict(frame_id=0,read_return_ns=1,review_status='reviewed',reference_kind='manual',glint_visible=True),
                dict(frame_id=1,read_return_ns=2,review_status='reviewed',reference_kind='manual',glint_visible=True,
                     ball_region_full_xyxy=[0,0,5,5],glint_region_full_xyxy=[0,0,2,2],glint_center_full=[7.,6.])]
        result=evaluate_annotations(rows,labels)
        self.assertEqual(result['visible_misses'],1)
        self.assertEqual(result['ball_region_mismatch'],1);self.assertEqual(result['glint_region_mismatch'],1)
        self.assertEqual(result['glint_center_error_px']['maximum'],5)
        with self.assertRaisesRegex(ValueError,'Duplicate'):evaluate_annotations(rows,labels+[labels[0]])

    def test_freezing_checks_the_real_package_bytes_and_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def package(name,version='0.5.1',corrupt=False):
                entries={'app.yaml':('version: '+version+'\n').encode(), 'runtime/benchmark_glint_pipeline.py':b'ORIGINAL = 1\n'}
                manifest={'files':{n:hashlib.sha256(v).hexdigest() for n,v in entries.items()}}
                path=root/name
                with zipfile.ZipFile(path,'w') as z:
                    for n,v in entries.items():z.writestr('app/'+n,v+b'changed' if corrupt and n.endswith('.py') else v)
                    z.writestr('app/manifest.json',json.dumps(manifest))
                return path
            result=freeze_runtime(package('good.zip'),root/'runtime')
            self.assertEqual((root/'runtime/benchmark_glint_pipeline.py').read_bytes(),b'ORIGINAL = 1\n')
            self.assertEqual(result['verified_payload_files'],2)
            with self.assertRaisesRegex(ValueError,'mismatch'):freeze_runtime(package('bad.zip',corrupt=True),root/'bad-runtime')
            with self.assertRaisesRegex(ValueError,'v0.5.1'):freeze_runtime(package('other.zip',version='0.5.2'),root/'other-runtime')

    def test_compressed_timeline_preserves_a_single_missing_state(self):
        source=types.SimpleNamespace(count=3,rows=[{'read_return_ns':t} for t in (0,1,1000000000)])
        rows=[row(0,0,None),row(1,1,[1.,1.]),row(2,1000000000,[1.,1.])]
        chart,x=timelines(source,{'a':rows,'b':rows,'c':rows})
        self.assertEqual(x[0],x[1])
        self.assertEqual(chart[33,x[0]].tolist(),[85,105,245])

    def test_review_video_contains_every_frame_with_original_pts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';historical(path)
            source=ReplayDataset(path)
            rows=[row(s['frame_id'],s['read_return_ns'],[120.,220.]) for s in source.rows]
            result=render(source,dict(legacy_v051=rows,glint_v3=rows,parallel_pc=rows),Path(tmp)/'review.mp4',{1:{'test'}})
            self.assertEqual(result['frames'],3)
            self.assertTrue(result['all_source_frames_rendered'])
            self.assertLess(result['max_pts_error_s'],1e-5)
            self.assertTrue((Path(tmp)/'review-frames/F000001.png').exists())
            source.close()

    def test_pc_model_preserves_letterbox_and_restores_roi_coordinates(self):
        holder={}
        class Session:
            def __init__(self,*a,**k):pass
            def get_inputs(self):return [types.SimpleNamespace(name='images',shape=[1,3,320,320])]
            def get_outputs(self):return [types.SimpleNamespace(name=n) for s in (8,16,32) for n in ('bbox_s%d'%s,'cls_s%d'%s)]
            def run(self,names,values):
                holder['input']=values['images'].copy();outputs=[]
                for stride in (8,16,32):
                    side=320//stride;b=np.ones((1,4,side,side),np.float32);c=np.full((1,1,side,side),-100.,np.float32)
                    if stride==8:c[0,0,20,20]=2.
                    outputs.extend((b,c))
                if holder.get('nan'):outputs[0][0,0,0,0]=np.nan
                return outputs
        ort=types.SimpleNamespace(SessionOptions=types.SimpleNamespace,ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=1),InferenceSession=Session,__version__='test')
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'onnxruntime':ort}):
            model=Path(tmp)/'model.onnx';model.write_bytes(b'mock model')
            backend=PcYolo26(model,1920,260,origin_xy=[100,200])
            raw=np.full((390,1920),128,np.uint8);raw[:260]=0
            result=backend(raw,4,123)
            tensor=holder['input'];self.assertEqual(tensor.shape,(1,3,320,320))
            np.testing.assert_allclose(tensor[:,:,0,:],114/255)
            np.testing.assert_array_equal(tensor[:,:,138:181,:],0)
            self.assertEqual(len(result['candidates']),1)
            expected=[1036.,200+18*260/43,1132.,200+34*260/43]
            np.testing.assert_allclose(result['candidates'][0]['box'],expected)
            self.assertFalse(backend.info['cam2_npu_equivalent_verified'])
            holder['nan']=True
            with self.assertRaisesRegex(ValueError,'non-finite'):backend(raw,5,124)


if __name__ == '__main__':unittest.main()
