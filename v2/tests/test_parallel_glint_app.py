from pathlib import Path
import gc,importlib.util,json,sys,tempfile,time,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

V2=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V2/'tools'),str(V2/'maixcam2_glint_app')]
import parallel_glint_pipeline as pipeline
import parallel_glint_runtime as runtime
from glint_result_protocol import observation,HAS_GLINT,CURRENT_ASSOCIATION,TARGET_LOCKED


class Source:
    info=dict(kind='synthetic-test',timestamp_reference='test monotonic')
    def __init__(self,count=5,fail=False):
        self.left=count;self.fail=fail;self.closed=False
        self.raw=np.full((96,64),128,np.uint8);self.raw[:64]=16;self.raw[30:33,30:33]=235
    def read(self):
        if self.fail:raise RuntimeError('injected source failure')
        if not self.left:raise StopIteration
        self.left-=1
        return self.raw,dict(read_ns=time.monotonic_ns(),read_call_ms=0.,frame_access_ms=0.,roi_copy_ms=0.)
    def need_exit(self):return False
    def close(self):self.closed=True


class Front:
    def __init__(self,*args):pass
    def crop(self,raw,x,y,w,h):
        import cv2
        return cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21)[y:y+h,x:x+w].copy()


class Branch:
    fail=False;last=None
    def __init__(self,*args,**kwargs):self.closed=False;self.offers=[];self.__class__.last=self
    def start(self):
        if self.fail:raise RuntimeError('injected NPU startup failure')
        return dict(ready=True,backend=dict(test=True))
    def offer(self,*args):self.offers.append(args[1]);return True
    def lookup(self,*args):return dict(status='empty',result=None)
    def close(self):self.closed=True;return dict(failed=False,forced_stop=False)


class FakeScope:
    last=None
    def __init__(self,*args):self.closed=False;self.args=args;self.__class__.last=self
    def start(self):return dict(priority={},gc_window={})
    def close(self):self.closed=True


class Priority:
    def __init__(self,*args):self.info=None
    def start(self):self.info=dict(before=0,during=0,restored=False)
    def finish(self):
        if self.info:self.info['restored']=True
        return self.info


class ParallelAppTests(unittest.TestCase):
    def test_component_backend_used_in_warmup_and_closed_on_success_or_failure(self):
        from direct_white_glint import detect_white_plane
        class WhiteFront(Front):
            has_white_crop=True
            def white_crop(self,*args):return self.crop(*args).min(axis=2)
        class Components:
            instances=[]
            def __init__(self,*args):self.calls=0;self.closed=False;self.__class__.instances.append(self)
            def __call__(self,*args,**kwargs):self.calls+=1;return detect_white_plane(*args,**kwargs)
            def close(self):self.closed=True
        for failed in (False,True):
            for warm in ('fresh','preserve'):
                with self.subTest(failed=failed,warm=warm),tempfile.TemporaryDirectory() as tmp,\
                     patch.dict(globals(),Front=WhiteFront),patch('direct_white_native.NativeDirectWhite',Components):
                    path=Path(tmp);(path/'components').write_bytes(b'unit-test-only')
                    source=Source(7,fail=failed)
                    extra=('--direct-white-native','--direct-component-library',str(path/'components'),'--warmup-frames','2','--warmup-state',warm)
                    if failed:
                        with self.assertRaisesRegex(RuntimeError,'injected source failure'):self.run_fake(path,source,extra)
                    else:
                        result=self.run_fake(path,source,extra)
                        self.assertEqual(result['config']['direct_component_backend'],'cpp')
                        self.assertEqual(result['raw_glint_frames'],5)
                        self.assertGreaterEqual(Components.instances[-1].calls,7)
                    self.assertTrue(Components.instances[-1].closed)
                    self.assertTrue(source.closed)

    def test_batch_gates_apply_to_fresh_and_preserved_warmup(self):
        original=pipeline.GlintPriorityTracker
        for warm in ('fresh','preserve'):
            configurations=[]
            def create(*args,**kwargs):
                configurations.append(kwargs['detector_config'])
                return original(*args,**kwargs)
            with self.subTest(warm=warm),tempfile.TemporaryDirectory() as tmp,patch.object(pipeline,'GlintPriorityTracker',side_effect=create):
                result=self.run_fake(Path(tmp),Source(7),('--batch-component-filter','--warmup-frames','2','--warmup-state',warm))
                self.assertTrue(result['config']['batch_component_filter'])
                self.assertTrue(all(c.batch_component_filter for c in configurations))
                self.assertEqual(len(configurations),2 if warm=='fresh' else 1)
                self.assertEqual(result['raw_glint_frames'],5)

    def test_explicit_white_mode_applies_to_fresh_and_preserved_warmup(self):
        original=Front
        class WhiteFront(original):
            has_white_crop=True
            calls=0
            def crop(self,*args):raise AssertionError('Explicit white mode must not convert BGR')
            def white_crop(self,*args):
                WhiteFront.calls+=1
                return original.crop(self,*args).min(axis=2)
        for warm in ('fresh','preserve'):
            with self.subTest(warm=warm),tempfile.TemporaryDirectory() as tmp,patch.dict(globals(),Front=WhiteFront):
                before=WhiteFront.calls
                result=self.run_fake(Path(tmp),Source(7),('--direct-white-native','--warmup-frames','2','--warmup-state',warm))
                self.assertEqual(result['frames'],5);self.assertEqual(result['raw_glint_frames'],5)
                self.assertTrue(result['config']['direct_white_native'])
                self.assertGreaterEqual(WhiteFront.calls-before,7)

    def test_explicit_white_mode_rejects_old_library_before_npu_start(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(Branch,'start') as start:
            with self.assertRaisesRegex(RuntimeError,'updated native library'):
                self.run_fake(Path(tmp),Source(),('--direct-white-native',))
            start.assert_not_called()

    def test_direct_policy_exports_typed_coarse_then_recovers_current_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            def lookup(_self,f,p):
                return dict(status='exact',result=dict(frame=f,pts=p,candidates=[dict(box=[20,20,40,40],confidence=.9)]))
            with patch.object(Branch,'lookup',lookup):
                result=self.run_fake(Path(tmp),Source(count=3),extra=['--recovery-policy','direct_yolo'])
            self.assertEqual(result['typed_coarse_frames'],1)
            self.assertEqual(result['raw_glint_frames'],2)
            rows=[json.loads(s) for s in (Path(tmp)/'run/observations.jsonl').read_text().splitlines()]
            self.assertIsNone(rows[0]['raw_glint_center'])
            self.assertEqual(rows[0]['coarse_observation']['pixel_full'],[130.,230.])
            self.assertEqual(rows[1]['stage'],'LOCAL_YOLO_SEED')
            self.assertFalse(any(s['stage']=='CORRIDOR' for r in rows for s in r['searches']))

    def test_independent_identity_and_shared_ui(self):
        spec=importlib.util.spec_from_file_location('parallel_entry_test',V2/'maixcam2_parallel_glint_app/main.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        import glint_panel_view,glint_settings,glint_panel
        with patch.object(glint_panel_view,'APP_TITLE'),patch.object(glint_panel_view,'APP_SUBTITLE'),patch.object(glint_panel_view,'CPU_PRIORITY_LABEL'),patch.dict(glint_settings.DEFAULTS),patch.object(glint_panel,'DEFAULT_ROI'):
            shell=entry.configure_shell()
            self.assertEqual(shell.APP_ID,'aim_glint_parallel')
            self.assertEqual(shell.PIPELINE_MODULE,'parallel_glint_app_baseline')
            self.assertEqual(shell.arguments(['--continuous']).data_root,Path('/maixapp/share/aim_glint_parallel'))
            self.assertEqual(shell.COMMON_CAPTURE_LOCK.as_posix(),'/maixapp/share/aim_glint_30/.capture.lock')
            self.assertEqual(glint_panel_view.APP_TITLE,'AIM  PARALLEL GLINT')

    def test_direct_current_pixel_uses_wire_states_without_invented_box(self):
        result=dict(frame=2,raw_glint_center=[30.,32.],state='TRACKING',stage='LOCAL',reason='current_glint',async_yolo={},selected={})
        row=pipeline.observation_row(result,[100,200,64,64],100,200,110,0.)
        wire=observation(row)
        self.assertEqual(wire['pixel'],(130.,232.));self.assertEqual(wire['state'],'FINE')
        self.assertEqual(wire['reason'],'ok');self.assertEqual(wire['flags'],HAS_GLINT|CURRENT_ASSOCIATION|TARGET_LOCKED)
        self.assertIsNone(row['coarse_center']);self.assertIsNone(wire['detector_confidence'])
        self.assertIsNone(wire['alpha_rad'])
        result.update(raw_glint_center=None,state='COAST')
        missing=observation(pipeline.observation_row(result,[100,200,64,64],100,200,110,0.))
        self.assertEqual(missing['flags'],0);self.assertIsNone(missing['pixel']);self.assertEqual(missing['reason'],'coast')

    def test_gc_freeze_and_nice_are_restored_on_failure(self):
        before=gc.isenabled();thresholds=gc.get_threshold();frozen=gc.get_freeze_count()
        self.assertEqual(frozen,0)
        with tempfile.TemporaryDirectory() as tmp,patch.object(runtime,'NiceScope',Priority),patch.object(runtime,'thread_inventory',return_value=dict(threads=[])):
            scope=runtime.ParallelRuntimeScope(Path(tmp)/'scope.json',True,True,False,None)
            try:
                info=scope.start();self.assertTrue(info['gc_window']['frozen_startup'])
                self.assertEqual(gc.isenabled(),before)
                raise RuntimeError('test failure')
            except RuntimeError:pass
            finally:scope.close()
            result=json.loads((Path(tmp)/'scope.json').read_text())
            self.assertTrue(result['priority']['restored']);self.assertEqual(result['gc_window']['restored_freeze_count'],0)
        self.assertEqual(gc.isenabled(),before);self.assertEqual(gc.get_threshold(),thresholds)

    def run_fake(self,root,source,extra=()):
        for name in ('model','front','glint'):(root/name).write_bytes(b'unit-test-only')
        args=pipeline.parse_arguments(['--output',str(root/'run'),'--npu-model',str(root/'model'),
            '--front-library',str(root/'front'),'--library',str(root/'glint'),'--seconds','0','--stream-output',
            '--freeze-cycle-gc','--precollect','--app-exit','--roi','100','200','64','64','--preview-hz','1',*extra])
        # This lifecycle fixture does not test binary pinning; the official
        # package build checks all actual model/native payload SHA256 values.
        with patch.object(pipeline.os,'sched_getaffinity',return_value={0,1},create=True),patch.object(pipeline.os,'sched_setaffinity',create=True),\
             patch.object(pipeline,'ParallelRuntimeScope',FakeScope),patch.object(pipeline,'thread_inventory',return_value=dict(threads=[])),patch.object(pipeline.hashlib,'sha256',return_value=SimpleNamespace(hexdigest=lambda:'5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c')):
            return pipeline.run(args,source=source,branch_factory=Branch,frontend_factory=Front)

    def test_saved_source_pipeline_pairs_frames_and_closes_all_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Source();result=self.run_fake(Path(tmp),source)
            self.assertTrue(result['completed']);self.assertEqual(result['frames'],5);self.assertEqual(result['raw_glint_frames'],5)
            self.assertTrue(source.closed);self.assertTrue(Branch.last.closed);self.assertTrue(FakeScope.last.closed)
            rows=[json.loads(s) for s in (Path(tmp)/'run/observations.jsonl').read_text().splitlines()]
            self.assertEqual([r['frame'] for r in rows],list(range(5)))
            self.assertEqual(rows[0]['state'],'ACQUIRING');self.assertEqual(rows[-1]['state'],'FINE')
            self.assertEqual(rows[-1]['raw_glint_center'],[131.,231.])

    def test_capture_priority_and_main_path_warmup_are_explicit_and_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Source(count=7)
            result=self.run_fake(Path(tmp),source,('--capture-nice','-10','--warmup-frames','2'))
            self.assertEqual(result['frames'],5);self.assertEqual(result['warmup_frames'],2)
            self.assertEqual(result['config']['result_nice'],-10)
            self.assertEqual(result['result_output']['worker_nice'],-10)
            self.assertEqual(FakeScope.last.args[-1],-10)
            warm=json.loads((Path(tmp)/'run/warmup.json').read_text())
            self.assertEqual(len(warm['frames']),2);self.assertFalse(warm['published'])
            rows=[json.loads(x) for x in (Path(tmp)/'run/observations.jsonl').read_text().splitlines()]
            self.assertEqual([r['frame'] for r in rows],list(range(5)))
            self.assertEqual(rows[0]['state'],'ACQUIRING')
            self.assertTrue(source.closed)
            self.assertTrue(json.loads((Path(tmp)/'run/cleanup.json').read_text())['affinity_restored'])
            self.assertFalse(json.loads((Path(tmp)/'run/cleanup.json').read_text())['errors'])

    def test_source_failure_drains_writers_and_restores_owners(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Source(fail=True)
            with self.assertRaisesRegex(RuntimeError,'injected source failure'):self.run_fake(Path(tmp),source)
            self.assertTrue(source.closed);self.assertTrue(Branch.last.closed);self.assertTrue(FakeScope.last.closed)
            self.assertFalse(json.loads((Path(tmp)/'run/cleanup.json').read_text())['errors'])

    def test_preserved_warm_history_still_measures_current_pixels_and_rebases_ids(self):
        class MovingSource(Source):
            def read(self):
                if self.left==3:
                    self.raw[:64]=16;self.raw[30:33,34:37]=235
                return super().read()
        with tempfile.TemporaryDirectory() as tmp:
            result=self.run_fake(Path(tmp),MovingSource(6),('--warmup-frames','3','--warmup-state','preserve','--result-wakeup','socket'))
            rows=[json.loads(s) for s in (Path(tmp)/'run/observations.jsonl').read_text().splitlines()]
            warm=json.loads((Path(tmp)/'run/warmup.json').read_text())
            self.assertEqual(result['frames'],3);self.assertEqual(rows[0]['state'],'FINE')
            self.assertEqual(rows[0]['stage'],'LOCAL');self.assertEqual(rows[0]['raw_glint_center'],[135.,231.])
            self.assertEqual([r['frame'] for r in rows],[0,1,2]);self.assertEqual(Branch.last.offers,[0,1,2])
            self.assertLess(warm['frames'][-1]['read_ns'],rows[0]['pts'])
            self.assertFalse(warm['separate_tracker']);self.assertEqual(warm['sequence_rebase']['offset'],-3)
            self.assertEqual(warm['sequence_rebase']['NPU_warmup_requests'],0)

    def test_preserved_lock_never_fills_missing_current_pixel(self):
        class GoneSource(Source):
            def read(self):
                if self.left==1:self.raw[:64]=16
                return super().read()
        with tempfile.TemporaryDirectory() as tmp:
            result=self.run_fake(Path(tmp),GoneSource(4),('--warmup-frames','3','--warmup-state','preserve'))
            rows=[json.loads(s) for s in (Path(tmp)/'run/observations.jsonl').read_text().splitlines()]
            self.assertEqual(result['frames'],1);self.assertEqual(result['raw_glint_frames'],0)
            self.assertIsNone(rows[0]['raw_glint_center']);self.assertFalse(rows[0]['prediction_used'])

    def test_startup_failure_closes_npu_without_opening_source(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(Branch,'fail',True):
            source=Source()
            with self.assertRaisesRegex(RuntimeError,'injected NPU startup failure'):self.run_fake(Path(tmp),source)
            self.assertTrue(Branch.last.closed);self.assertFalse(source.closed)


if __name__=='__main__':unittest.main()
