from pathlib import Path
import gc,json,sys,tempfile,threading,time,unittest,weakref
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from continuous_trace import BoundedWriter,JsonlWriter,PreviewWriter,Histogram,validate_streams
from slot_preview import SlotPreview
from tracking_runtime import CaptureGcWindow,RuntimeMemory
from gc_timing_probe import GcTimingProbe


class ContinuousTraceTests(unittest.TestCase):
    def test_identity_event_snapshot_is_saved_when_periodic_sampling_is_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);shape=(390,1300);spool=PreviewWriter(root,shape,2)
            preview=SlotPreview(shape,0,spool=spool);image=np.full(shape,90,np.uint8);released=[]
            for i in range(3):
                preview.complete(image,dict(frame=i,pts=1000+i),None,lambda:released.append(1),force=i==1)
            preview.materialize(None)
            rows=[json.loads(x) for x in (root/'preview-samples.jsonl').read_text().splitlines()]
            self.assertEqual([x['frame'] for x in rows],[1]);self.assertEqual(rows[0]['trigger'],'identity_event')
            self.assertEqual((root/'preview.raw').stat().st_size,image.nbytes);self.assertEqual(len(released),3)
    def test_pc_materialization_keeps_pts_and_preview_pixels(self):
        import cv2
        from materialize_continuous_capture import materialize
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';source.mkdir();destination=Path(tmp)/'result'
            producer=[];rows=[];samples=[]
            raw=np.full((390,1300),128,np.uint8);raw[:260]=100
            for i in range(2):
                ns=1000000000+i*33333333
                producer.append(dict(frame=i,source_ns=ns,frame_to_shared_ms=2.,frame_access_ms=1.,roi_convert_ms=1.,rgb_input_ms=1.))
                rows.append(dict(frame=i,pts=ns,transport_sequence=i,slot_generation=1,done_ns=ns+20000000,source_age_ms=20.,b_total_ms=6.,npu_forward_ms=8.,preview_copy_ms=.1))
                samples.append(dict(frame=i,source_ns=ns,preview_index=i))
            for name,data in [('producer.jsonl',producer),('observations.jsonl',rows),('preview-samples.jsonl',samples)]:
                (source/name).write_text(''.join(json.dumps(r)+'\n' for r in data))
            (source/'summary.json').write_text(json.dumps(dict(completed=True,frames=2,previews=2)))
            (source/'preview.json').write_text(json.dumps(dict(sample_count=2,raw_shape=[390,1300],encoding='NV21',requested_hz=5)))
            (source/'preview.raw').write_bytes(raw.tobytes()*2)
            for role in ['producer','consumer']:(source/(role+'-gc.json')).write_text('{}')
            summary=json.loads((source/'summary.json').read_text())
            summary['config']=dict(fixture=dict(crop_xywh=[400,460,1300,260]))
            (source/'summary.json').write_text(json.dumps(summary))
            self.assertEqual(materialize(source,destination)['frames'],2)
            expected=cv2.resize(cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21),(650,130)).tobytes()*2
            self.assertEqual((destination/'preview.bgr').read_bytes(),expected)
            self.assertEqual(json.loads((destination/'preview.json').read_text())['samples'],samples)
            self.assertFalse(json.loads((destination/'summary.json').read_text())['quantiles_approximate'])

    def test_full_queue_applies_backpressure_without_losing_or_reordering(self):
        entered=threading.Event();release=threading.Event();written=[]
        def write(item):
            entered.set();release.wait(3);written.append(item)
        writer=BoundedWriter(write,lambda:None,1)
        writer.submit(0);self.assertTrue(entered.wait(2));writer.submit(1)
        producer=threading.Thread(target=lambda:writer.submit(2));producer.start()
        time.sleep(.02)
        try:
            self.assertTrue(producer.is_alive());self.assertEqual(writer.queue.qsize(),1)
        finally:release.set();producer.join(3)
        info=writer.close()
        self.assertEqual(written,[0,1,2]);self.assertEqual(info['written'],3)
        self.assertGreaterEqual(info['backpressure_events'],1);self.assertLessEqual(info['queue_high_water'],1)

    def test_storage_failure_is_reported_instead_of_claiming_a_complete_trace(self):
        def fail(item):raise OSError('disk full')
        writer=BoundedWriter(fail,lambda:None,1);writer.submit(1)
        writer.thread.join(2)
        with self.assertRaisesRegex(RuntimeError,'Background recorder failed'):writer.close()
        self.assertEqual(writer.written,0)

    def test_preview_stream_owns_pixels_and_preserves_every_sample_pts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);shape=(390,1300)
            spool=PreviewWriter(root,shape,2);preview=SlotPreview(shape,5,spool=spool)
            image=np.zeros(shape,np.uint8);released=[]
            for i in range(10):
                image.fill(20+i)
                preview.complete(image,dict(frame=i,pts=i*200000000),None,lambda:(released.append(1),image.fill(0)))
                self.assertEqual(preview.pending,[]);self.assertEqual(preview.meta,[]);self.assertEqual(preview.previews,[])
            info=preview.materialize(None);self.assertEqual(info['frames'],10)
            raw=np.frombuffer((root/'preview.raw').read_bytes(),np.uint8).reshape(10,*shape)
            self.assertEqual(raw[:,0,0].tolist(),list(range(20,30)))
            rows=[json.loads(x) for x in (root/'preview-samples.jsonl').read_text().splitlines()]
            self.assertEqual([x['source_ns'] for x in rows],[i*200000000 for i in range(10)])
            self.assertEqual(len(released),10);self.assertEqual(info['writer']['submitted'],info['writer']['written'])

    def test_jsonl_pairing_rejects_missing_and_reordered_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=JsonlWriter(root/'producer.jsonl',2);b=JsonlWriter(root/'observations.jsonl',2)
            for i in range(50):
                a.submit(dict(frame=i,source_ns=100+i))
                b.submit(dict(frame=i,transport_sequence=i,slot_generation=i//2+1,pts=100+i))
            a.close();b.close();self.assertEqual(validate_streams(root),50)
            lines=(root/'observations.jsonl').read_text().splitlines();lines[-2:]=lines[-2:][::-1]
            (root/'observations.jsonl').write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(RuntimeError,'pairing mismatch'):validate_streams(root)
            (root/'observations.jsonl').write_text('\n'.join(lines[:-2])+'\n')
            with self.assertRaisesRegex(RuntimeError,'count mismatch'):validate_streams(root)

    def test_histogram_quantiles_are_explicitly_bounded_not_reported_as_exact(self):
        h=Histogram();values=np.linspace(1,100,10001)
        for v in values:h.add(float(v))
        result=h.result()
        for q,key in [(.5,'p50'),(.95,'p95'),(.99,'p99')]:
            self.assertLessEqual(abs(result[key]-np.percentile(values,q*100)),.05)
        self.assertEqual(result['max'],100);self.assertEqual(result['quantile_bin_ms'],.05)
        overflow=Histogram();overflow.add(1500)
        self.assertIsNone(overflow.result()['p95']);self.assertEqual(overflow.result()['max'],1500)

    def test_freezing_startup_still_collects_new_cycles_and_restores_state(self):
        class Node:pass
        enabled=gc.isenabled();thresholds=gc.get_threshold()
        window=CaptureGcWindow(freeze=True)
        try:
            gc.enable();window.start();self.assertTrue(gc.isenabled());self.assertGreater(gc.get_freeze_count(),0)
            node=Node();node.cycle=node;ref=weakref.ref(node);del node
            gc.collect();self.assertIsNone(ref())
        finally:
            result=window.finish();gc.enable() if enabled else gc.disable()
        self.assertEqual(result['restored_freeze_count'],0);self.assertEqual(gc.get_threshold(),thresholds)

    def test_diagnostic_histories_have_caps_and_keep_aggregate_counts(self):
        memory=RuntimeMemory(interval_ns=0,max_samples=3)
        for i in range(20):memory.sample(i)
        self.assertEqual(len(memory.samples),3);self.assertEqual(memory.result()['total_samples'],20)
        probe=GcTimingProbe(max_events=2)
        for _ in range(5):probe.callback('start',dict(generation=0));probe.callback('stop',dict(generation=0))
        result=probe.stop();self.assertEqual(len(result['events']),2);self.assertEqual(result['event_count'],5);self.assertEqual(result['omitted_older_events'],3)
