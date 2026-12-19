from pathlib import Path
import sys,time,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from async_yolo import LatestYolo

class HeldBackend:
    def __init__(self,entered,release):self.entered,self.release=entered,release
    def __call__(self,image,frame,pts):
        if frame==0:self.entered.set();self.release.wait(5)
        x=float(image[0,0])
        return dict(frame=frame,pts=pts,candidates=[dict(box=[x,0.,x+1,1.],confidence=.8)])
def held_backend(entered,release):return HeldBackend(entered,release)
def bad_initializer():raise RuntimeError('test initialization failure')
class InvalidBackend:
    def __init__(self,mode):self.mode=mode
    def __call__(self,image,frame,pts):
        if self.mode=='nan':return dict(frame=frame,pts=pts,candidates=[dict(box=[0,0,1,1],confidence=float('nan'))])
        return dict(frame=frame,pts=pts,candidates=[dict(box=[i,0,i+1,1],confidence=.8) for i in range(33)])
def invalid_backend(mode):return InvalidBackend(mode)

class AsyncYoloTests(unittest.TestCase):
    def setUp(self):
        import multiprocessing as mp
        self.ctx=mp.get_context('spawn');self.entered=self.ctx.Event();self.release=self.ctx.Event()
        self.worker=LatestYolo((4,6),held_backend,dict(entered=self.entered,release=self.release),context=self.ctx)
        self.worker.start()
    def tearDown(self):self.release.set();self.worker.close()
    def offer(self,value,frame,pts):
        deadline=time.monotonic()+2
        while not self.worker.offer(np.full((4,6),value,np.uint8),frame,pts):
            if time.monotonic()>deadline:self.fail('Admission timeout')
            time.sleep(.001)
    def wait_result(self,frame,pts):
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            q=self.worker.lookup(frame,pts,max_age_ns=10**12,max_frame_lag=100)
            if q['result'] and q['result']['frame']==frame:return q
            time.sleep(.002)
        self.fail('Result timeout')
    def test_main_keeps_offering_while_npu_is_held_and_pending_is_latest_only(self):
        self.offer(0,0,0);self.assertTrue(self.entered.wait(2))
        for i in range(1,20):self.offer(i,i,i*100)
        self.assertEqual(self.worker.stats()['processed'],0)
        self.assertGreaterEqual(self.worker.stats()['replaced'],18)
        self.release.set();q=self.wait_result(19,1900)
        self.assertEqual(q['result']['candidates'][0]['box'][0],19.)
        self.assertLessEqual(self.worker.stats()['processed'],2)
    def test_owned_snapshot_survives_caller_mutation(self):
        image=np.full((4,6),7,np.uint8)
        self.assertTrue(self.worker.offer(image,0,100));self.assertTrue(self.entered.wait(2))
        image[:]=99;self.release.set();q=self.wait_result(0,100)
        self.assertEqual(q['result']['candidates'][0]['box'][0],7.)
    def test_source_age_and_frame_rules(self):
        self.release.set();self.offer(2,2,1_000_000);self.wait_result(2,1_000_000)
        self.assertEqual(self.worker.lookup(2,1_000_000)['status'],'exact')
        self.assertEqual(self.worker.lookup(3,34_000_000)['status'],'hint')
        self.assertEqual(self.worker.lookup(3,200_000_000)['status'],'stale')
        self.assertEqual(self.worker.lookup(5,2_000_000)['status'],'stale')
        self.assertEqual(self.worker.lookup(1,900_000)['status'],'future')
        self.assertEqual(self.worker.lookup(2,1_000_001)['status'],'frame_mismatch')
    def test_busy_result_lock_does_not_block_main(self):
        self.worker.shared['result_lock'].acquire()
        try:self.assertEqual(self.worker.lookup(0,0)['status'],'busy')
        finally:self.worker.shared['result_lock'].release()
    def test_partial_failed_copy_is_never_published(self):
        def bad(dest):dest[:]=88;raise ValueError('copy failed')
        with self.assertRaises(ValueError):self.worker.offer_from(0,0,bad)
        self.release.set();self.offer(4,1,100);q=self.wait_result(1,100)
        self.assertEqual(q['result']['candidates'][0]['box'][0],4.)
        self.assertEqual(self.worker.stats()['copy_errors'],1)
    def test_initializer_failure_is_reported_and_closed(self):
        failed=LatestYolo((4,6),bad_initializer,context=self.ctx)
        with self.assertRaises(RuntimeError):failed.start(timeout=2)
        self.assertTrue(failed.closed);self.assertFalse(failed.process.is_alive())
    def test_invalid_or_truncated_proposals_are_never_returned_as_usable(self):
        self.worker.close()
        for mode,status in [('nan','error'),('many','truncated')]:
            self.worker=LatestYolo((4,6),invalid_backend,dict(mode=mode),context=self.ctx);self.worker.start()
            self.offer(1,1,100);deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                result=self.worker.lookup(1,100)
                if result['status']==status:break
                time.sleep(.002)
            self.assertEqual(result['status'],status);self.assertIsNone(result['result'])
            self.worker.close()

if __name__=='__main__':unittest.main()
