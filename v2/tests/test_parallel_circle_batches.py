from pathlib import Path
import sys
import threading
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from parallel_circle_batches import ParallelCircleBatches


class CircleBatchesTests(unittest.TestCase):
    def test_two_lanes_overlap_and_return_in_seed_order(self):
        barrier=threading.Barrier(2);calls=[]
        def native(gray,seed,**kwargs):
            calls.append(threading.get_native_id());barrier.wait(2.)
            return dict(center=list(seed)),'supported'
        batch=ParallelCircleBatches(native);gray=np.zeros((8,8),np.uint8);gray.flags.writeable=False
        try:
            result=batch.batch(gray,[(0,1),(2,3)],support_ring_radius=4.)
            self.assertEqual([r[0]['center'] for r in result],[[0,1],[2,3]]);self.assertEqual(len(set(calls)),2)
            self.assertGreater(batch.profile()[0]['overlap_ms'],0)
        finally:batch.close()

    def test_caller_error_still_joins_helper_before_releasing_frame(self):
        entered=threading.Event();release=threading.Event();finished=threading.Event()
        def native(gray,seed,**kwargs):
            if seed[0]==1:
                entered.set();release.wait(2.);finished.set();return None,'weak'
            self.assertTrue(entered.wait(2.));raise ValueError('caller error')
        batch=ParallelCircleBatches(native)
        timer=threading.Timer(.05,release.set);timer.start()
        try:
            with self.assertRaisesRegex(ValueError,'caller error'):batch.batch(np.zeros((8,8)),[(0,0),(1,0)],support_ring_radius=4.)
            self.assertTrue(finished.is_set());self.assertFalse(batch.active)
        finally:timer.cancel();batch.close()

    def test_helper_error_propagates_and_shared_diagnostics_are_rejected(self):
        def native(gray,seed,**kwargs):
            if seed[0]==1:raise RuntimeError('helper error')
            return None,'weak'
        batch=ParallelCircleBatches(native)
        try:
            with self.assertRaisesRegex(RuntimeError,'helper error'):batch.batch(None,[(0,0),(1,0)],support_ring_radius=4.)
            self.assertFalse(batch.active)
            with self.assertRaises(ValueError):batch.batch(None,[(0,0),(1,0)],diagnostics={},support_ring_radius=4.)
            with self.assertRaises(ValueError):batch.batch(None,[(0,0),(1,0)])
        finally:batch.close()
        with self.assertRaises(RuntimeError):batch.batch(None,[(0,0),(1,0)],support_ring_radius=4.)

    def test_optional_ellipse_lanes_preserve_current_pixel_fits(self):
        from test_support_boundary import fixture
        from refine_support_ellipse import refine_support_ellipse
        gray,truth=fixture(a=45.,b=43.,shadow=False);seeds=[truth+[-1.,0.],truth+[1.,0.]]
        expected=[refine_support_ellipse(gray,s,(32,62),initial_ellipse=dict(center=s.tolist(),diameters=[88.,88.],angle_deg=0.),continuation_only=True) for s in seeds]
        batch=ParallelCircleBatches(None,parallel_ellipses=True)
        try:
            actual=batch.ellipse_batch(gray,seeds,(32,62),88.)
            for (a,reason),(b,control) in zip(actual,expected):
                self.assertEqual(reason,control);self.assertIsNotNone(a);self.assertIsNotNone(b)
                np.testing.assert_allclose(a['center'],b['center'],atol=1e-8,rtol=0)
            self.assertEqual(batch.history[0]['family'],'ellipse')
        finally:batch.close()

if __name__=='__main__':unittest.main()
