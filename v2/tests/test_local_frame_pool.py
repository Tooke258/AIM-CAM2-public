"""Ownership, latest replacement, ordered state and same-frame joins."""
import multiprocessing as mp
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from local_frame_pool import *


def publish(pool,index):
    lease=pool.acquire_write(index);pool.buffer(lease)[:]=index
    pool.publish_pixels(lease,index*100+1,1,2,0);pool.finish_npu(lease,index,0,1);return lease


class FramePoolTests(unittest.TestCase):
    def pool(self,latest=False):return LocalFramePool(mp.get_context('spawn'),16,20,slots=3,latest=latest)

    def test_latest_never_overwrites_in_use_pixels(self):
        p=self.pool(True);publish(p,1);held=p.claim();publish(p,2);publish(p,3);publish(p,4)
        np.testing.assert_array_equal(p.buffer(held),np.full(16,1,np.uint8))
        p.release(held);new=p.claim();self.assertEqual(new.frame_id,4)
        self.assertEqual(sorted(p.drop_ids[:p.drop_count.value]),[2,3]);p.release(new);p.finish();self.assertIsNone(p.claim())

    def test_lossless_claims_in_order_and_rejects_old_lease(self):
        p=self.pool();publish(p,0);publish(p,1)
        held=p.claim();self.assertEqual(held.frame_id,0);p.release(held)
        new=publish(p,2)
        with self.assertRaises(RuntimeError):p.release(held)
        held=p.claim();self.assertEqual(held.frame_id,1);p.release(held)
        held=p.claim();self.assertEqual(held.frame_id,2);p.release(held)
        self.assertEqual(p.drop_count.value,0)

    def test_npu_must_match_frame_and_finish_before_release(self):
        p=self.pool();lease=p.acquire_write(5);p.publish_pixels(lease,100,101,102,0);held=p.claim()
        with self.assertRaises(ValueError):p.finish_npu(lease,4,0,1)
        with self.assertRaises(RuntimeError):p.release(held)
        p.finish_npu(lease,5,123,2);meta=p.join_npu(held)
        self.assertEqual(meta[NPU_FRAME],5);self.assertEqual(meta[NPU_SIG],123);p.release(held)

    def test_stop_releases_waiters_as_explicit_failure(self):
        p=self.pool();p.stop()
        with self.assertRaises(RuntimeError):p.acquire_write(0)
        with self.assertRaises(RuntimeError):p.claim()


if __name__=='__main__':unittest.main()
