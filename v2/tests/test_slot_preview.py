import sys,unittest,zlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from slot_preview import SlotPreview,diagnostic_crc


class SlotPreviewTests(unittest.TestCase):
    def test_released_slot_may_be_overwritten_without_changing_preview(self):
        rng=np.random.default_rng(1122)
        for native in (False,True):
            source=rng.integers(0,256,(390,1300) if native else (260,1300,3),dtype=np.uint8)
            original=source.copy();events=[]
            class Front:
                def crop(self,raw,*args):
                    events.append('convert')
                    np.testing.assert_array_equal(raw,original)
                    return np.repeat(raw[:260,:,None],3,axis=2)
            front=Front() if native else None
            baseline=SlotPreview(source.shape,5)
            sample=dict(frame=7,pts=1000000000)
            baseline.complete(source,sample,front,lambda:None)
            events.clear()
            candidate=SlotPreview(source.shape,5,True)
            def release():events.append('release');source.fill(0)
            candidate.complete(source,sample,front,release)
            self.assertEqual(baseline.previews,candidate.previews)
            self.assertEqual(baseline.meta,candidate.meta)
            self.assertEqual(events,['release','convert'] if native else ['release'])
            self.assertFalse(np.shares_memory(candidate.owned,source))

    def test_sampling_and_zero_preview_still_release_exactly_once(self):
        image=np.zeros((260,1300,3),np.uint8)
        for hz in (0,5):
            preview=SlotPreview(image.shape,hz,True);releases=[]
            for i,pts in enumerate((0,100000000,200000000)):
                preview.complete(image,dict(frame=i,pts=pts),None,lambda:releases.append(1))
            self.assertEqual(len(releases),3)
            self.assertEqual([m['frame'] for m in preview.meta],[] if hz==0 else [0,2])

    def test_disabled_crc_performs_no_hash_and_is_explicitly_missing(self):
        image=np.arange(100,dtype=np.uint8)
        expected=zlib.crc32(image)
        with patch('slot_preview.zlib.crc32',return_value=expected) as crc:
            self.assertIsNone(diagnostic_crc(image,False));crc.assert_not_called()
            self.assertEqual(diagnostic_crc(image,True),expected);crc.assert_called_once()

    def test_deferred_frames_keep_pixels_and_order_until_after_capture(self):
        for native in (False,True):
            shape=(390,1300) if native else (260,1300,3)
            image=np.zeros(shape,np.uint8);calls=[]
            class Front:
                def crop(self,raw,*args):
                    calls.append(int(raw[0,0]))
                    return np.repeat(raw[:260,:,None],3,axis=2)
            front=Front() if native else None
            inline=SlotPreview(shape,5,True)
            deferred=SlotPreview(shape,5,deferred=True)
            for i in range(4):
                image.fill(50+i)
                sample=dict(frame=i,pts=i*200000000)
                inline.complete(image,sample,front,lambda:None)
                previous=len(calls)
                row=deferred.complete(image,sample,front,lambda:image.fill(0))
                self.assertEqual(len(calls),previous)
                self.assertEqual(row['preview_render_ms'],0)
                self.assertEqual(deferred.pending[i].flat[0],50+i)
                self.assertFalse(np.shares_memory(image,deferred.pending[i]))
            self.assertEqual(len(deferred.previews),0)
            self.assertEqual(deferred.retained_bytes,4*image.nbytes)
            info=deferred.materialize(front)
            self.assertEqual(info['frames'],4)
            self.assertEqual(deferred.pending_bytes,0)
            self.assertEqual(deferred.pending,[])
            self.assertEqual(deferred.previews,inline.previews)
            self.assertEqual(deferred.meta,inline.meta)
            self.assertEqual(deferred.retained_bytes,4*650*130*3)
            self.assertEqual(deferred.materialize(front)['frames'],0)
