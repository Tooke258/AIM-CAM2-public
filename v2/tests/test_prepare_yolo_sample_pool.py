from pathlib import Path
import json,sys,tempfile,unittest,hashlib
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_yolo_sample_pool import prepare,sparse_ids

class SamplePoolTests(unittest.TestCase):
    def setup_source(self,root,embedded_holdout=False):
        held=root/'held.raw';held.write_bytes(bytes(390*1920))
        index=root/'held.jsonl';index.write_text(json.dumps(dict(frame=0,source_ns=1))+'\n')
        case=root/'case';case.mkdir()
        w,h=(1920,260) if embedded_holdout else (64,64)
        pixels=np.full((2,h*3//2,w),100,np.uint8)
        if embedded_holdout:pixels[1]=0
        payload=case/'source.nv21';pixels.tofile(payload)
        sha=hashlib.sha256(payload.read_bytes()).hexdigest()
        meta=dict(source_size=[w,h],frames=2,timestamps=[dict(source_read_return_ns=100),dict(source_read_return_ns=200)])
        (case/'case.json').write_text(json.dumps(meta))
        source=dict(kind='source_probe',directory=str(case),payload_sha256=sha,frames=2,session='s',roi=[0,0,w,h],settings={},campaign='one_campaign')
        inv=root/'inventory.json';inv.write_text(json.dumps(dict(sources=[source])))
        return held,index,inv,source,pixels
    def test_pending_image_is_lossless_and_not_exported_as_negative(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);held,index,inv,source,pixels=self.setup_source(root)
            result=prepare(inv,root/'pool',held,index)
            row=json.loads((root/'pool/manifest.json').read_text())['samples'][0]
            self.assertEqual(result['candidate_images'],1);self.assertEqual(result['training_ready_images'],0)
            self.assertIsNone(row['annotation_boxes']);self.assertFalse(row['training_eligible'])
            self.assertEqual(row['source_frame_id'],1);self.assertEqual(row['read_return_ns'],200)
            self.assertFalse(list((root/'pool').rglob('*.txt')))
            np.testing.assert_array_equal(cv2.imread(str(root/'pool'/row['image'])),cv2.cvtColor(pixels[1],cv2.COLOR_YUV2BGR_NV21))
    def test_whole_holdout_payload_cannot_enter_pool(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);held,index,inv,source,_=self.setup_source(root)
            source['payload_sha256']=hashlib.sha256(held.read_bytes()).hexdigest();inv.write_text(json.dumps(dict(sources=[source])))
            with self.assertRaisesRegex(ValueError,'Frozen regression'):prepare(inv,root/'pool',held,index)
    def test_repackaged_heldout_frame_cannot_enter_pool(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);held,index,inv,_,_=self.setup_source(root,True)
            with self.assertRaisesRegex(ValueError,'held-out raw frame'):prepare(inv,root/'pool',held,index)
    def test_corrupt_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);held,index,inv,source,_=self.setup_source(root)
            source['payload_sha256']='bad';inv.write_text(json.dumps(dict(sources=[source])))
            with self.assertRaisesRegex(ValueError,'integrity'):prepare(inv,root/'pool',held,index)
    def test_existing_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);held,index,inv,_,_=self.setup_source(root);(root/'pool').mkdir()
            with self.assertRaises(FileExistsError):prepare(inv,root/'pool',held,index)
    def test_spacing_uses_recorded_times(self):
        self.assertEqual(sparse_ids([0,100_000_000,600_000_000,1_050_000_000]),[0,2,3])
        with self.assertRaises(ValueError):sparse_ids([2,1])

if __name__=='__main__':unittest.main()
