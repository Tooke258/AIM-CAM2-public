from pathlib import Path
import json,sys,tempfile,threading,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from triggered_nv21_evidence import TriggeredNv21Evidence


def result(f,missing=False):
    return dict(frame=f,pts=1000+f,stage='NONE' if missing else 'LOCAL',raw_glint_center=None if missing else [3.,3.],
        current_observed=not missing,searches=[dict(stage='LOCAL',rect=[0,0,8,4],reason='test',candidates=[])])


class EvidenceTests(unittest.TestCase):
    def test_trigger_preserves_pre_and_post_pixels_and_owned_audits(self):
        e=TriggeredNv21Evidence((6,8),2,3,expected_region=[0,0,7,4]);raw=np.zeros((6,8),np.uint8)
        for f in range(12):
            raw.fill(f);e.push(raw,f,1000+f);r=result(f,missing=f==5);e.attach(f,1000+f,r);r['stage']='mutated'
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'evidence';meta=e.save(out);self.assertEqual(e.save(out),meta)
            rows=[json.loads(x) for x in (out/'frames.jsonl').read_text().splitlines()]
            pixels=np.fromfile(out/'frames.nv21',np.uint8).reshape(-1,6,8)
            self.assertEqual([r['frame_id'] for r in rows],list(range(3,9)))
            for r,p in zip(rows,pixels):self.assertTrue(np.all(p==r['frame_id']));self.assertNotEqual(r['audit']['stage'],'mutated')
            self.assertTrue(meta['frozen']);self.assertEqual(meta['pixel_copies'],9);self.assertEqual(meta['capture_frames_seen'],12)
            with self.assertRaises(RuntimeError):e.push(raw,12,1012)

    def test_no_trigger_retains_latest_bounded_window(self):
        e=TriggeredNv21Evidence((6,8),1,1)
        for f in range(9):e.push(np.full((6,8),f,np.uint8),f,1000+f);e.attach(f,1000+f,result(f))
        with tempfile.TemporaryDirectory() as tmp:
            m=e.save(Path(tmp)/'event');self.assertIsNone(m['trigger']);self.assertEqual(m['first_frame'],6);self.assertEqual(m['stored_frames'],3)

    def test_source_order_owner_and_audit_identity_fail_explicitly(self):
        e=TriggeredNv21Evidence((6,8),1,1);raw=np.zeros((6,8),np.uint8);e.push(raw,0,1000)
        with self.assertRaises(ValueError):e.attach(1,1001,result(1))
        with self.assertRaises(ValueError):e.push(raw,2,1002)
        errors=[]
        def other():
            try:e.attach(0,1000,result(0))
            except RuntimeError as x:errors.append(str(x))
        t=threading.Thread(target=other);t.start();t.join();self.assertEqual(len(errors),1)

    def test_audit_is_bounded_and_marks_truncation(self):
        e=TriggeredNv21Evidence((6,8),0,0);e.push(np.zeros((6,8),np.uint8),0,1000)
        r=result(0);r['searches'][0]['candidates']=[dict(center=[1.,1.]) for _ in range(300)]
        e.attach(0,1000,r)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'event';e.save(out);a=json.loads((out/'frames.jsonl').read_text())['audit']
            self.assertTrue(a['candidate_audit_truncated']);self.assertEqual(len(a['searches'][0]['candidates']),256)

    def test_invalid_geometry_and_memory_budget_rejected(self):
        for shape in [(5,8),(6,7),(0,8)]:
            with self.assertRaises(ValueError):TriggeredNv21Evidence(shape)
        with self.assertRaises(ValueError):TriggeredNv21Evidence((240,1450),max_bytes=1000)


if __name__=='__main__':unittest.main()
