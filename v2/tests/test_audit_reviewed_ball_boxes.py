from pathlib import Path
import sys,tempfile,unittest,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_reviewed_ball_boxes import iou,match_boxes,verify_export
from sample_box_review import ReviewStore,sha

class ReviewedBoxAuditTests(unittest.TestCase):
    def test_overlap_and_disjoint_boxes(self):
        self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1)
        self.assertAlmostEqual(iou([0,0,10,10],[5,0,15,10]),1/3)
        self.assertEqual(iou([0,0,10,10],[10,0,20,10]),0)
    def test_two_predictions_cannot_both_match_one_ball(self):
        props=[dict(box_xyxy=[0,0,10,10]),dict(box_xyxy=[1,0,11,10])]
        self.assertEqual(match_boxes([[0,0,10,10]],props),dict(tp=1,fp=1,fn=0))
    def test_empty_predictions_do_not_imply_empty_truth(self):
        self.assertEqual(match_boxes([[0,0,10,10]],[]),dict(tp=0,fp=0,fn=1))
    def test_export_image_and_coordinate_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'images').mkdir();image=root/'images/a.png';image.write_bytes(b'fixture')
            sample=dict(sample_id='a',role='unlabelled_candidate',image='images/a.png',image_sha256=sha(image),image_size=[100,80],split_group='campaign',source_frame_id=1)
            (root/'manifest.json').write_text(json.dumps(dict(schema='aim-yolo-unlabelled-pool-v1',samples=[sample])))
            store=ReviewStore(root);store.save('a',dict(status='positive',boxes=[[10,20,30,40]],all_balls_confirmed=True),0)
            out=Path(store.export()['directory']);self.assertTrue(verify_export(out,store)['verified'])
            label=out/'labels/a.txt';saved=label.read_text();label.write_text('0 .1 .2 .3 .4\n')
            with self.assertRaises(ValueError):verify_export(out,store)
            label.write_text(saved);(out/'images/a.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_export(out,store)

if __name__=='__main__':unittest.main()
