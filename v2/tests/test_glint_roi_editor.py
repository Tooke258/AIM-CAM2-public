"""Regression for panel edits that previously rejected 1800/1920px widths."""
from pathlib import Path
import sys,tempfile,unittest
V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2/'tools'));sys.path.insert(0,str(V2/'maixcam2_glint_app'))
from roi_geometry import validate_roi,edit_roi,from_settings
from glint_settings import DEFAULTS,apply_edit,validate,save,load

class RoiEditorTests(unittest.TestCase):
    def setUp(self):self.settings=dict(DEFAULTS,roi_x=310,roi_y=410,roi_w=1300,roi_h=260,port=18766)

    def test_wide_edit_from_nonzero_origin_reaches_right_edge(self):
        for origin in (310,400):
            for width,expected_x in ((1800,120),(1920,0)):
                with self.subTest(origin=origin,width=width):
                    result=apply_edit(dict(self.settings,roi_x=origin),'roi_w',str(width))
                    self.assertEqual(from_settings(result),[expected_x,410,width,260])
                    self.assertEqual(result['roi_x']+result['roi_w'],1920)
                    self.assertEqual(result['port'],18766)
        self.assertEqual(self.settings['roi_x'],310)

    def test_fit_keeps_origin_when_the_new_size_already_fits(self):
        self.assertEqual(edit_roi([310,410,1300,260],'roi_w',1600),[310,410,1600,260])

    def test_position_and_height_edits_fit_the_other_dimension(self):
        self.assertEqual(from_settings(apply_edit(self.settings,'roi_x','1800')),[1800,410,120,260])
        self.assertEqual(from_settings(apply_edit(self.settings,'roi_y','1016')),[310,1016,1300,64])
        self.assertEqual(from_settings(apply_edit(self.settings,'roi_h','1080')),[310,0,1300,1080])

    def test_invalid_input_leaves_original_settings_unchanged(self):
        original=dict(self.settings)
        for key,value in (('roi_w','1922'),('roi_w','1801'),('roi_w','62'),('roi_x','1920'),('roi_h','0'),('roi_w','oops')):
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):apply_edit(self.settings,key,value)
            self.assertEqual(self.settings,original)

    def test_full_frame_can_be_entered_sequentially_and_persisted(self):
        result=apply_edit(apply_edit(self.settings,'roi_w','1920'),'roi_h','1080')
        self.assertEqual(from_settings(result),[0,0,1920,1080])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'settings.json';save(path,result)
            restored,message=load(path)
            self.assertIsNone(message);self.assertEqual(restored,result)

    def test_external_geometry_remains_strict(self):
        with self.assertRaises(ValueError):validate_roi([310,410,1800,260])
        with self.assertRaises(ValueError):validate(dict(self.settings,roi_w=1920))
        for field in ('roi_x','roi_y','roi_w','roi_h'):
            with self.subTest(field=field),self.assertRaises(ValueError):edit_roi([0,0,1920,1080],field,True)

if __name__=='__main__':unittest.main()
