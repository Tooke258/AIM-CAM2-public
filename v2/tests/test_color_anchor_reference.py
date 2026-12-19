"""Independent synthetic geometry, holdout checks and deliberate missing markers."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from color_anchor_reference import *
from color_anchor_continuation import ColorAnchorContinuation


def fixture():
    ref=dict(valid=True,top=dict(coefficients=[.00003,-.06,490.]),bottom=dict(coefficients=[-.000001,-.02,630.]),x_coverage=[382.,1654.],x_support_intervals=[[382.,1654.]])
    records=[dict(id=f'C{2+i%2}-fixture{i}',clip=2+i%2,reference=ref) for i in range(6)]
    model=initial_model(records);image=np.full((1080,1920,3),50,np.uint8)
    return ref,model,image


class ColorAnchorTests(unittest.TestCase):
    def test_geometry_recovered_from_pixels_without_render_labels(self):
        ref,model,image=fixture();painted=paint_edges(image,ref);detector=LocalAnchorReference(model);result=detector.infer_color(painted)
        self.assertTrue(result['valid'],result);self.assertFalse(result['measurement_valid']);self.assertFalse(result['reference_qualified'])
        xx=np.linspace(382,1654,21)
        for edge in EDGES:self.assertLess(np.max(np.abs(np.polyval(result[edge]['coefficients'],xx)-np.polyval(ref[edge]['coefficients'],xx))),1.)
        self.assertEqual(result['sampled_pixels'],9216)

    def test_missing_middle_and_ambiguous_end_marker_rejected(self):
        ref,model,image=fixture();detector=LocalAnchorReference(model)
        for frame in [190,450]:self.assertFalse(detector.infer_color(paint_edges(image,ref,'stress',frame))['valid'])
        self.assertTrue(detector.infer_color(paint_edges(image,ref,'stress',100))['valid'])

    def test_unpainted_frame_never_gets_a_reused_reference(self):
        ref,model,image=fixture();detector=LocalAnchorReference(model)
        self.assertTrue(detector.infer_color(paint_edges(image,ref))['valid'])
        self.assertFalse(detector.infer_color(image)['valid'])

    def test_nv21_local_conversion_and_wrong_modes(self):
        ref,model,image=fixture();detector=LocalAnchorReference(model);y,vu=bgr_to_nv21_planes(paint_edges(image,ref))
        self.assertTrue(detector.infer_nv21(y,vu)['valid'])
        with self.assertRaises(ValueError):detector.infer_color(image[:500])
        with self.assertRaises(ValueError):detector.infer_nv21(y,vu[:100])

    def test_changed_middle_geometry_cannot_be_hidden_by_lookup(self):
        ref,model,image=fixture();painted=paint_edges(image,ref);roi=model['patches']['top'][1]['color_roi'];x,y,w,h=roi
        patch=painted[y:y+h,x:x+w].copy();painted[y:y+h,x:x+w]=np.roll(patch,4,axis=0)
        result=LocalAnchorReference(model).infer_color(painted)
        self.assertFalse(result['valid']);self.assertEqual(result['reason'],'local_model_validation_failed')

    def test_evaluation_frames_cannot_enter_table_builder(self):
        ref,model,image=fixture()
        with self.assertRaises(ValueError):initial_model([dict(id=str(i),clip=5,reference=ref) for i in range(6)])

    def test_continuation_reacquires_translation_without_full_width_scan(self):
        ref,model,image=fixture();detector=ColorAnchorContinuation(model)
        for edge in EDGES:ref[edge]['coefficients'][2]+=50
        y,vu=bgr_to_nv21_planes(paint_edges(image,ref));result=detector.infer_nv21(y,vu)
        self.assertTrue(result['valid'],result);self.assertEqual(result['local_path'],'reacquire')
        self.assertTrue(detector.infer_nv21(y,vu)['valid'])
        blank_y,blank_vu=bgr_to_nv21_planes(image)
        self.assertFalse(detector.infer_nv21(blank_y,blank_vu)['valid'])

    def test_initialization_prefers_known_local_region_over_distractors(self):
        ref,model,image=fixture();painted=paint_edges(image,ref)
        cv2.line(painted,(480,350),(1560,350),PALETTE['top'],6)
        y,vu=bgr_to_nv21_planes(painted);result=ColorAnchorContinuation(model).infer_nv21(y,vu)
        self.assertTrue(result['valid'],result);self.assertEqual(result['local_path'],'local')


if __name__=='__main__':unittest.main()
