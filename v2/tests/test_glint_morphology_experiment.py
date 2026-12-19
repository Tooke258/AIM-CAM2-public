from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from direct_white_glint import DirectGlintConfig,detect_white_plane
from glint_morphology_experiment import detect_morphological_white
from sweep_glint_photometry import LocalPhotometricHold
from sweep_glint_morphology import step_with_retry
from glint_priority_tracker import GlintPriorityTracker


class MorphologyEvidenceTests(unittest.TestCase):
    def test_single_pixel_cannot_become_nine_pixels_of_evidence(self):
        a=np.zeros((24,24),np.uint8);a[12,12]=255
        cfg=DirectGlintConfig(maximum_area=256)
        for op in ['close','dilate']:
            self.assertIsNone(detect_morphological_white(a,cfg,operation=op)['center'])
        self.assertIsNotNone(detect_white_plane(cv2.dilate(a,np.ones((3,3),np.uint8)),cfg)['center'])

    def test_joined_fragment_photometry_is_exactly_original_evidence(self):
        a=np.zeros((24,24),np.uint8);a[12,8]=255;a[12,11]=251
        cfg=DirectGlintConfig(minimum_area=2,maximum_area=256)
        for op in ['close','dilate']:
            c=detect_morphological_white(a,cfg,operation=op)['selected']
            self.assertEqual(c['area_px'],2)
            self.assertEqual(c['mass'],28.)
            self.assertEqual(c['peak'],255)
            self.assertAlmostEqual(c['center'][0],(8*16+11*12)/28)
            self.assertEqual(c['center'][1],12.)

    def test_single_solid_glint_preserves_weighted_center_and_mass(self):
        a=np.zeros((30,30),np.uint8);cv2.circle(a,(15,15),3,250,-1);a[14,16]=255
        cfg=DirectGlintConfig(maximum_area=256)
        ref=detect_white_plane(a,cfg)['selected']
        c=detect_morphological_white(a,cfg)['selected']
        for key in ['center','area_px','mass','peak','box']:
            self.assertEqual(c[key],ref[key])

    def test_mean_gate_still_uses_original_dim_pixels(self):
        a=np.zeros((24,24),np.uint8);a[12,8]=245;a[12,11:14]=242
        cfg=DirectGlintConfig(minimum_area=3,maximum_area=256,minimum_mean_excess=4.)
        self.assertIsNone(detect_morphological_white(a,cfg,kernel_size=5)['center'])

    def test_raw_border_component_remains_rejected(self):
        a=np.zeros((24,24),np.uint8);a[10:14,0:3]=255
        self.assertIsNone(detect_morphological_white(a,DirectGlintConfig())['center'])

    def retry_fixture(self):
        corridor=[0,0,24,24]
        def detector(image,rect,cfg):
            x0,y0,x1,y1=rect
            return detect_white_plane(image[y0:y1,x0:x1],cfg,(x0,y0))
        adapter=LocalPhotometricHold(detector,corridor,4.)
        tracker=GlintPriorityTracker(corridor,DirectGlintConfig(maximum_area=256,minimum_mean_excess=7.),detector=adapter)
        adapter.tracker=tracker;adapter.read_ns=0
        return tracker,adapter,detector

    def test_successful_primary_skips_retry(self):
        t,a,_=self.retry_fixture();image=np.zeros((24,24),np.uint8);image[10:14,10:14]=255
        def forbidden(*args):self.fail('Successful normal path must not retry')
        r,attempted=step_with_retry(t,a,forbidden,image,0,0)
        self.assertFalse(attempted);self.assertIsNotNone(r['raw_glint_center'])
        self.assertEqual(t.hits,1)

    def test_failed_retry_matches_single_failed_step_state(self):
        t,a,detector=self.retry_fixture();image=np.zeros((24,24),np.uint8)
        r,attempted=step_with_retry(t,a,detector,image,0,0)
        self.assertTrue(attempted);self.assertIsNone(r['raw_glint_center'])
        self.assertEqual(t.last_frame,0);self.assertEqual(t.last_pts,0)
        self.assertIsNone(t.observed_pts);self.assertEqual(t.hits,0)
        self.assertIs(a.detector,detector)

    def test_retry_error_restores_primary_failure_state_and_detector(self):
        t,a,detector=self.retry_fixture()
        def broken(*args):raise RuntimeError('fixture failure')
        with self.assertRaises(RuntimeError):step_with_retry(t,a,broken,np.zeros((24,24),np.uint8),0,0)
        self.assertEqual(t.last_frame,0);self.assertIsNone(t.observed_pts)
        self.assertIs(a.detector,detector)


if __name__=='__main__':unittest.main()
