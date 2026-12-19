from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from bearing_output import BearingOutput
from test_pixel_bearing import config


def output_config():
    return dict(format_version=1,kind='signed_planar_bearing',unit='rad',axis_id='camera_xz',positive_axis_camera_xy=[1.,0.],axis_reference_qualified=True)


def producer(camera=None,settings=None):
    return BearingOutput(camera or config(),settings or output_config(),
        dict(clock_id='test',timestamp_reference='video_pts',exposure_timestamp_valid=False),[1920,1080])


class Output(unittest.TestCase):
    def test_crossing_optical_axis_changes_sign_continuously(self):
        p=producer();values=[]
        for i,x in enumerate([959.,960.,961.]):
            packet,_=p.process(i,i+1,[x,540.],True);values.append(packet['alpha_rad'])
        self.assertLess(values[0],0);self.assertEqual(values[1],0);self.assertGreater(values[2],0)
        self.assertAlmostEqual(values[2],math.atan(.001));self.assertAlmostEqual(values[0],-values[2])

    def test_total_offaxis_is_not_the_signed_planar_angle(self):
        packet,diagnostic=producer().process(0,1,[960.,740.],True)
        self.assertEqual(packet['alpha_rad'],0.)
        self.assertAlmostEqual(diagnostic['cross_axis_rad'],math.atan(.2))
        self.assertAlmostEqual(diagnostic['offaxis_magnitude_rad'],math.atan(.2))

    def test_fixed_axis_direction_can_be_reversed(self):
        settings=output_config();settings['positive_axis_camera_xy']=[-2.,0.]
        packet,_=producer(settings=settings).process(0,1,[1060.,540.],True)
        self.assertAlmostEqual(packet['alpha_rad'],-math.atan(.1))

    def test_lost_or_predicted_center_never_reuses_previous_angle(self):
        p=producer();p.process(0,1,[1000.,540.],True)
        for i,center,supported,predicted in [(1,None,False,False),(2,[1000.,540.],False,False),(3,[1000.,540.],True,True)]:
            packet,_=p.process(i,i+1,center,supported,predicted)
            self.assertIsNone(packet['alpha_rad']);self.assertFalse(packet['angle_valid'])

    def test_angle_does_not_require_distance_pitch_or_kinematics(self):
        camera=config();camera['qualification']['intrinsics_calibrated']=True;camera['qualification']['center_projection_qualified']=True
        self.assertIsNone(camera['rail']['pivot_camera_m'])
        packet,_=producer(camera).process(0,1,[1000.,540.],True)
        self.assertTrue(packet['angle_valid']);self.assertEqual(set(packet),{'frame_id','timestamp_ns','alpha_rad','angle_valid','reason'})

    def test_candidate_and_unqualified_axis_cannot_claim_valid_angles(self):
        camera=config();camera['qualification']['intrinsics_calibrated']=True;camera['qualification']['center_projection_qualified']=True
        settings=output_config();settings['axis_reference_qualified']=False
        packet,_=producer(camera,settings).process(0,1,[1000.,540.],True);self.assertFalse(packet['angle_valid'])
        camera['candidate_only']=True
        packet,_=producer(camera).process(0,1,[1000.,540.],True)
        self.assertIsNotNone(packet['alpha_rad']);self.assertFalse(packet['angle_valid'])

    def test_sequence_clock_and_image_mode_are_explicit(self):
        p=producer();p.process(0,1,[960.,540.],True)
        with self.assertRaises(ValueError):p.process(0,2,[960.,540.],True)
        with self.assertRaises(ValueError):p.process(1,1,[960.,540.],True)
        with self.assertRaises(ValueError):BearingOutput(config(),output_config(),dict(clock_id='bad',timestamp_reference='video_pts',exposure_timestamp_valid=True),[1920,1080])
        with self.assertRaises(ValueError):BearingOutput(config(),output_config(),dict(clock_id='test',timestamp_reference='video_pts',exposure_timestamp_valid=False),[1280,720])

    def test_configuration_is_copied_and_diagnostics_are_not_payload_fields(self):
        camera=config();settings=output_config();saved=deepcopy(settings);p=producer(camera,settings)
        settings['positive_axis_camera_xy'][0]=-1
        packet,debug=p.process(0,1,[1060.,540.],True)
        self.assertGreater(packet['alpha_rad'],0);self.assertNotIn('pixel_center',packet);self.assertIn('pixel_center',debug)
        self.assertEqual(p.config,saved)
        self.assertEqual(len(p.session()['camera_model_fingerprint']),64)


if __name__=='__main__':unittest.main()
