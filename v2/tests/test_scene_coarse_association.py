from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from scene_coarse_association import filter_to_current_strip,associate_scene_candidates


def reference():return dict(valid=True,top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[40.,550.],x_support_intervals=[[40.,550.]])
def candidate(x,y,conf=.8):return dict(center=[x,y],confidence=conf)
def model():return dict(normalized_diameter_median=[.9,.9],normalized_diameter_intervals=[[.88,.92],[.88,.92]],center_x_coverage=[40.,550.])


class Scene(unittest.TestCase):
    def test_off_trough_reflection_is_removed_without_confidence_preference(self):
        cs=[candidate(300.,130.,.3),candidate(120.,50.,.99)]
        kept,detail=filter_to_current_strip(cs,reference())
        self.assertEqual(kept,[cs[0]]);self.assertEqual(len(detail['rejected']),1)

    def test_missing_or_unsupported_geometry_cannot_classify_a_candidate(self):
        cs=[candidate(250.,50.)]
        self.assertEqual(filter_to_current_strip(cs,dict(valid=False))[0],cs)
        ref=reference();ref['x_support_intervals']=[[40.,200.],[300.,550.]]
        kept,detail=filter_to_current_strip(cs,ref);self.assertEqual(kept,cs);self.assertEqual(detail['geometry_unknown_candidates'],1)

    def test_current_image_recovers_single_ball_after_foreign_proposal(self):
        image=np.full((260,600),220,np.uint8);cv2.circle(image,(300,130),45,70,-1)
        fit,detail=associate_scene_candidates(image,[candidate(120.,50.,.99),candidate(300.,130.,.4)],reference(),model(),None)
        self.assertIsNotNone(fit,detail['reason']);self.assertLess(np.linalg.norm(np.array(fit['center'])-[300.,130.]),.8)

    def test_two_supported_objects_and_blank_image_are_rejected(self):
        image=np.full((260,600),220,np.uint8)
        for x in [160,400]:cv2.circle(image,(x,130),45,70,-1)
        cs=[candidate(160.,130.,.99),candidate(400.,130.,.4)]
        fit,detail=associate_scene_candidates(image,cs,reference(),model(),None)
        self.assertIsNone(fit);self.assertEqual(detail['reason'],'multiple_supported_objects')
        self.assertIsNone(associate_scene_candidates(np.full_like(image,220),[candidate(300.,130.)],reference(),model(),None)[0])


if __name__=='__main__':unittest.main()
