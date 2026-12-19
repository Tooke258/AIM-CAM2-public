from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fit_pseudo_outer_mapping import fit_mapping,predict_mapping
from pseudo_boundary_detector import detect_pseudo_boundary,build_pseudo_envelope


class MappingTests(unittest.TestCase):
    def test_known_radial_gain_recovered_from_calibration_only(self):
        offset=np.array([.001,-.0002]);gain=-.015
        rows=[dict(role='calibration_review',pair_available=True,pseudo_kind='internal_reflection',pseudo_features=dict(normalized_xy=[x,y]),outer_features=dict(normalized_xy=(np.array([x,y])*(1+gain)+offset).tolist())) for x,y in [(-.4,-.05),(-.2,-.07),(.2,-.06),(.6,-.08)]]
        model=fit_mapping('radial_gain',rows)
        np.testing.assert_allclose(predict_mapping(model,[.3,-.07]),np.array([.3,-.07])*(1+gain)+offset,atol=1e-12)

    def test_evaluation_and_mixed_boundary_identities_cannot_train(self):
        row=dict(role='evaluation_review',pair_available=True,pseudo_kind='internal_reflection')
        with self.assertRaises(ValueError):fit_mapping('radial_gain',[row])
        with self.assertRaises(ValueError):build_pseudo_envelope([row],{})
        rows=[dict(row,role='calibration_review'),dict(row,role='calibration_review',pseudo_kind='shadow')]
        with self.assertRaises(ValueError):fit_mapping('constant',rows)

    def test_detector_does_not_relabel_an_outer_sized_circle_as_pseudo(self):
        yy,xx=np.mgrid[:260,:320];d=np.hypot(xx-158.3,yy-129.7);im=cv2.GaussianBlur((220-150*np.clip(45.5-d,0,1)).astype(np.float32),(0,0),.8).astype(np.uint8)
        ref=dict(valid=True,top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[0,320])
        envelope=dict(radius_range_px=[32,62],normalized_diameter_intervals=[[.64,.71],[.73,.80]])
        fit,_=detect_pseudo_boundary(im,dict(center=[158.3,129.7]),ref,envelope)
        self.assertIsNone(fit)

    def test_invalid_observed_ray_is_rejected(self):
        with self.assertRaises(ValueError):predict_mapping(dict(kind='radial_gain',coefficients=[0,0,-.01]),[float('nan'),0])


if __name__=='__main__':unittest.main()
