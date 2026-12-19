"""Candidate intrinsics may produce rays, never qualified observations."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from candidate_bearing_config import build_candidate
from pixel_bearing import PixelBearing
from rail_spatial import RailSpatialSolver


def fixture():
    template=json.loads((ROOT/'configs/cam2-dynamic-spatial-pending.json').read_text())
    report=json.loads((ROOT/'docs/data/cam2-manual-calibration-20261119/calibration-brown4-checked/calibration-report.json').read_text())
    return template,report


class Candidate(unittest.TestCase):
    def test_import_preserves_inputs_and_blocks_all_measurement_flags(self):
        template,report=fixture();before=deepcopy(template);c=build_candidate(template,report)
        self.assertEqual(template,before);self.assertTrue(c['candidate_only']);self.assertFalse(any(c['qualification'].values()))
        self.assertTrue(PixelBearing(c).estimate([1000.,540.])['estimate_available'])
        c['qualification']={key:True for key in c['qualification']}
        self.assertFalse(PixelBearing(c).estimate([1000.,540.])['angle_calibrated_valid'])

    def test_principal_point_has_zero_offaxis_angle(self):
        c=build_candidate(*fixture());k=c['camera']['matrix']
        r=PixelBearing(c).estimate([k[0][2],k[1][2]])
        self.assertAlmostEqual(r['alpha_offaxis_deg'],0.,places=12)

    def test_failed_inverse_and_different_size_are_rejected(self):
        template,report=fixture();report['inverse_domain_check']['sampled_inverse_consistency_passed']=False
        with self.assertRaises(ValueError):build_candidate(template,report)
        template,report=fixture();template['camera']['image_size']=[1280,720]
        with self.assertRaises(ValueError):build_candidate(template,report)

    def test_spatial_candidate_cannot_be_promoted_by_flags(self):
        c=json.loads((ROOT/'configs/rail-spatial-synthetic-example.json').read_text())
        c['synthetic_only']=False;c['candidate_only']=True;c['qualification']={key:True for key in c['qualification']}
        r=RailSpatialSolver(c).solve([960.,540.])
        self.assertTrue(r['geometry_valid']);self.assertFalse(r['metric_valid']);self.assertIn('candidate_only',r['unqualified'])

    def test_production_ray_inverse_roundtrip_on_candidate_grid(self):
        c=build_candidate(*fixture());solver=PixelBearing(c)
        for x in np.linspace(0,1919,9):
            for y in np.linspace(0,1079,7):
                r=solver.estimate([x,y]);projected=solver.camera.project(r['ray_camera'])
                self.assertLess(np.linalg.norm(projected-[x,y]),.1)


if __name__=='__main__':unittest.main()
