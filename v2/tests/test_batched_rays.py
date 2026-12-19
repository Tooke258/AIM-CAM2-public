from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from rail_spatial import RailSpatialSolver
from paired_boundary_calibration import PairGeometry


class BatchedRayTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT/'configs/cam2-bearing-brown4-candidate-20261119.json').read_text())

    def test_scalar_parity_and_projection_roundtrip_including_image_edges(self):
        for model,distortion in [('brown_conrady',None),('fisheye',[.02,-.005,.0001,0])]:
            c=self.config()
            if distortion is not None:c['camera'].update(distortion_model=model,distortion=distortion)
            camera=RailSpatialSolver(c)
            points=np.array([[x,y] for x in np.linspace(0,1919,7) for y in np.linspace(0,1079,5)])
            rays=camera.rays(points)
            np.testing.assert_allclose(rays,[camera.ray(p) for p in points],rtol=0,atol=3e-15)
            np.testing.assert_allclose([camera.project(r) for r in rays],points,rtol=0,atol=1e-6)

    def test_ellipse_features_preserve_reference_center_and_angular_size(self):
        geometry=PairGeometry(self.config())
        for center in [[400.,520.],[960.,540.],[1660.,550.]]:
            ellipse=dict(center=center,diameters=[70.,82.],angle_deg=31.)
            scalar=geometry.ellipse(ellipse);batch=geometry.ellipse(ellipse,batch_rays=True)
            for key in scalar:
                if key=='angular_radius_proxy_rad':self.assertAlmostEqual(batch[key],scalar[key],places=13)
                else:self.assertEqual(batch[key],scalar[key])


if __name__=='__main__':unittest.main()
