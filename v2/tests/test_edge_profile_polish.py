import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from edge_profile_polish import profiles,manual_offsets,train,polish,ProfileRidge
from sphere_cone_polish import SphereConePolisher
from profile_polish_pipeline import guarded_profile_polish


def disk(center=(150.3,120.7),radius=45.,contrast=140.,blur=.8):
    y,x=np.mgrid[:260,:340];alpha=np.clip(radius+.5-np.hypot(x-center[0],y-center[1]),0,1)
    return cv2.GaussianBlur((220-contrast*alpha).astype(np.float32),(0,0),blur).astype(np.uint8)


class Profile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x=[];y=[]
        for delta in [-2.,-1.,0.,1.,2.]:
            for contrast in [90.,150.]:
                image=disk(contrast=contrast);initial=dict(center=[150.3,120.7],diameters=[2*(45+delta)]*2,angle_deg=0.)
                manual=dict(center=[150.3,120.7],diameters=[90.,90.],angle_deg=0.)
                x.append(profiles(image,initial));y.append(manual_offsets(initial,manual))
        cls.regressor=train(np.vstack(x),np.concatenate(y))

    def test_known_displaced_center_and_uniform_negative(self):
        initial=dict(center=[151.6,119.7],diameters=[90.,90.],angle_deg=0.)
        fit,detail=polish(disk(contrast=120.),initial,self.regressor)
        self.assertIsNotNone(fit,detail);self.assertLess(np.linalg.norm(np.asarray(fit['center'])-[150.3,120.7]),.8)
        self.assertFalse(fit['measurement_valid'])
        for image in [np.full((260,340),220,np.uint8),disk(radius=34.)]:
            self.assertIsNone(polish(image,initial,self.regressor)[0])

    def test_integer_scene_translation_and_model_serialization(self):
        e=dict(center=[150.3,120.7],diameters=[90.,90.],angle_deg=0.)
        shifted=dict(e,center=[170.3,135.7])
        np.testing.assert_allclose(profiles(disk(),e),profiles(disk(center=shifted['center']),shifted),atol=1e-6)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.json';self.regressor.save(path)
            np.testing.assert_array_equal(self.regressor.predict(profiles(disk(),e))[1],ProfileRidge.load(path).predict(profiles(disk(),e))[1])

    def test_bad_geometry_and_model_are_explicit_errors(self):
        e=dict(center=[150.,120.],diameters=[90.,90.],angle_deg=0.)
        with self.assertRaises(ValueError):profiles(np.zeros((260,340,3),np.uint8),e)
        with self.assertRaises(ValueError):profiles(disk(),dict(e,diameters=[80.,90.]))
        with self.assertRaises(ValueError):ProfileRidge([1.],0.)
        with self.assertRaises(ValueError):train(np.zeros((8,33)),np.full(8,np.nan))

    def test_postprocess_never_acquires_from_missing_or_predicted_input(self):
        for base in [dict(center=None),dict(center=[150.,120.],reason='ambiguous'),
                     dict(center=[150.,120.],reason='provisional_current_boundary',geometry_family='ellipse')]:
            output,detail=guarded_profile_polish(disk(),base,None,None,None,None)
            self.assertEqual(output,base);self.assertFalse(detail['applied']);self.assertIsNot(output,base)
        with self.assertRaises(ValueError):guarded_profile_polish(disk(),dict(center=[150.,120.],prediction_used=True),None,None,None,None)

    def test_malformed_application_scope_cannot_enable_polish(self):
        base=dict(center=[150.,120.],ellipse=dict(center=[150.,120.],diameters=[90.,90.],angle_deg=0.),
                  reason='provisional_current_boundary',geometry_family='circle')
        scope=dict(kind='provisional_development_profile_scope',q_image_coverage=[0.,1.1],extrapolation_allowed=False)
        with self.assertRaises(ValueError):guarded_profile_polish(disk(),base,[150.,120.],None,None,self.regressor,scope)


class Cone(unittest.TestCase):
    def test_projected_tangent_rays_recover_known_direction_and_radius(self):
        camera=dict(camera=dict(distortion_model='brown_conrady',matrix=[[900.,0,500.],[0,900.,350.],[0,0,1.]],distortion=[-.15,.04,0.,0.,0.],image_size=[1000,700]))
        solver=SphereConePolisher(camera);direction=np.array([.35,-.1,1.]);direction/=np.linalg.norm(direction);rho=.04
        points,_,_=solver.contour(direction,rho);rays=solver.rays(points)
        d,r=solver.plane_fit(rays,direction,rho)
        np.testing.assert_allclose(d,direction,atol=1e-9);self.assertAlmostEqual(r,rho,places=9)
        fit,_=solver.polish(np.full((700,1000),220,np.uint8),dict(center=[500.,350.],diameters=[90.,90.],angle_deg=0.))
        self.assertIsNone(fit)


if __name__=='__main__':unittest.main()
