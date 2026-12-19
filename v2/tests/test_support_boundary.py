"""Known synthetic image centers and negatives for the experimental white-trough model."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from refine_support_ellipse import refine_support_ellipse,ridge_selection_cost
from refine_support_boundary import refine_support_boundary
from refine_support_circle import refine_support_circle
from support_boundary_tracker import GuardedBoundaryTracker
from boundary_family_tracker import BoundaryFamilyTracker


def fixture(a=45.,b=41.,angle=.2,blur=.65,shadow=True,glints=True,box_blur=0):
    yy,xx=np.mgrid[:260,:320];cx,cy=158.3,129.7
    x,y=xx-cx,yy-cy;c,s=math.cos(angle),math.sin(angle)
    qx,qy=c*x+s*y,-s*x+c*y
    distance=(np.sqrt((qx/a)**2+(qy/b)**2)-1)*min(a,b)
    alpha=np.clip(.5-distance,0,1)
    image=np.full(xx.shape,220.,np.float32)
    if shadow:image-=45*np.exp(-((xx-cx-11)**2+(yy-cy-8)**2)/(2*(a*.95)**2))
    image=image*(1-alpha)+72*alpha
    if glints:
        image+=alpha*(170*np.exp(-((x+12)**2+(y+11)**2)/16)+75*np.exp(-((x-9)**2/144+(y+2)**2/400)))
    image=cv2.GaussianBlur(image,(0,0),blur)
    if box_blur:image=cv2.blur(image,(box_blur,1))
    return np.clip(image,0,255).astype(np.uint8),np.array([cx,cy])


class Boundary(unittest.TestCase):
    def test_signed_ridge_cost_avoids_discarded_zero_denominator(self):
        strength=np.array([[-1.,-2.,0.,28.,100.],[40.,-1.,-8.,50.,30.]],np.float32)
        valid=strength>=28;offsets=np.arange(5,dtype=np.float32)*.25
        with np.errstate(divide='ignore',invalid='ignore'):
            expected=np.where(valid,np.abs(offsets[None,:])+.001/(strength+1),1e6)
        with np.errstate(divide='raise',invalid='raise'):actual=ridge_selection_cost(strength,valid,offsets)
        np.testing.assert_array_equal(actual,expected)

    def test_nested_moving_reflection_does_not_replace_outer_boundary(self):
        yy,xx=np.mgrid[:260,:320];centers=[]
        tracker=BoundaryFamilyTracker([40,40,240,200])
        for frame in range(16):
            truth=np.array([158.3+1.2*frame,129.7])
            outer=np.hypot(xx-truth[0],yy-truth[1]);inner=np.hypot(xx-truth[0]-4*np.sin(frame*.7),yy-truth[1]-3*np.cos(frame*.4))
            alpha=np.clip(45.5-outer,0,1);reflection=np.clip(36.5-inner,0,1)
            im=220*(1-alpha)+(145-120*reflection)*alpha
            im=cv2.GaussianBlur(im.astype(np.float32),(0,0),.8).astype(np.uint8)
            coarse=truth+[1.5*np.sin(frame),1.2*np.cos(frame)]
            result=tracker.step(im,[dict(center=coarse.tolist(),confidence=.9)])
            self.assertIsNotNone(result['fit'],frame)
            fit=result['fit'];centers.append(fit['center'])
            self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth),.8,(frame,fit['center']))
            self.assertGreater(fit['candidates'][0]['support_ring_radius'],43.)
        self.assertGreater(centers[-1][0]-centers[0][0],17.)

    def test_family_missing_output_and_shape_change(self):
        image,truth=fixture(a=45.,b=45.);tracker=BoundaryFamilyTracker([40,40,240,200])
        self.assertIsNotNone(tracker.step(image,[dict(center=truth.tolist())])['fit'])
        self.assertIsNone(tracker.step(np.full_like(image,220),[dict(center=truth.tolist())])['fit'])
        # A different ring is rejected during the short identity retention period.
        small,_=fixture(a=34.,b=34.)
        self.assertIsNone(tracker.step(small,[dict(center=truth.tolist())])['fit'])
        self.assertIsNone(tracker.step(image,[])['fit'])

    def test_ellipse_known_center_and_rotation(self):
        errors=[]
        for ratio in [1.,1.15,1.3]:
            for angle in [0.,.45,1.1]:
                image,truth=fixture(a=46.,b=46./ratio,angle=angle)
                fit,reason=refine_support_ellipse(image,truth+[2.,-1.],radius_range=(32,62))
                self.assertIsNotNone(fit,(ratio,angle,reason))
                self.assertIsNotNone(fit['center'],(ratio,angle,reason))
                errors.append(np.linalg.norm(np.array(fit['center'])-truth))
        self.assertLess(max(errors),.8,errors)

    def test_symmetric_blur(self):
        for sigma,box in [(1.5,0),(.8,9)]:
            image,truth=fixture(blur=sigma,box_blur=box)
            fit,reason=refine_support_ellipse(image,truth,radius_range=(32,62))
            self.assertIsNotNone(fit,reason);self.assertIsNotNone(fit['center'],reason)
            self.assertLess(np.linalg.norm(np.array(fit['center'])-truth),.8)

    def test_hybrid_clear_sphere(self):
        image,truth=fixture(a=45.,b=45.)
        fit,reason=refine_support_boundary(image,truth+[1.,-1.])
        self.assertIsNotNone(fit,reason);self.assertLess(np.linalg.norm(np.array(fit['center'])-truth),.8)
        self.assertEqual(fit['radius_status'],'unresolved')

    def test_empty_noise_lines_and_glints(self):
        rng=np.random.default_rng(418)
        images=[]
        noise=np.clip(220+rng.normal(0,1,(260,320)),0,255).astype(np.uint8);images.append(noise)
        lines=noise.copy()
        for y in [95,105,145,155]:cv2.line(lines,(30,y),(280,y),80,2)
        images.append(lines)
        dots=noise.copy()
        for p in [(151,120),(166,130),(158,145)]:cv2.circle(dots,p,4,255,-1)
        images.append(dots)
        for image in images:
            fit,_=refine_support_boundary(image,[158.3,129.7])
            self.assertTrue(fit is None or fit['center'] is None)
            self.assertIsNone(BoundaryFamilyTracker([40,40,240,200]).step(image,[dict(center=[158.3,129.7])])['fit'])

    def test_bright_disk_and_long_finger_negative(self):
        image=np.full((260,320),70,np.uint8);cv2.circle(image,(158,130),44,240,-1)
        fit,_=refine_support_boundary(image,[158.,130.])
        self.assertTrue(fit is None or fit['center'] is None)
        image=np.full((260,320),220,np.uint8);cv2.ellipse(image,(158,90),(34,110),0,0,360,150,-1)
        fit,_=refine_support_boundary(image,[158.,130.])
        self.assertTrue(fit is None or fit['center'] is None)

    def test_large_occlusion_rejected(self):
        image,truth=fixture();image[:,145:]=220
        fit,_=refine_support_boundary(image,truth)
        self.assertTrue(fit is None or fit['center'] is None)

    def test_missing_state_never_reused(self):
        image,truth=fixture();refine_support_boundary(image,truth)
        fit,_=refine_support_boundary(np.full_like(image,220),truth)
        self.assertTrue(fit is None or fit['center'] is None)

    def test_circle_diagnostics_preserve_result(self):
        image,truth=fixture(a=45.,b=45.)
        plain=refine_support_circle(image,truth);debug={};recorded=refine_support_circle(image,truth,diagnostics=debug)
        self.assertEqual(plain[1],recorded[1])
        if plain[0]:self.assertEqual(plain[0]['center'],recorded[0]['center'])
        self.assertIn('proposals',debug)

    def test_fitted_circle_cannot_escape_continuation_radius_bounds(self):
        image,truth=fixture(a=39.,b=39.,shadow=False,glints=False);debug={}
        fit,_=refine_support_circle(image,truth,radius_range=(40,62),support_ring_radius=40.,diagnostics=debug)
        self.assertIsNone(fit)
        self.assertIn('fitted_radius_outside_bounds',[p['stage'] for p in debug['proposals']])

    def test_recovery_does_not_replace_classic_state(self):
        image=np.zeros((260,320),np.uint8);candidates=[dict(center=[158.,130.],confidence=.9)]
        def fit(x):return dict(center=[x,130.],candidates=[dict(support_ring_radius=45.)],center_source='ellipse_only')
        tracker=GuardedBoundaryTracker([40,40,240,200])
        with patch('support_boundary_tracker.refine_support_circle',side_effect=[(None,'MISSING'),(fit(158.),'PASS')]),patch('support_boundary_tracker.refine_support_boundary',return_value=(fit(161.),'PROPOSAL')) as fallback:
            first=tracker.step(image,candidates)
            self.assertTrue(first['recovery_supported']);self.assertIsNone(tracker.classic_previous)
            second=tracker.step(image,candidates)
            self.assertTrue(second['existing_circle_supported']);self.assertEqual(second['fit']['center'],[158.,130.])
            self.assertEqual(fallback.call_count,1)
            self.assertIsNone(tracker.recovery_previous)

    def test_guarded_missing_frame_does_not_hold_center(self):
        image,truth=fixture(a=45.,b=45.);tracker=GuardedBoundaryTracker([40,40,240,200])
        tracker.step(image,[dict(center=truth.tolist(),confidence=.9)])
        result=tracker.step(image,[])
        self.assertIsNone(result['fit']);self.assertIsNone(tracker.classic_previous);self.assertIsNone(tracker.recovery_previous)

    def test_small_and_fast_motion_are_not_frozen(self):
        image,truth=fixture(a=45.,b=45.)
        for step in [.2,1.2,6.]:
            tracker=GuardedBoundaryTracker([40,40,240,200]);centers=[]
            for frame in range(10):
                shift=step*frame;moving=cv2.warpAffine(image,np.array([[1.,0.,shift],[0.,1.,0.]]),(320,260),borderValue=220)
                exact=truth+[shift,0.];coarse=exact+[1.5*math.sin(frame),1.2*math.cos(frame)]
                result=tracker.step(moving,[dict(center=coarse.tolist(),confidence=.9)])
                self.assertIsNotNone(result['fit'],(step,frame))
                center=result['fit']['center'];centers.append(center)
                self.assertLess(np.linalg.norm(np.array(center)-exact),.8)
            self.assertGreater(centers[-1][0]-centers[0][0],step*8)


if __name__=='__main__':unittest.main(verbosity=2)
