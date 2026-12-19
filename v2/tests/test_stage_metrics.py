import math
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from evaluate_sphere_stages import backward_derivatives,frame_fit,projection,residual_jacobian
from test_sphere_stages import state


class StageMetrics(unittest.TestCase):
    def test_image_truth_analytic_derivatives(self):
        for kind in ['normal','stationary','fast','reversal']:
            t=.713;h=1e-4;c,v,a=state(t,kind)
            before=state(t-h,kind)[0];after=state(t+h,kind)[0]
            np.testing.assert_allclose((after-before)/(2*h),v,atol=1e-8)
            np.testing.assert_allclose((after-2*c+before)/(h*h),a,atol=1e-7)

    def test_frame_fit_with_independent_tangent_rays(self):
        c=np.array([.09,.008,.28]);r=.02;f=866.0254037844387
        k=np.array([[f,0,400],[0,f,300],[0,0,1.]])
        axis=c/np.linalg.norm(c);e1=np.cross(axis,[0,1,0]);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
        alpha=math.asin(r/np.linalg.norm(c));angles=np.arange(128)*2*np.pi/128
        rays=axis*math.cos(alpha)+np.sin(alpha)*(np.cos(angles)[:,None]*e1+np.sin(angles)[:,None]*e2)
        pixels=rays@k.T;points=pixels[:,:2]/pixels[:,2,None]
        _,h,radius=projection(c,k,r)
        fit=frame_fit(points,h+[1.5,-.7],radius*.98,k,r)
        self.assertTrue(fit['accepted']);self.assertLess(np.linalg.norm(fit['center']-c),1e-7)
        residual,jac=residual_jacobian(points,c,k,r)
        self.assertLess(np.max(abs(residual)),1e-10)
        # At zero residual, freezing the Sampson denominator gives the exact first derivative.
        for j in range(3):
            delta=np.eye(3)[j]*1e-7
            finite=(residual_jacobian(points,c+delta,k,r)[0]-residual_jacobian(points,c-delta,k,r)[0])/(2e-7)
            np.testing.assert_allclose(jac[:,j],finite,atol=2e-5)
        self.assertFalse(frame_fit(points[:50],h,radius,k,r)['accepted'])

    def test_causal_differencing_uses_current_time(self):
        dt=1/30;t=np.arange(4)*dt;acc=np.array([.3,-.2,.1]);vel=np.array([.1,.4,-.2]);p0=np.array([.03,.006,.3])
        points=p0+t[:,None]*vel+.5*t[:,None]**2*acc
        v,a=backward_derivatives(points,dt)
        np.testing.assert_allclose(v,vel+acc*t[-1],atol=1e-12)
        np.testing.assert_allclose(a,acc,atol=1e-12)

    def test_ellipse_and_sphere_center_are_separate(self):
        k=np.array([[866.,0,400],[0,866.,300],[0,0,1.]])
        p,h,_=projection(np.array([.12,.008,.28]),k,.02)
        self.assertGreater(np.linalg.norm(p-h),1)


if __name__=='__main__':unittest.main()
