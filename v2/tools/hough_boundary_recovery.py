"""Independent-scale Hough initialization, original current-image gates retained."""
import time
import cv2
import numpy as np
from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse
from scale_guided_boundary import scale_compatible
from trough_width_reference import local_trough_width


def refine_hough_boundary(gray,coarse_center,reference,scale_model,coverage_reference=None):
    started=time.perf_counter();attempts=[];accepted=[]
    def result(fit,reason):return fit,dict(reason=reason,attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    width=local_trough_width(reference,coarse_center)
    if width is None:return result(None,'trough_width_unavailable')
    intervals=np.asarray(scale_model['normalized_diameter_intervals'])*width/2
    low=max(4,int(np.floor(intervals[:,0].max())));high=max(low+1,int(np.ceil(intervals[:,1].min())))
    # Hough is just a seed generator. Final fit uses the same signed gradient,
    # 60% circle coverage, balance and scale gates as existing refinement.
    diagnostic={}
    fit,reason=refine_support_circle(gray,coarse_center,(low,high),angular_policy='balanced',gradient_policy='outward',diagnostics=diagnostic)
    attempts.append(dict(family='circle',reason=reason,diagnostic=diagnostic))
    if fit and fit['center']:
        r=fit['candidates'][0]['support_ring_radius'];fit['ellipse']=dict(center=fit['center'],diameters=[2*r]*2,angle_deg=0.)
        check=scale_compatible(fit['ellipse'],reference,scale_model,coverage_reference);attempts[-1]['scale_check']=check
        if check['consistent']:
            theta=np.arange(128,dtype=np.float32)*(2*np.pi/128);ux,uy=np.cos(theta),np.sin(theta);cx,cy=fit['center']
            inside=cv2.remap(gray,(cx+(r-4)*ux)[:,None],(cy+(r-4)*uy)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
            outside=cv2.remap(gray,(cx+(r+4)*ux)[:,None],(cy+(r+4)*uy)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
            contrast=outside-inside
            if np.median(contrast)>=8 and np.mean(contrast>=8)>=.6:
                accepted.append(dict(fit,geometry_family='circle'))
            else:attempts[-1]['reason']='weak_outward_contrast'
    if not accepted:return result(None,'no_hough_supported_current_boundary')
    best=accepted[0]
    if np.linalg.norm(np.asarray(best['center'])-coarse_center)>12:return result(None,'hough_coarse_association_gate')
    return result(dict(best,center_source='independent_scale_hough_current_edge',measurement_valid=False,prediction_used=False),'provisional_current_hough_boundary')
