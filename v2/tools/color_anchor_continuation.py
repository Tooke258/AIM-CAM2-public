"""Current-pixel local tracking with bounded local reacquisition, no full strip.

Developed after the fixed-window clip5 failure; subsequent clip5 replay is a
development regression, NOT a fresh holdout. Calibration curvature/bias unchanged.
"""
from copy import deepcopy
import cv2
import numpy as np
from color_anchor_reference import LocalAnchorReference,EDGES


class ColorAnchorContinuation:
    def __init__(self,model):
        self.model=deepcopy(model);self.previous=None
        self.reacquire_y_range=(330,750)  # Existing baseline ROI, not fitted to clip5.

    def _at(self,reference):
        model=deepcopy(self.model)
        for edge in EDGES:
            model['nominal_curves'][edge]=list(reference[edge]['coefficients'])
            for p in model['patches'][edge]:
                cy=np.polyval(reference[edge]['coefficients'],p['x'])+model['color_offsets'][edge]
                p['color_roi'][1]=int(np.floor((cy-24)/2)*2)
        return model

    def infer_nv21(self,y,vu):
        cache={}
        def patch(roi):
            key=tuple(roi)
            if key not in cache:
                x,yy,w,h=roi
                if min(x,yy)<0 or x+w>y.shape[1] or yy+h>y.shape[0]:return np.empty((0,0,3),np.uint8)
                cache[key]=cv2.cvtColorTwoPlane(np.ascontiguousarray(y[yy:yy+h,x:x+w]),np.ascontiguousarray(vu[yy//2:(yy+h)//2,x//2:(x+w)//2]),cv2.COLOR_YUV2BGR_NV21)
            return cache[key]
        # Initialization also tries the calibrated small windows first. A wider
        # reacquisition region can contain unrelated components and is fallback.
        local_model=self._at(self.previous) if self.previous is not None else self.model
        result=LocalAnchorReference(local_model)._infer(patch,True)
        if result['valid']:
            self.previous=result
            return result|dict(local_path='local',reacquisition_used=False)
        failed_reason=result['reason'];candidate={};lo,hi=self.reacquire_y_range
        for edge in EDGES:
            points=[]
            for i,p in enumerate(self.model['patches'][edge]):
                roi=[int(p['x'])-16,lo,32,hi-lo];point,reason=LocalAnchorReference.color_point(patch(roi),roi,self.model['hsv_ranges'][edge])
                if point is None:return dict(valid=False,reason=reason,local_path='missing',reacquisition_used=True,fast_attempt_reason=failed_reason,measurement_valid=False,reference_qualified=False,synthetic_only=True)
                point[1]-=self.model['color_offsets'][edge]+self.model['color_bias'][edge][i];points.append(point)
            a=self.model['curvature'][edge];(x0,y0),(x1,y1)=points[0],points[2]
            b=((y1-a*x1*x1)-(y0-a*x0*x0))/(x1-x0);c=y0-a*x0*x0-b*x0
            if max(abs(2*a*x0+b),abs(2*a*x1+b))>.3:return dict(valid=False,reason='unsupported_local_slope',local_path='missing',reacquisition_used=True,measurement_valid=False,reference_qualified=False,synthetic_only=True)
            candidate[edge]=dict(coefficients=[a,b,c])
        result=LocalAnchorReference(self._at(candidate))._infer(patch,True)
        if result['valid']:self.previous=result
        return result|dict(local_path='reacquire' if result['valid'] else 'missing',reacquisition_used=True,fast_attempt_reason=failed_reason)
