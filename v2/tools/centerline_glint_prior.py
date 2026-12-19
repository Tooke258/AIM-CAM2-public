"""Frozen white-trough image centerline prior; filters, never projects pixels.

For fixed-camera development replays. The gate applies to glint centers with a
finite transverse allowance; a ball-center prior is not an exact glint locus.
"""
from dataclasses import dataclass,asdict
import math
import cv2
import numpy as np
from direct_white_glint import detect_direct_glint


@dataclass(frozen=True)
class CenterlinePrior:
    coefficients: tuple
    width: int
    band_rows: tuple
    half_width_px: float
    fitted_columns: int
    fit_residual_p95_px: float

    def y(self,x):
        return float(np.polyval(self.coefficients,(x-self.width/2)/self.width))

    def residual(self,point):
        return float(point[1]-self.y(point[0]))

    def accepts(self,point):
        return abs(self.residual(point)) <= self.half_width_px

    def metadata(self):
        return asdict(self) | dict(status='frozen image prior, not a world-frame calibration',
                                  pixels_projected_onto_centerline=False)


def fit_white_centerline(bgr, *, white_threshold=210, row_fraction=.60,
                         column_fraction=.65, half_width_fraction=.20):
    if bgr.dtype!=np.uint8 or bgr.ndim!=3 or bgr.shape[2]!=3:
        raise ValueError('8-bit BGR reference required')
    if not 0<row_fraction<=1 or not 0<column_fraction<=1 or not 0<half_width_fraction<=.5:
        raise ValueError('Invalid prior fractions')
    height,width=bgr.shape[:2]
    white=bgr.min(axis=2)>=white_threshold
    rows=np.flatnonzero(white.mean(axis=1)>=row_fraction)
    if not len(rows):raise ValueError('No dominant white-trough row band')
    bands=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
    band=max(bands,key=len);length=len(band)
    if length<30:raise ValueError('White-trough band too small')
    low=max(0,int(band[0])-8);high=min(height,int(band[-1])+9)
    center=(band[0]+band[-1])/2
    points=[]
    stride=max(8,width//36)
    for x in range(stride,width-stride,stride):
        a=max(0,x-8);b=min(width,x+9)
        ids=np.flatnonzero(white[low:high,a:b].mean(axis=1)>=column_fraction)+low
        if not len(ids):continue
        parts=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        eligible=[r for r in parts if .55*length<=len(r)<=1.30*length and abs((r[0]+r[-1])/2-center)<.30*length]
        if not eligible:continue
        selected=min(eligible,key=lambda r:abs((r[0]+r[-1])/2-center))
        points.append((x,(selected[0]+selected[-1])/2))
    if len(points)<8:raise ValueError('Insufficient unobstructed reference columns')
    points=np.asarray(points,float);xn=(points[:,0]-width/2)/width
    keep=np.ones(len(points),bool)
    for _ in range(3):
        coefficients=np.polyfit(xn[keep],points[keep,1],2)
        error=points[:,1]-np.polyval(coefficients,xn)
        keep=abs(error)<=max(2.,.05*length)
        if keep.sum()<8:raise ValueError('Inconsistent white-trough reference')
    coefficients=np.polyfit(xn[keep],points[keep,1],2)
    errors=abs(points[keep,1]-np.polyval(coefficients,xn[keep]))
    return CenterlinePrior(tuple(float(x) for x in coefficients),width,
                           (int(band[0]),int(band[-1]+1)),max(12.,length*half_width_fraction),
                           int(keep.sum()),float(np.percentile(errors,95)))


class CenterlineGlintDetector:
    def __init__(self, prior, detector=detect_direct_glint):
        self.prior,self.detector=prior,detector

    def __call__(self,image,rect,config):
        result=self.detector(image,rect,config)
        candidates=[dict(c,centerline_residual_px=self.prior.residual(c['center']))
                    for c in result['candidates'] if self.prior.accepts(c['center'])]
        rejected=len(result['candidates'])-len(candidates)
        out=dict(result,candidates=candidates,center=None,selected=None,
                 centerline_rejected=rejected)
        if not candidates:
            return out | dict(reason='no_centerline_supported_component')
        candidates.sort(key=lambda c:-c['mass']);best=candidates[0]
        if any(c['mass']>=config.competing_ratio*best['mass'] and
               math.dist(c['center'],best['center'])>config.competing_distance_px for c in candidates[1:]):
            return out | dict(reason='ambiguous_centerline_components')
        return out | dict(center=list(best['center']),selected=best,
                          reason='current_centerline_supported_glint')
