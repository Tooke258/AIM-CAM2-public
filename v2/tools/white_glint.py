"""Current-frame upper-central achromatic lamp glint; no circle/ellipse search.

ROI comes only from the current associated detector box. A glint center is a
separate sensor, not a sphere center. No history, manual coordinate or trough
reference enters detection. Pixel thresholds refer to encoded 8-bit images.
"""
from dataclasses import dataclass,asdict
import math
import cv2
import numpy as np

@dataclass(frozen=True)
class GlintConfig:
    threshold:int=225
    minimum_peak:int=240
    inner_fraction:float=.42
    minimum_area:int=3
    maximum_box_area_fraction:float=.15
    close_kernel:int=3
    competing_ratio:float=.8
    competing_distance_px:float=3.

    def __post_init__(self):
        if not 0<=self.threshold<self.minimum_peak<=255:raise ValueError('Invalid 8-bit thresholds')
        if not 0<self.inner_fraction<=.5 or self.minimum_area<1:raise ValueError('Invalid glint support')
        if not 0<self.maximum_box_area_fraction<1 or self.close_kernel not in (1,3):raise ValueError('Invalid glint geometry')
        if not 0<self.competing_ratio<=1 or self.competing_distance_px<=0:raise ValueError('Invalid glint ambiguity gate')

CONFIGS={f'white{t}_k{k}':GlintConfig(threshold=t,minimum_peak=max(240,t+5),close_kernel=k) for t in [210,225,240] for k in [1,3]}

def detect_white_glint(image,coarse,config=GlintConfig()):
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError('8-bit BGR image required')
    empty=dict(center=None,candidates=[],measurement_valid=False,prediction_used=False)
    if coarse is None:return dict(empty,reason='no_current_associated_box')
    try:box=np.asarray(coarse.get('box'),dtype=float)
    except (TypeError,ValueError):return dict(empty,reason='invalid_box')
    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):return dict(empty,reason='invalid_box')
    h,w=image.shape[:2];cx,cy=(box[:2]+box[2:])/2;bw,bh=box[2:]-box[:2]
    x0,y0=np.maximum(0,np.floor(box[:2]).astype(int));x1,y1=np.minimum([w,h],np.ceil(box[2:]).astype(int))
    if x1<=x0 or y1<=y0 or not 0<=cx<w or not 0<=cy<h:return dict(empty,reason='box_outside_image')
    patch=image[y0:y1,x0:x1];yy,xx=np.mgrid[y0:y1,x0:x1]
    support=((xx-cx)/(config.inner_fraction*bw))**2+((yy-cy)/(config.inner_fraction*bh))**2<=1
    white=patch.min(axis=2);peak=int(white[support].max()) if support.any() else 0
    if peak<config.minimum_peak:return dict(empty,reason='insufficient_achromatic_peak',peak=peak)
    raw=(white>=config.threshold)&support;mask=raw.astype(np.uint8)
    if config.close_kernel==3:mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))&support.astype(np.uint8)
    n,components,stats,_=cv2.connectedComponentsWithStats(mask,8);candidates=[]
    for i in range(1,n):
        pixels=(components==i)&raw;area=int(pixels.sum())
        if area<config.minimum_area or area>config.maximum_box_area_fraction*bw*bh:continue
        values=white[pixels].astype(float);component_peak=int(values.max())
        if component_peak<config.minimum_peak:continue
        weights=values-config.threshold+1.;mass=float(weights.sum())
        point=np.array([float(xx[pixels]@weights/mass),float(yy[pixels]@weights/mass)])
        dx,dy=xx[pixels]-point[0],yy[pixels]-point[1]
        covariance=np.array([[np.sum(weights*dx*dx),np.sum(weights*dx*dy)],[np.sum(weights*dx*dy),np.sum(weights*dy*dy)]])/mass
        eigen=np.linalg.eigvalsh(covariance);axis_ratio=float(math.sqrt((eigen[-1]+.25)/(eigen[0]+.25)))
        if axis_ratio>6:continue
        x,y,ww,hh=stats[i,:4];candidates.append(dict(center=point.tolist(),area_px=area,mass=mass,peak=component_peak,
            near_encoded_ceiling_fraction=float(np.mean(values>=250)),axis_ratio=axis_ratio,radius_proxy_px=math.sqrt(area/math.pi),
            box=[int(x0+x),int(y0+y),int(x0+x+ww),int(y0+y+hh)]))
    candidates.sort(key=lambda c:-c['mass'])
    if not candidates:return dict(empty,reason='no_supported_white_component',peak=peak)
    best=candidates[0]
    if any(c['mass']>=config.competing_ratio*best['mass'] and np.linalg.norm(np.asarray(c['center'])-best['center'])>config.competing_distance_px for c in candidates[1:]):
        return dict(empty,reason='ambiguous_white_components',candidates=candidates,peak=peak)
    return dict(center=best['center'],selected=best,candidates=candidates,reason='current_white_glint',peak=peak,measurement_valid=False,prediction_used=False)
