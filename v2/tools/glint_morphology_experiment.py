"""Offline mask-connectivity experiment; not used by the deployed App.

Morphology can join bright fragments. Invented mask pixels never contribute to
photometry, area, peak, or weighted moments: all evidence remains original >=T
pixels. An isolated sub-area bright point cannot pass by simply expanding it.
"""
import math
import cv2
import numpy as np


def detect_morphological_white(white, config, origin=(0,0), *, operation='close', kernel_size=3):
    if white.dtype!=np.uint8 or white.ndim!=2 or min(white.shape)<1:
        raise ValueError('Nonempty 8-bit white plane required')
    if operation not in ('close','dilate') or kernel_size not in (3,5):
        raise ValueError('Expected close/dilate and symmetric 3/5 kernel')
    raw=(white>=config.threshold).astype(np.uint8)
    kernel=np.ones((kernel_size,kernel_size),np.uint8)
    if operation=='close':
        support=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    else:
        support=cv2.dilate(raw,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    support|=raw
    n,labels,stats,_=cv2.connectedComponentsWithStats(support,8)
    height,width=white.shape
    ox,oy=origin
    candidates=[]
    for label in range(1,n):
        bx,by,bw,bh,_=(int(v) for v in stats[label])
        ys,xs=np.nonzero((labels[by:by+bh,bx:bx+bw]==label)&(raw[by:by+bh,bx:bx+bw]!=0))
        xs=xs+bx;ys=ys+by
        area=len(xs)
        if not config.minimum_area<=area<=config.maximum_area:
            continue
        x0,x1=int(xs.min()),int(xs.max())+1
        y0,y1=int(ys.min()),int(ys.max())+1
        if config.reject_border and (x0==0 or y0==0 or x1==width or y1==height):
            continue
        values=white[ys,xs]
        peak=int(values.max())
        if peak<config.minimum_peak:
            continue
        weights=values.astype(np.float64)-config.threshold+1
        mass=float(weights.sum())
        if mass/area<config.minimum_mean_excess:
            continue
        cx,cy=float(xs@weights/mass),float(ys@weights/mass)
        dx,dy=xs-cx,ys-cy
        covariance=np.array([[np.sum(weights*dx*dx),np.sum(weights*dx*dy)],
                             [np.sum(weights*dx*dy),np.sum(weights*dy*dy)]])/mass
        eig=np.linalg.eigvalsh(covariance)
        ratio=float(math.sqrt((eig[-1]+.25)/(eig[0]+.25)))
        if ratio>config.maximum_axis_ratio:
            continue
        candidates.append(dict(center=[cx+ox,cy+oy],area_px=area,mass=mass,peak=peak,
            axis_ratio=ratio,radius_proxy_px=math.sqrt(area/math.pi),
            near_encoded_ceiling_fraction=float(np.mean(values>=250)),
            box=[x0+ox,y0+oy,x1+ox,y1+oy]))
    candidates.sort(key=lambda c:-c['mass'])
    result=dict(center=None,selected=None,candidates=candidates,prediction_used=False,
                measurement_valid=False,angle_valid=False,ball_identity_qualified=False)
    if not candidates:
        return result|dict(reason='no_original_pixel_supported_component')
    best=candidates[0]
    if any(c['mass']>=config.competing_ratio*best['mass'] and
           math.dist(c['center'],best['center'])>config.competing_distance_px for c in candidates[1:]):
        return result|dict(reason='ambiguous_original_pixel_components')
    return result|dict(center=best['center'],selected=best,reason='original_pixel_morphology_glint')
