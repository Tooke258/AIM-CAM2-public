"""Provisional white-trough outer-edge pair, independent of ball detections.

Segmentation and line support establish image geometry, not physical edge identity.
The chosen edge pair must be reviewed before it can qualify a scale reference.
"""
import cv2
import math
import numpy as np


def robust_edge(points):
    if len(points)<20:return None
    rng=np.random.default_rng(193);best=None
    for _ in range(100):
        sample=points[rng.choice(len(points),3,replace=False)]
        if np.ptp(sample[:,0])<.4*np.ptp(points[:,0]):continue
        fit=np.polyfit(sample[:,0],sample[:,1],2)
        if np.max(np.abs(np.polyval(np.polyder(fit),[points[0,0],points[-1,0]])))>.3:continue
        keep=np.abs(points[:,1]-np.polyval(fit,points[:,0]))<=2
        if best is None or keep.sum()>best.sum():best=keep
    if best is None or best.mean()<.65:return None
    fit=np.polyfit(points[best,0],points[best,1],2)
    residual=np.abs(points[:,1]-np.polyval(fit,points[:,0]));keep=residual<=2
    if keep.mean()<.65 or np.ptp(points[keep,0])<.7*np.ptp(points[:,0]):return None
    return dict(coefficients=fit.tolist(),support_fraction=float(keep.mean()),residual_p95_px=float(np.quantile(residual[keep],.95)))


def detect_trough_edges(gray,roi,edge_pair_id='white_trough_outer_edges'):
    x,y,w,h=map(int,roi)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or min(x,y)<0 or min(w,h)<=0 or x+w>gray.shape[1] or y+h>gray.shape[0]:raise ValueError('Invalid trough ROI')
    patch=gray[y:y+h,x:x+w];smooth=cv2.GaussianBlur(patch,(3,3),.8)
    level,mask=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,7),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    eligible=[]
    for c in contours:
        bx,by,bw,bh=cv2.boundingRect(c)
        if bw>=.6*w and bw/max(bh,1)>=4 and bh>=30 and by>2 and by+bh<h-2:eligible.append(c)
    result=dict(valid=False,edge_pair_id=edge_pair_id,edge_identity_qualified=False,roi=list(roi),threshold=level)
    if len(eligible)!=1:return result|dict(reason='no_unique_long_white_component')
    filled=np.zeros_like(mask);cv2.drawContours(filled,eligible,-1,255,-1)
    top=[];bottom=[]
    for col in range(0,w,8):
        ids=np.flatnonzero(filled[:,col])
        if len(ids)<20:continue
        top.append([x+col,y+ids[0]]);bottom.append([x+col,y+ids[-1]])
    if len(top)<20:return result|dict(reason='insufficient_edge_span')
    a=robust_edge(np.array(top,float));b=robust_edge(np.array(bottom,float))
    if a is None or b is None:return result|dict(reason='weak_long_edge_support')
    span=[max(top[0][0],bottom[0][0]),min(top[-1][0],bottom[-1][0])]
    for xx in span:
        width=np.polyval(b['coefficients'],xx)-np.polyval(a['coefficients'],xx)
        if not 30<=width<=h-4:return result|dict(reason='invalid_edge_pair_width')
    return result|dict(valid=True,reason='provisional_outer_edge_pair',top=a,bottom=b,x_coverage=span,curve_model='quadratic')


def local_trough_width(frame,center):
    if not frame.get('valid'):return None
    x,y=map(float,center)
    def supported(xx):
        if not frame['x_coverage'][0]<=xx<=frame['x_coverage'][1]:return False
        return 'x_support_intervals' not in frame or any(lo<=xx<=hi for lo,hi in frame['x_support_intervals'])
    if not supported(x):return None
    curves=[np.asarray(frame[k]['coefficients'],float) for k in ('top','bottom')]
    slopes=[float(np.polyval(np.polyder(c),x)) for c in curves]
    normal=np.array([-np.mean(slopes),1.]);normal/=np.linalg.norm(normal)
    distances=[]
    for curve in curves:
        if len(curve)==2:curve=np.r_[0.,curve]
        a,b,c=curve;nx,ny=normal
        polynomial=[a*nx*nx,2*a*x*nx+b*nx-ny,a*x*x+b*x+c-y]
        roots=np.roots(np.trim_zeros(polynomial,'f'))
        real=[float(r.real) for r in roots if abs(r.imag)<1e-6]
        if not real:return None
        distance=min(real,key=abs)
        if not supported(x+distance*nx):return None
        distances.append(distance)
    t0,t1=distances
    if t0*t1>0:return None
    width=abs(t1-t0)
    return float(width) if np.isfinite(width) and width>0 else None


def cross_track_diameter_ratio(frame,ellipse):
    width=local_trough_width(frame,ellipse['center'])
    if width is None:return None
    x=ellipse['center'][0]
    slope=np.mean([np.polyval(np.polyder(frame[k]['coefficients']),x) for k in ('top','bottom')])
    normal=np.array([-slope,1.]);normal/=np.linalg.norm(normal)
    angle=math.radians(ellipse['angle_deg']);u=np.array([math.cos(angle),math.sin(angle)]);v=np.array([-u[1],u[0]])
    diameter=math.hypot(ellipse['diameters'][0]*(u@normal),ellipse['diameters'][1]*(v@normal))
    return float(diameter/width)
