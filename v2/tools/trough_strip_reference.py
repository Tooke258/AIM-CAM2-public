"""Column-supported white-trough curves, independent of any ball observations.

Unlike whole-component segmentation, a thin tool touching the trough invalidates
only affected columns. Long unsupported gaps are explicitly excluded from width.
"""
import cv2
import numpy as np
from trough_width_reference import robust_edge


DEFAULT_ROI=(350,330,1380,420)


def detect_trough_strip(gray,roi=DEFAULT_ROI,edge_pair_id='white_trough_outer_edges',edge_refiner=None,column_sampler=None):
    x,y,w,h=map(int,roi)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or min(x,y)<0 or min(w,h)<=0 or x+w>gray.shape[1] or y+h>gray.shape[0]:raise ValueError('Invalid trough-strip ROI')
    patch=cv2.GaussianBlur(gray[y:y+h,x:x+w],(3,3),.8)
    threshold,mask=cv2.threshold(patch,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    top=[];bottom=[];columns=list(range(0,w,8))
    if column_sampler is None:
        for col in columns:
            ids=np.flatnonzero(mask[:,col])
            if len(ids)<20:continue
            first,last=int(ids[0]),int(ids[-1]);span=last-first+1
            if first<=2 or last>=h-3 or span<30 or len(ids)/span<.6:continue
            top.append([x+col,y+first]);bottom.append([x+col,y+last])
    else:top,bottom=column_sampler(mask,x,y)
    out=dict(valid=False,edge_pair_id=edge_pair_id,edge_identity_qualified=False,roi=list(roi),threshold=threshold,
             method='column_supported_outer_curves',usable_columns=len(top),sampled_columns=len(columns),curve_model='quadratic')
    if len(top)<max(20,.55*len(columns)):return out|dict(reason='insufficient_white_strip_columns')
    top,bottom=np.asarray(top,float),np.asarray(bottom,float)
    fitter=robust_edge if edge_refiner is None else edge_refiner
    a,b=fitter(top),fitter(bottom)
    if a is None or b is None:return out|dict(reason='weak_column_curve_support')
    top_good=np.abs(top[:,1]-np.polyval(a['coefficients'],top[:,0]))<=2
    bottom_good=np.abs(bottom[:,1]-np.polyval(b['coefficients'],bottom[:,0]))<=2
    joint=top_good&bottom_good;xx=top[joint,0]
    if len(xx)<.5*len(columns) or np.ptp(xx)<.65*w:return out|dict(reason='insufficient_paired_curve_span')
    groups=np.split(xx,np.where(np.diff(xx)>128)[0]+1)
    intervals=[[float(g[0]),float(g[-1])] for g in groups if len(g)>=4]
    if not intervals:return out|dict(reason='no_supported_local_interval')
    lo,hi=float(xx[0]),float(xx[-1]);probe=np.linspace(lo,hi,65)
    widths=np.polyval(b['coefficients'],probe)-np.polyval(a['coefficients'],probe)
    if np.any(widths<30) or np.any(widths>h-4):return out|dict(reason='invalid_curve_pair_width')
    # Require white interior support over the whole strip, rather than rejecting
    # every column whose white span is split by the ball itself.
    interior=[]
    for fraction in [.25,.5,.75]:
        yy=(1-fraction)*np.polyval(a['coefficients'],xx)+fraction*np.polyval(b['coefficients'],xx)
        votes=mask[np.clip(np.rint(yy-y).astype(int),0,h-1),(xx-x).astype(int)]>0
        interior.append(float(votes.mean()))
    if min(interior)<.6:return out|dict(reason='inconsistent_white_strip_interior',interior_support=interior)
    return out|dict(valid=True,reason='provisional_column_supported_pair',top=a,bottom=b,x_coverage=[lo,hi],
                    x_support_intervals=intervals,paired_supported_columns=len(xx),max_interpolated_gap_px=128,
                    interior_support=interior,
                    top_points=top[top_good].tolist(),bottom_points=bottom[bottom_good].tolist())
