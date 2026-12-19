"""Partial planar chessboard grids in full-image coordinates, with topology checks.

No missing corners are synthesized. Each view has a local board origin; these
observations fit intrinsics and do not register the same physical board origin.
"""
import cv2
import numpy as np


def grid_topology(points,shape):
    cols,rows=shape;p=np.asarray(points,float)
    if min(cols,rows)<3 or p.shape!=(cols*rows,2) or not np.isfinite(p).all():return False
    grid=p.reshape(rows,cols,2)
    for differences in [np.diff(grid,axis=1),np.diff(grid,axis=0)]:
        vectors=differences.reshape(-1,2);lengths=np.linalg.norm(vectors,axis=1);median=np.median(lengths)
        if median<5 or np.min(lengths)<.55*median or np.max(lengths)>1.6*median:return False
        direction=np.median(vectors,axis=0);direction/=max(np.linalg.norm(direction),1e-12)
        if np.min(vectors@direction/lengths)<.7:return False
    a=grid[:-1,1:]-grid[:-1,:-1];b=grid[1:,:-1]-grid[:-1,:-1]
    cross=a[...,0]*b[...,1]-a[...,1]*b[...,0]
    return bool(np.all(cross>0) or np.all(cross<0))


def detect_checkerboard(gray,minimum_grid=(4,3),minimum_corners=20):
    if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('Expected uint8 grayscale image')
    h,w=gray.shape
    # Fixed search regions avoid the known lower-side support clamps without
    # assigning labels to hidden points. All returned coordinates are raw full-frame.
    regions=[(0,0,w,h),(0,0,w,round(h*2/3)),(round(w*.32),0,round(w*.40),h)]
    flags=cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY|cv2.CALIB_CB_LARGER
    good=[];attempts=[]
    for x,y,rw,rh in regions:
        ok,points,meta=cv2.findChessboardCornersSBWithMeta(gray[y:y+rh,x:x+rw],tuple(minimum_grid),flags)
        row=dict(roi=[x,y,rw,rh],found=bool(ok))
        if ok:
            shape=[int(meta.shape[1]),int(meta.shape[0])];p=points.reshape(-1,2).astype(float)+[x,y]
            valid=grid_topology(p,shape);border=bool(np.all(p[:,0]>=4)&np.all(p[:,0]<w-4)&np.all(p[:,1]>=4)&np.all(p[:,1]<h-4))
            row.update(grid=shape,corner_count=len(p),topology_valid=valid,inside_image_border=border)
            if valid and border and len(p)>=minimum_corners:
                good.append(dict(grid=shape,corners=p.tolist(),roi=row['roi'],area=float(np.prod(np.ptp(p,axis=0)))))
        attempts.append(row)
    if not good:return dict(found=False,reason='no_supported_visible_grid',attempts=attempts)
    best=max(good,key=lambda r:(len(r['corners']),r['area']))
    return dict(found=True,reason='visible_grid_candidate',**best,attempts=attempts,shared_board_origin_known=False)


def same_image_pose(a,b,tolerance_px=8.):
    """Detect heavily overlapping repeated image grids despite different ROI sizes."""
    a=np.asarray(a,float).reshape(-1,2);b=np.asarray(b,float).reshape(-1,2)
    distances=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    match=min(np.sum(distances.min(axis=1)<tolerance_px),np.sum(distances.min(axis=0)<tolerance_px))
    return bool(match>=8 and match/min(len(a),len(b))>=.5)
