"""Provisional moving white-trough envelope; no ball/glint/history inputs.

Quarter-resolution achromatic components, elongated rotated geometry, unique
dominant component. This is scene selection, not calibrated edges or scale.
"""
import cv2,numpy as np

def detect_moving_white_region(image):
    h,w=image.shape[:2];scale=4;small=cv2.resize(image,(w//scale,h//scale),interpolation=cv2.INTER_AREA)
    low=small.min(axis=2).astype(float);high=small.max(axis=2).astype(float)
    mask=((low>=160)&(high-low<=.2*high)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));candidates=[]
    n,labels,component_stats,_=cv2.connectedComponentsWithStats(mask,8)
    for label in range(1,n):
        x,y,bw,bh,count=component_stats[label]
        if count<40:continue
        local=(labels[y:y+bh,x:x+bw]==label).astype(np.uint8)
        contours,_=cv2.findContours(local,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv2.contourArea)+np.array([[[x,y]]],np.int32)
        rect=cv2.minAreaRect(contour);rw,rh=rect[1];long=max(rw,rh)*scale;short=min(rw,rh)*scale
        if short<8 or long<.1*w or not 2.4<=long/short<=20:continue
        area=float(count*scale*scale)
        if area<.25*long*short:continue
        cx,cy=np.array(rect[0])*scale;pad=max(8.,.15*short)
        polygon=cv2.boxPoints(((float(cx),float(cy)),(float(rw*scale+2*pad),float(rh*scale+2*pad)),float(rect[2]))).astype(float)
        lo=np.maximum([0,0],np.floor(polygon.min(axis=0))).astype(int);hi=np.minimum([w,h],np.ceil(polygon.max(axis=0))).astype(int)
        if np.any(hi<=lo):continue
        candidates.append(dict(box=[*map(int,lo),*map(int,hi)],polygon=polygon.tolist(),area=area,long_px=float(long),short_px=float(short),aspect=float(long/short)))
    candidates.sort(key=lambda r:-r['area'])
    if not candidates:return dict(valid=False,reason='no_moving_white_trough',candidates=[],measurement_valid=False)
    if len(candidates)>1 and candidates[1]['area']>=.55*candidates[0]['area']:return dict(valid=False,reason='ambiguous_moving_white_troughs',candidates=candidates,measurement_valid=False)
    return dict(**candidates[0],valid=True,reason='provisional_moving_white_trough',candidates=candidates,measurement_valid=False)
