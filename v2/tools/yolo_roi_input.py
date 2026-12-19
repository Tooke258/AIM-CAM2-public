"""Aspect-preserving 320 input and full-image box restoration.

Nominal scale and integer padding match the frozen full320/band320 baseline.
This is image preprocessing, not lens/angle calibration or hardware capture.
"""
import cv2,numpy as np

def make_tile(image,roi):
    x,y,w,h=map(int,roi);height,width=image.shape[:2]
    if min(x,y)<0 or min(w,h)<=0 or x+w>width or y+h>height:raise ValueError('ROI outside image')
    scale=320/max(w,h);rw,rh=round(w*scale),round(h*scale)
    if min(rw,rh)<1:raise ValueError('ROI too narrow for 320 letterbox')
    px,py=(320-rw)//2,(320-rh)//2
    tile=np.full((320,320,3),114,np.uint8);tile[py:py+rh,px:px+rw]=cv2.resize(image[y:y+h,x:x+w],(rw,rh))
    return tile,dict(scale=scale,pad=[px,py],origin=[x,y],roi=[x,y,w,h])

def restore_box(box,transform):
    out=np.asarray(box,float).copy()
    if out.shape!=(4,) or not np.isfinite(out).all():raise ValueError('Finite XYXY box required')
    px,py=transform['pad'];x,y=transform['origin'];scale=transform['scale']
    out[[0,2]]=(out[[0,2]]-px)/scale+x;out[[1,3]]=(out[[1,3]]-py)/scale+y
    return out
