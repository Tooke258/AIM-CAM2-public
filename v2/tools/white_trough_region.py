"""Cheap scene ROI only: large horizontal white trough versus white keyboard.

This is not a calibrated edge/scale sensor and does not produce ball centers.
No labels, previous detections or glint coordinates are consumed.
"""
import cv2,numpy as np

def detect_region(image):
    h,w=image.shape[:2];scale=4;small=cv2.resize(image,(w//scale,h//scale),interpolation=cv2.INTER_AREA)
    white=small.min(axis=2);mask=(white>=160).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    # A ruler or keyboard may touch the trough and merge connected components.
    # Central horizontal occupancy retains the trough without merging the props.
    sw=small.shape[1];central=mask[:,int(.2*sw):int(.8*sw)]
    active=(central.mean(axis=1)>=.45).astype(np.uint8)[:,None]
    active=cv2.morphologyEx(active,cv2.MORPH_CLOSE,np.ones((7,1),np.uint8)).ravel()
    edges=np.diff(np.r_[0,active.astype(np.int32),0]);starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1);candidates=[]
    for y0,y1 in zip(starts,ends):
        if y1-y0<8:continue
        cols=(mask[y0:y1].mean(axis=0)>=.35).astype(np.uint8)[None,:]
        cols=cv2.morphologyEx(cols,cv2.MORPH_CLOSE,np.ones((1,9),np.uint8)).ravel()
        ce=np.diff(np.r_[0,cols.astype(np.int32),0]);left=np.flatnonzero(ce==1);right=np.flatnonzero(ce==-1)
        for x0,x1 in zip(left,right):
            if not x0<=sw/2<x1 or x1-x0<.35*sw or (x1-x0)/(y1-y0)<2.4:continue
            area=int(mask[y0:y1,x0:x1].sum());candidates.append(dict(box=[int(x0*scale),int(y0*scale),int(x1*scale),int(y1*scale)],area=area,aspect=float((x1-x0)/(y1-y0))))
    if not candidates:return dict(valid=False,reason='no_large_horizontal_white_region',candidates=[])
    candidates.sort(key=lambda c:-c['area']);return dict(valid=True,reason='provisional_white_trough_region',box=candidates[0]['box'],candidates=candidates,measurement_valid=False)

def inside_region(point,region):
    if not region.get('valid'):return False
    if 'polygon' in region:return cv2.pointPolygonTest(np.asarray(region['polygon'],np.float32),tuple(map(float,point)),False)>=0
    x0,y0,x1,y1=region['box'];return bool(x0<=point[0]<x1 and y0<=point[1]<y1)

def macro_dark_roi(image,region):
    """Diagnostic only: a unique large dark island inside the white trough.

    Used to isolate glint extraction from failed YOLO at extreme digital zoom.
    This is not a reviewed sphere-outline detector or a calibrated center.
    """
    if not region.get('valid'):return None
    scale=4;h,w=image.shape[:2];small=cv2.resize(image,(w//scale,h//scale),interpolation=cv2.INTER_AREA)
    x0,y0,x1,y1=(np.asarray(region['box'])//scale).astype(int);mask=(small[y0:y1,x0:x1].min(axis=2)<140).astype(np.uint8)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8);candidates=[]
    for x,y,bw,bh,area in stats[1:]:
        if min(bw,bh)*scale<=200 or not .5<bw/max(bh,1)<2 or area<.2*bw*bh:continue
        if x<2 or y<2 or x+bw>mask.shape[1]-2 or y+bh>mask.shape[0]-2:continue
        box=[int((x0+x)*scale),int((y0+y)*scale),int((x0+x+bw)*scale),int((y0+y+bh)*scale)]
        candidates.append(dict(box=box,center=((np.asarray(box[:2])+box[2:])/2).tolist(),setting='diagnostic_macro_dark_roi',confidence=None))
    return candidates[0] if len(candidates)==1 else None
