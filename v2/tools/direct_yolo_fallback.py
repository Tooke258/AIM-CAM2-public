"""Select a typed coarse observation, never a fabricated current glint."""
import math


def select_coarse(snapshot,frame_id,read_ns,corridor,config,center_filter=None):
    if snapshot.get('status') not in ('exact','hint'):return None,snapshot.get('status','empty')
    value=snapshot.get('result')
    if value is None:return None,snapshot.get('status','empty')
    f,p=value.get('frame'),value.get('pts')
    if type(f) is not int or type(p) is not int or f<0 or p<0:return None,'invalid_source'
    lag=frame_id-f;age=(read_ns-p)/1e9
    if lag<0 or age<0:return None,'future'
    if (lag==0 and age!=0) or (lag>0 and age<=0):return None,'frame_mismatch'
    if lag>config.maximum_async_frame_lag or age>config.maximum_async_age_s:return None,'stale'
    if value.get('error') or value.get('truncated') or value.get('prediction_used'):return None,'invalid_result'
    candidates=[]
    for c in value.get('candidates',[]):
        box=c.get('box',[]);score=c.get('confidence')
        if not isinstance(box,(list,tuple)) or len(box)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box):continue
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not config.minimum_yolo_confidence<=score<=1:continue
        x0,y0,x1,y1=box
        if x1<=x0 or y1<=y0:continue
        center=[(x0+x1)/2,(y0+y1)/2]
        if not (corridor[0]<=center[0]<corridor[2] and corridor[1]<=center[1]<corridor[3]):continue
        if center_filter is not None and not center_filter(center):continue
        candidates.append(dict(pixel_roi=center,box_roi=list(box),confidence=score))
    if len(candidates)!=1:return None,'ambiguous_yolo_boxes' if candidates else 'no_eligible_yolo_box'
    return dict(candidates[0],observation_type='yolo_box_center',source_frame_id=f,source_read_ns=p,
                source_age_at_current_read_ms=age*1000,current_image_observation=lag==0,
                measurement_valid=False,ball_center_valid=False,angle_valid=False,prediction_used=False),('exact' if lag==0 else 'hint')
