"""Same frozen YOLO weights at three 320-input scene tiles; no temporal ROI."""
import argparse
import json
import os
from pathlib import Path
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','weights','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--frame-range',nargs=2,type=int)
    p.add_argument('--device',default='0')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings')
    import av
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1);torch.set_num_threads(4)
    model=YOLO(str(a.weights));model.model.end2end=False
    rows=[];images=[];pending=[];tiles=[(300,380,640,560),(700,380,640,560),(1100,380,640,560)]
    def flush():
        if not images:return
        results=model.predict(images,imgsz=320,conf=.2,iou=.7,max_det=300,device=a.device,rect=False,verbose=False)
        for result,(row,factor,px,py,x,y) in zip(results,pending):
            candidates=[]
            for box,conf in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                b=box.astype(float);b[[0,2]]=(b[[0,2]]-px)/factor+x;b[[1,3]]=(b[[1,3]]-py)/factor+y
                candidates.append(dict(box=b.tolist(),confidence=float(conf)))
            row['candidates']=candidates
        images.clear();pending.clear()
    count=0
    with av.open(str(a.video)) as video:
        for i,frame in enumerate(video.decode(video=0)):
            if a.frame_range and not a.frame_range[0]<=i<=a.frame_range[1]:continue
            image=frame.to_ndarray(format='bgr24');h,w=image.shape[:2]
            if [w,h]!=[1920,1080]:raise ValueError('Scene tile preset requires this validated raw mode')
            for tile_id,(x,y,tw,th) in enumerate(tiles):
                scale=320/max(tw,th);rw,rh=round(tw*scale),round(th*scale);px,py=(320-rw)//2,(320-rh)//2
                padded=np.full((320,320,3),114,np.uint8);padded[py:py+rh,px:px+rw]=cv2.resize(image[y:y+th,x:x+tw],(rw,rh))
                row=dict(frame=i,setting=f'scene_tile{tile_id}_320',time_s=float(frame.pts*frame.time_base),pts=frame.pts,
                    time_base=[frame.time_base.numerator,frame.time_base.denominator],roi=[x,y,tw,th]);rows.append(row);images.append(padded);pending.append((row,scale,px,py,x,y))
                if len(images)>=24:flush()
            count+=1
            if count%200==0:print('scene tiles',count,flush=True)
    flush()
    result=dict(video=str(a.video),video_sha256=sha(a.video),weights=str(a.weights),weights_sha256=sha(a.weights),
        input_size=320,confidence=.2,iou=.7,tiles=[list(r) for r in tiles],family='yolo26_one2many',device=a.device,
        no_training=True,no_temporal_roi=True,frame_range=a.frame_range,decoded_frames=count,frames=rows,
        note='Cached tiled inference experiment; not a board FPS or end-to-end latency measurement')
    (a.output/'coarse.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Saved',count,'source frames,',len(rows),'tile inputs',flush=True)


if __name__=='__main__':main()
