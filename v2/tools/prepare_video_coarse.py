"""PC CUDA: explicit full-frame/ROI ball proposals; preserve actual MP4 PTS."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--roi',nargs=4,type=int,required=True,metavar=('X','Y','W','H'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--settings',nargs='+',choices=['full320','band320'],default=['full320','band320'])
    p.add_argument('--adaptive-scene',action='store_true',help='band320 uses a unique current moving-white-trough envelope; skip if unavailable')
    a=p.parse_args()
    if len(set(a.settings))!=len(a.settings):raise ValueError('Repeated detector setting')
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings')
    import av
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from yolo_roi_input import make_tile,restore_box
    from moving_white_trough import detect_moving_white_region
    cv2.setNumThreads(1);torch.set_num_threads(4)
    model=YOLO(str(a.weights));model.model.end2end=False
    frames=[];batch=[];references=[]

    def flush():
        if not batch:return
        results=model.predict(batch,imgsz=320,conf=.20,iou=.70,max_det=300,device='0',rect=False,verbose=False)
        for result,(row,transform) in zip(results,references):
            cs=[]
            for b,score in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                b=restore_box(b,transform)
                cs.append(dict(box=b.tolist(),confidence=float(score)))
            row['candidates']=cs
        batch.clear();references.clear()

    with av.open(str(a.video)) as container:
        first_pts=None;last_time=None;size=None
        for index,frame in enumerate(container.decode(video=0)):
            if frame.pts is None:raise ValueError('Missing video presentation timestamp')
            stamp=float(frame.pts*frame.time_base)
            if first_pts is None:first_pts=stamp
            t=stamp-first_pts
            if last_time is not None and t<=last_time:raise ValueError('Nonincreasing PTS')
            last_time=t
            bgr=frame.to_ndarray(format='bgr24');height,width=bgr.shape[:2]
            if size is not None and size!=[width,height]:raise ValueError('Changing delivered size')
            size=[width,height]
            scene=detect_moving_white_region(bgr) if a.adaptive_scene else None
            for setting,rect in [('full320',(0,0,width,height)),('band320',a.roi)]:
                if setting not in a.settings:continue
                if setting=='band320' and a.adaptive_scene:
                    if not scene['valid']:
                        frames.append(dict(frame=index,setting=setting,time_s=t,pts=frame.pts,time_base=[frame.time_base.numerator,frame.time_base.denominator],roi=None,candidates=[],inference_skipped=True,scene_region=scene));continue
                    x0,y0,x1,y1=scene['box'];rect=[x0,y0,x1-x0,y1-y0]
                padded,transform=make_tile(bgr,rect)
                row=dict(frame=index,setting=setting,time_s=t,pts=frame.pts,
                         time_base=[frame.time_base.numerator,frame.time_base.denominator],roi=list(rect))
                if a.adaptive_scene:row.update(scene_region=scene,inference_skipped=False)
                frames.append(row);batch.append(padded);references.append((row,transform))
                if len(batch)>=24:flush()
            if index%150==0:print('Decoded',index,flush=True)
        flush()
    result=dict(video=str(a.video),video_sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),
                weights=str(a.weights),weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                family='yolo26_one2many',end2end=bool(model.model.end2end),device='PC CUDA',image_size=size,
                roi=a.roi,settings=a.settings,adaptive_scene=a.adaptive_scene,confidence=.20,frames=frames,exposure_timestamps_available=False)
    (a.output/'coarse.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Saved',len(frames)//len(a.settings),'frames and',len(a.settings),'detector settings',flush=True)


if __name__=='__main__':
    main()
