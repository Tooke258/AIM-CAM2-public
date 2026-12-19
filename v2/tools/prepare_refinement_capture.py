"""Prepare full-frame 320 RGB replay and PC YOLO26-many seeds for a real capture."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['YOLO_CONFIG_DIR']=str(a.capture/'settings')
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    meta=json.loads((a.capture/'capture.json').read_text())
    width,height=meta['delivered_size']
    files=sorted(a.capture.glob('frame_*.nv21'))
    images=[]
    out=a.capture/'npu-input'
    (out/'tiles').mkdir(parents=True,exist_ok=False)
    frames=[]
    for file in files:
        raw=np.fromfile(file,np.uint8)
        assert raw.size==width*height*3//2
        rgb=cv2.cvtColor(raw.reshape(height*3//2,width),cv2.COLOR_YUV2BGR_NV21)
        images.append(rgb)
        scale=320/max(width,height)
        w,h=round(width*scale),round(height*scale)
        px,py=(320-w)//2,(320-h)//2
        padded=np.full((320,320,3),114,np.uint8)
        padded[py:py+h,px:px+w]=cv2.resize(rgb,(w,h))
        name=file.stem+'.png'
        cv2.imwrite(str(out/'tiles'/name),padded)
        frames.append(dict(path=file.name,setting='full320',truth_kind='unlabelled real image',
            tiles=[dict(name=name,x=0,y=0,scale=scale,pad_x=px,pad_y=py)]))
    model=YOLO(str(a.weights))
    results=model.predict(images,imgsz=320,conf=.2,iou=.7,max_det=300,device='0',rect=False,verbose=False)
    rows=[]
    for file,result in zip(files,results):
        candidates=[dict(box=b.tolist(),confidence=float(s)) for b,s in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy())]
        rows.append(dict(path=file.name,candidates=candidates))
    (out/'frames.json').write_text(json.dumps(frames,indent=2)+'\n')
    (a.capture/'coarse-pc.json').write_text(json.dumps(dict(family='yolo26_many',frames=rows),indent=2)+'\n')
    print('Prepared',len(frames),'frames',flush=True)


if __name__=='__main__':
    main()
