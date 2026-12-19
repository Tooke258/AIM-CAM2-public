"""Paired one-to-many detector audit against independent manual silhouette boxes."""
import argparse
import json
import math
import os
from pathlib import Path
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','old-weights','new-weights','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings')
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1);torch.set_num_threads(4)
    samples=json.loads(a.manifest.read_text());rows=[]
    views=[('full320',(0,0,1920,1080)),('band320',(300,380,1440,560))]+[(f'tile{j}',(x,380,640,560)) for j,x in enumerate([300,700,1100])]
    def iou(a,b):
        x=max(0.,min(a[2],b[2])-max(a[0],b[0]));y=max(0.,min(a[3],b[3])-max(a[1],b[1]));intersection=x*y
        return intersection/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)
    def nms(boxes):
        kept=[]
        for c in sorted(boxes,key=lambda c:-c['confidence']):
            if all(iou(c['box'],k['box'])<.7 for k in kept):kept.append(c)
        return kept
    for name,weights in [('old',a.old_weights),('scene',a.new_weights)]:
        model=YOLO(str(weights));model.model.end2end=False
        for sample in samples:
            if not sample['manual_fit_valid']:continue
            image=cv2.imread(sample['image_path']);images=[];transforms=[]
            if sha(Path(sample['image_path']))!=sample['image_sha256']:raise ValueError('Image changed')
            e=sample['manual_ellipse'];aa,bb=np.asarray(e['diameters'])/2;theta=math.radians(e['angle_deg']);rx=math.hypot(aa*math.cos(theta),bb*math.sin(theta));ry=math.hypot(aa*math.sin(theta),bb*math.cos(theta));cx,cy=e['center'];gt=[cx-rx,cy-ry,cx+rx,cy+ry]
            for key,(x,y,w,h) in views:
                factor=320/max(w,h);rw,rh=round(w*factor),round(h*factor);px,py=(320-rw)//2,(320-rh)//2
                padded=np.full((320,320,3),114,np.uint8);padded[py:py+rh,px:px+rw]=cv2.resize(image[y:y+h,x:x+w],(rw,rh));images.append(padded);transforms.append((key,factor,px,py,x,y))
            results=model.predict(images,imgsz=320,conf=.2,iou=.7,max_det=300,device='0',rect=False,verbose=False)
            detections={}
            for result,(key,factor,px,py,x,y) in zip(results,transforms):
                cs=[]
                for box,conf in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                    b=box.astype(float);b[[0,2]]=(b[[0,2]]-px)/factor+x;b[[1,3]]=(b[[1,3]]-py)/factor+y;cs.append(dict(box=b.tolist(),confidence=float(conf)))
                detections[key]=cs
            detections['tiles320_union']=nms(sum([detections.pop(f'tile{j}') for j in range(3)],[]))
            measures={}
            for key,cs in detections.items():
                overlaps=[iou(c['box'],gt) for c in cs];best=max(overlaps,default=0.);tp=int(best>=.5)
                measures[key]=dict(tp=tp,fp=len(cs)-tp,best_iou=best,predictions=cs)
            rows.append(dict(id=sample['id'],role=sample['role'],method=name,manual_box=gt,measures=measures))
        del model;torch.cuda.empty_cache()
    summary={}
    for name in ['old','scene']:
        rr=[r for r in rows if r['method']==name];summary[name]={}
        for key in ['full320','band320','tiles320_union']:
            tp=sum(r['measures'][key]['tp'] for r in rr);fp=sum(r['measures'][key]['fp'] for r in rr)
            summary[name][key]=dict(images=len(rr),tp=tp,fp=fp,recall=tp/len(rr),precision=tp/(tp+fp) if tp+fp else 0.,mean_best_iou=float(np.mean([r['measures'][key]['best_iou'] for r in rr])))
    data=dict(results=summary,confidence=.2,iou_match=.5,heads='one2many for both models',targeted_manual_reference_not_full_video_accuracy=True,
        old_weights_sha256=sha(a.old_weights),new_weights_sha256=sha(a.new_weights),manifest_sha256=sha(a.manifest))
    for filename,value in [('summary.json',data),('observations.json',rows)]: (a.output/filename).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps(data),flush=True)


if __name__=='__main__':main()
