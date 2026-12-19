"""Compare fixed old/last checkpoints on current train-fit and historical val.

Read raw one-to-many heads on CPU, then use deployment-style split-head decode
and OpenCV NMS. This is not quantized CAM2 validation or a throughput benchmark.
"""
import argparse,hashlib,json,os
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from audit_reviewed_ball_boxes import iou,match_boxes
from reusable_yolo_input import ReusableYoloInput
from yolo26_head_decode import decode_heads

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def infer(net,image,torch):
    h,w=image.shape[:2];prepare=ReusableYoloInput(w,h);rgb=prepare.prepare(image)
    tensor=np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255.
    det=net.model[-1]
    with torch.inference_mode():
        _,value=net(torch.from_numpy(tensor));feats=value['one2many']['feats']
        heads=[(det.cv2[i](f)[0].numpy().transpose(1,2,0),det.cv3[i](f)[0,0].numpy()) for i,f in enumerate(feats)]
    if any(not np.isfinite(v).all() for pair in heads for v in pair):raise ValueError('Non-finite raw heads')
    objects=decode_heads(heads,conf_th=.2)
    array=np.array([[o.x,o.y,o.w,o.h,o.score] for o in objects],np.float64).reshape(-1,5)
    ids=np.asarray(cv2.dnn.NMSBoxes(array[:,:4].tolist(),array[:,4].tolist(),.2,.7)).ravel() if len(array) else []
    sx,sy=prepare.rw/w,prepare.rh/h;px,py=(320-prepare.rw)//2,(320-prepare.rh)//2
    proposals=[]
    for index in ids:
        x,y,bw,bh,score=array[int(index)]
        proposals.append(dict(box_xyxy=[(x-px)/sx,(y-py)/sy,(x+bw-px)/sx,(y+bh-py)/sy],confidence=float(score)))
    return proposals

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','old','new','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings');os.environ['WANDB_MODE']='disabled'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4);cv2.setNumThreads(1)
    records=json.loads((a.dataset/'provenance.json').read_text())['records']
    selected=[r for r in records if r['origin'].startswith('reviewed_') or r['split']=='val']
    summary={}
    for name,weights in [('old',a.old),('last',a.new)]:
        net=YOLO(str(weights)).model.cpu().float().eval()
        if net.model[-1].nc!=1 or net.model[-1].reg_max!=1:raise ValueError('Expected single-class direct-regression head')
        rows=[];groups={}
        for r in selected:
            path=a.dataset/'images'/r['split']/(r['id']+Path(r['image']).suffix);label=a.dataset/'labels'/r['split']/(r['id']+'.txt')
            if sha(path)!=r['image_sha256'] or sha(label)!=r['label_sha256']:raise ValueError('Dataset changed')
            image=cv2.imread(str(path));h,w=image.shape[:2];truth=[]
            for line in label.read_text().splitlines():
                cls,x,y,bw,bh=map(float,line.split());truth.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
            proposals=infer(net,image,torch);kept=[v for v in proposals if v['confidence']>=.35]
            match=match_boxes(truth,kept);first=max(kept,key=lambda v:v['confidence']) if kept else None
            top=max((iou(t,first['box_xyxy']) for t in truth),default=0.) if first else 0.
            group='current_train_fit' if r['origin'].startswith('reviewed_') else 'historical_validation'
            row=dict(id=r['id'],group=group,truth=truth,proposals=proposals,counts=match,top_score_iou50=bool(top>=.5),image_sha256=r['image_sha256'])
            rows.append(row);groups.setdefault(group,[]).append(row)
        for group,values in groups.items():
            counts=Counter()
            for r in values:counts.update(r['counts'])
            counts=dict(counts)
            groups[group]=dict(images=len(values),truth_boxes=sum(len(r['truth']) for r in values),**counts,
                top_score_iou50_images=sum(r['top_score_iou50'] for r in values),images_with_unmatched_proposals=sum(r['counts']['fp']>0 for r in values),
                images_with_missed_truth=sum(r['counts']['fn']>0 for r in values),negative_images=sum(not r['truth'] for r in values),
                false_positive_negative_images=sum(not r['truth'] and r['counts']['fp']>0 for r in values))
        summary[name]=dict(weights=str(weights),sha256=sha(weights),groups=groups)
        (a.output/(name+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(dict(model=name,groups=groups)),flush=True)
        del net
    summary.update(confidence=.35,iou=.5,nms=.7,backend='CPU PyTorch raw one-to-many heads + shared decoder; not AX quantized',
        current_independent_validation=False,selected_checkpoint='fixed last epoch, not validation-selected best',training_fit_is_not_test_accuracy=True)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
