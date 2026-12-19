"""Train and evaluate a one-class, tiled YOLO11n candidate detector."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

TILE_W,TILE_H=256,192
X0=(0,192,384,544)
Y0=204
ROI_ERR=8.0


def tiles(image):
    return [image[Y0:Y0+TILE_H,x:x+TILE_W] for x in X0]


def stress(image,seed):
    rng=np.random.default_rng(seed)
    a=cv2.GaussianBlur(image,(5,5),.65)
    a=np.clip(np.rint(a.astype(float)+rng.normal(0,1.5,a.shape[:2])[:,:,None]),0,255).astype(np.uint8)
    b,g,r=a[:,:,0]>>3,a[:,:,1]>>2,a[:,:,2]>>3
    return np.stack(((b<<3)|(b>>2),(g<<2)|(g>>4),(r<<3)|(r>>2)),axis=-1)


def prepare(render, out, records):
    stats={}
    for split in ('train','val'):
        image_dir=out/'images'/split
        label_dir=out/'labels'/split
        image_dir.mkdir(parents=True,exist_ok=True)
        label_dir.mkdir(parents=True,exist_ok=True)
        counts=dict(positive=0,negative=0)
        for n,r in enumerate(records):
            if r['split']!=split:
                continue
            im=cv2.imread(str(render/r['path']))
            if im is None or im.shape!=(600,800,3):
                raise RuntimeError(f"Missing image {r['path']}")
            if n%2:
                im=stress(im,4000+n)
            b=r['box']
            positives,negatives=[],[]
            for j,x in enumerate(X0):
                if b is None or b[2]<=x or b[0]>=x+TILE_W:
                    negatives.append(j)
                elif x<=b[0] and b[2]<=x+TILE_W and Y0<=b[1] and b[3]<=Y0+TILE_H:
                    positives.append(j)
                # A clipped sphere is neither positive nor a negative.
            if b is not None and not positives:
                raise RuntimeError('Tiling left an uncovered ball')
            # Include empty-slab examples, without letting background tiles dominate.
            chosen=positives+negatives[::2] if split=='train' else positives+negatives
            for j in chosen:
                x=X0[j]
                name=f"{r['scene']}_{Path(r['path']).stem}_{j}"
                cv2.imwrite(str(image_dir/(name+'.png')),im[Y0:Y0+TILE_H,x:x+TILE_W],
                            [cv2.IMWRITE_PNG_COMPRESSION,1])
                label=''
                if j in positives:
                    w,h=b[2]-b[0],b[3]-b[1]
                    coords=((b[0]-x+w/2)/TILE_W,(b[1]-Y0+h/2)/TILE_H,w/TILE_W,h/TILE_H)
                    label='0 '+' '.join(f'{p:.8f}' for p in coords)+'\n'
                (label_dir/(name+'.txt')).write_text(label)
                counts['positive' if label else 'negative']+=1
        stats[split]=counts
    (out/'ball.yaml').write_text("path: "+json.dumps(out.resolve().as_posix())+
        "\ntrain: images/train\nval: images/val\nnames: {0: steel_ball}\n")
    return stats


def append_external_tiles(source, out):
    """Append audited, single-class tiles; never modify the validation set."""
    raw=(source/'provenance.json').read_bytes()
    provenance=json.loads(raw)
    relative='external/'+hashlib.sha256(raw).hexdigest()[:16]
    image_dir=out/'images'/relative
    label_dir=out/'labels'/relative
    image_dir.mkdir(parents=True,exist_ok=True)
    label_dir.mkdir(parents=True,exist_ok=True)
    counts=dict(positive=0,negative=0)
    samples=provenance['tiles']
    if not samples:
        raise ValueError('External set is empty')
    for i,record in enumerate(samples):
        name=record['name']
        if name!=Path(name).name or not Path(name).suffix.lower() in ('.png','.jpg','.jpeg'):
            raise ValueError(f'Invalid external image name: {name}')
        if not all(record.get(k) for k in ('source','license','group')):
            raise ValueError(f'Missing external image provenance: {name}')
        src=source/'images'/name
        im=cv2.imread(str(src))
        if im is None or im.shape!=(TILE_H,TILE_W,3):
            raise ValueError(f'Expected {TILE_W}x{TILE_H} image: {src}')
        label=(source/'labels'/Path(name).with_suffix('.txt')).read_text().strip()
        for row in label.splitlines():
            cat,x,y,w,h=map(float,row.split())
            if cat!=0 or not (0<w<=1 and 0<h<=1 and w/2-1e-6<=x<=1-w/2+1e-6
                              and h/2-1e-6<=y<=1-h/2+1e-6):
                raise ValueError(f'Invalid steel-ball box: {name}: {row}')
        stem=f'external_{i:05}'
        shutil.copyfile(src,image_dir/(stem+src.suffix.lower()))
        (label_dir/(stem+'.txt')).write_text(label+'\n' if label else '')
        counts['positive' if label else 'negative']+=1
    (out/'external-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    yaml=out/'ball.yaml'
    yaml.write_text(yaml.read_text().replace('train: images/train',f'train: [images/train, images/{relative}]'))
    return counts


def center(b):
    return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def error(box,target):
    x,y=center(box)
    a,b=center(target)
    return math.hypot(x-a,y-b)


def predict(model,image,device,full=False,classes=None):
    source=[image] if full else tiles(image)
    outputs=model.predict(source=source,imgsz=640 if full else 320,device=device,verbose=False,
                          conf=.01,max_det=5,rect=False,classes=classes)
    candidates=[]
    for j,r in enumerate(outputs):
        for p,cf in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
            x,y=(0,0) if full else (X0[j],Y0)
            b=[float(v) for v in p+[x,y,x,y]]
            candidates.append(dict(box=b,confidence=float(cf)))
    # Reduce duplicate overlapping-tile responses. The top box is unchanged.
    distinct=[]
    for b in sorted(candidates,key=lambda a:a['confidence'],reverse=True):
        if all(error(b['box'],a['box'])>4 for a in distinct):
            distinct.append(b)
    return distinct


def validate(model,render,records,device,torch,split,condition,full=False,classes=None):
    selected=[r for r in records if r['split']==split]
    read=lambda r:cv2.imread(str(render/r['path']))
    for i in range(3):
        predict(model,read(selected[i]),device,full,classes)
    result=[]
    for n,r in enumerate(selected):
        im=read(r)
        if condition=='stress':im=stress(im,7200+n)
        if device!='cpu':torch.cuda.synchronize()
        t=time.perf_counter()
        boxes=predict(model,im,device,full,classes)
        if device!='cpu':torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000
        result.append(dict(**r,candidates=boxes[:4],milliseconds=ms))
    return result


def quant(values):
    return float(np.quantile(values,.95)) if values else None


def summarize(records,threshold):
    pos=neg=hit=false=wrong=0
    errors=[]
    for r in records:
        b=r['candidates'][0] if r['candidates'] and r['candidates'][0]['confidence']>=threshold else None
        if r['box'] is None:
            neg+=1
            false+=b is not None
        else:
            pos+=1
            if b is not None:
                e=error(b['box'],r['box'])
                hit+=e<=ROI_ERR
                wrong+=e>ROI_ERR
                if e<=ROI_ERR:errors.append(e)
    return dict(positives=pos,negatives=neg,correct_roi=hit,wrong_roi=wrong,false_on_negative=false,
        recall=hit/pos if pos else None,negative_fpr=false/neg if neg else None,center_error_p95_px=quant(errors),
        latency_p95_ms=quant([r['milliseconds'] for r in records]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--device',default='0')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--init',type=Path,help='Initial YOLO checkpoint for a new training run')
    p.add_argument('--external-tiles',type=Path,help='Audited 256x192 tiles with images/, labels/, and provenance.json')
    p.add_argument('--finetune',action='store_true',help='Use a lower learning rate for a short continuation')
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(out/'ultralytics-settings')
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['WANDB_MODE']='disabled'
    os.environ['COMET_MODE']='DISABLED'
    import torch
    from ultralytics import YOLO, settings, __version__
    from ultralytics.models.yolo.detect import DetectionTrainer
    settings.update({'sync':False})
    class PilotTrainer(DetectionTrainer):
        def read_results_csv(self):
            # Plotting is disabled for the pilot. Parse checkpoint metrics with
            # stdlib instead of requiring a separate dataframe runtime.
            if not self.csv.is_file():
                return {}
            with self.csv.open(newline='') as stream:
                reader=csv.DictReader(stream)
                result={k.strip():[] for k in reader.fieldnames or []}
                for row in reader:
                    for key,value in row.items():
                        result[key.strip()].append(float(value) if value and value.strip() else None)
            return result
    cv2.setNumThreads(2)
    if a.device=='cpu':torch.set_num_threads(6)
    elif not torch.cuda.is_available():raise RuntimeError('CUDA training was requested but torch cannot see CUDA')
    render=a.render.resolve()
    manifest=json.loads((render/'manifest.json').read_text())
    records=manifest['frames']
    groups={split:{r['scene'] for r in records if r['split']==split} for split in ('train','val','test')}
    assert not(groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    dataset=out/'dataset'
    stats=prepare(render,dataset,records)
    if a.external_tiles:
        stats['external_train']=append_external_tiles(a.external_tiles,dataset)
    pretrained=a.init.resolve() if a.init else out/'yolo11n.pt'
    if a.checkpoint:
        checkpoint=a.checkpoint.resolve()
    else:
        model=YOLO(str(pretrained))
        model.train(trainer=PilotTrainer,data=str(dataset/'ball.yaml'),epochs=a.epochs,imgsz=320,batch=a.batch,device=a.device,
            workers=0,optimizer='AdamW',lr0=.00035 if a.finetune else .002,nbs=16,patience=0,seed=258,
            **(dict(warmup_epochs=.5,warmup_bias_lr=0.) if a.finetune else {}),
            mosaic=0.,mixup=0.,copy_paste=0.,scale=.15,translate=.075,hsv_h=.015,hsv_s=.25,hsv_v=.22,
            project=str(out),name='train',exist_ok=True,plots=False,amp=a.device!='cpu')
        checkpoint=out/'train/weights/best.pt'
        del model
    if a.device!='cpu':torch.cuda.empty_cache()
    model=YOLO(str(checkpoint))
    val=validate(model,render,records,a.device,torch,'val','stress')
    thresholds=np.r_[np.arange(.05,.96,.05),1.]
    scores=[(float(t),summarize(val,float(t))) for t in thresholds]
    eligible=[(t,r) for t,r in scores if r['negative_fpr']<=.05]
    selected=max(eligible,key=lambda p:(p[1]['correct_roi'],-p[1]['wrong_roi'],-p[1]['false_on_negative'],-p[0]))[0]
    traces={}
    for condition in ('clean','stress'):
        traces[condition]=validate(model,render,records,a.device,torch,'test',condition)
    traces['full_stress']=validate(model,render,records,a.device,torch,'test','stress',full=True)
    for name,data in traces.items():
        (out/(name+'-detections.json')).write_text(json.dumps(data,indent=2)+'\n')
    meta=dict(model='YOLO11n',ultralytics=__version__,torch=torch.__version__,device=a.device,
        cuda_gpu=torch.cuda.get_device_name() if a.device!='cpu' else None,dataset=stats,finetune=a.finetune,
        splits={k:sorted(v) for k,v in groups.items()},epochs=a.epochs,threshold=selected,
        threshold_rule='Selected on validation stress only; <=5% negative-frame alarms, then maximum correct ROI.',
        correct_roi_center_distance_px=ROI_ERR,val=summarize(val,selected),
        test={k:summarize(v,selected) for k,v in traces.items()},
        per_scene={name:{s:summarize([r for r in data if r['scene']==s],selected)
                          for s in sorted(groups['test'])} for name,data in traces.items()},
        checkpoint=str(checkpoint),
        qualification='Synthetic-only. Full-frame input is diagnostic: same tile-trained model at imgsz=640, not separately trained.')
    (out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
