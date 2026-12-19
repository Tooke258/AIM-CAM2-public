"""Scene detector training from independent manual ellipses, split by video."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import cv2
import numpy as np
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','rehearsal-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();samples=json.loads(a.manifest.read_text(encoding='utf-8'));a.output.mkdir(parents=True,exist_ok=False)
    for split in ['train','val']:
        for name in ['images','labels']:(a.output/name/split).mkdir(parents=True)
    records=[];negative_tiles=[];source_counts={2:0,3:0}
    for sample in samples:
        if sample['role']!='calibration_review' or not sample['manual_fit_valid']:continue
        clip=int(re.search(r'C(\d+)-F',sample['id']).group(1))
        if clip not in [2,3]:raise ValueError('Only calibration videos 2 and 3 allowed')
        split='train' if clip==2 else 'val';source_counts[clip]+=1;pimage=Path(sample['image_path'])
        if sha(pimage)!=sample['image_sha256']:raise ValueError('Manual source image mismatch')
        image=cv2.imread(str(pimage));e=sample['manual_ellipse'];x,y=e['center'];aa,bb=np.asarray(e['diameters'])/2;angle=math.radians(e['angle_deg'])
        rx=math.hypot(aa*math.cos(angle),bb*math.sin(angle));ry=math.hypot(aa*math.sin(angle),bb*math.cos(angle));box=np.array([x-rx,y-ry,x+rx,y+ry])
        views=[('full',(0,0,1920,1080)),('band',(300,380,1440,560))]+[(f'tile{j}',(xx,380,640,560)) for j,xx in enumerate([300,700,1100])]
        views += [('negative_bag',(300,300,640,160)),('negative_upper',(0,0,1920,450))]
        for name,(cx,cy,w,h) in views:
            negative=name.startswith('negative');fully=cx<=box[0] and cy<=box[1] and box[2]<=cx+w and box[3]<=cy+h
            intersects=not (box[2]+5<=cx or box[0]-5>=cx+w or box[3]+5<=cy or box[1]-5>=cy+h)
            if negative and intersects:raise ValueError('Negative crop intersects expanded manual sphere box')
            if not negative and not fully:continue
            key=sample['id']+'_'+name;crop=image[cy:cy+h,cx:cx+w]
            ip=a.output/'images'/split/(key+'.png');lp=a.output/'labels'/split/(key+'.txt');cv2.imwrite(str(ip),crop)
            label='' if negative else f'0 {(x-cx)/w:.9f} {(y-cy)/h:.9f} {2*rx/w:.9f} {2*ry/h:.9f}\n'
            lp.write_text(label,encoding='utf-8')
            records.append(dict(id=key,source_id=sample['id'],video=clip,split=split,roi=[cx,cy,w,h],negative=negative,
                label_source='crop excludes expanded independently annotated sphere; single-ball scene' if negative else 'independent manual silhouette ellipse AABB',
                image_sha256=sha(ip),label_sha256=sha(lp),source_sha256=sample['image_sha256']))
            if negative and name=='negative_bag':negative_tiles.append(cv2.resize(crop,(480,120)))
    for group in ['train','external/7caef2c0ea16c659']:
        files=sorted((a.rehearsal_root/'images'/group).glob('*'))
        files=[p for p in files if p.suffix.lower() in ['.png','.jpg','.jpeg']]
        if len(files)<32:raise ValueError('Insufficient existing training rehearsal pool')
        for n,index in enumerate(np.linspace(0,len(files)-1,32).round().astype(int)):
            image=files[index];label=a.rehearsal_root/'labels'/group/image.with_suffix('.txt').name
            if not label.is_file():raise ValueError('Rehearsal label missing')
            key=f'rehearsal_{group.replace("/","_")}_{n:03d}'
            shutil.copy2(image,a.output/'images/train'/(key+image.suffix));shutil.copy2(label,a.output/'labels/train'/(key+'.txt'))
            records.append(dict(id=key,split='train',source=str(image),label_source='existing training corpus only; no old validation or test images',image_sha256=sha(image),label_sha256=sha(label),rehearsal=True))
    (a.output/'ball.yaml').write_text(f'path: "{a.output.resolve().as_posix()}"\ntrain: images/train\nval: images/val\nnames: {{0: steel_ball}}\n')
    summary=dict(source_images_by_video=source_counts,split_policy='video2 train, video3 validation; videos4/5 excluded',
        counts={s:sum(r['split']==s for r in records) for s in ['train','val']},source_manifest_sha256=sha(a.manifest),
        records=records,negative_visual_review_complete=False,negative_review_required_before_training=True)
    (a.output/'provenance.json').write_text(json.dumps(summary,indent=2)+'\n')
    cv2.imwrite(str(a.output/'negative-contact.jpg'),np.vstack(negative_tiles))
    print(json.dumps({k:summary[k] for k in ['source_images_by_video','counts','split_policy']}),flush=True)


if __name__=='__main__':main()
