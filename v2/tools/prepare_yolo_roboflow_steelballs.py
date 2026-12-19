"""Convert Small Steel Balls v1 train images to native-scale acquisition tiles."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

from train_yolo_steel3mm import TILE_H, TILE_W, stress


SOURCE='https://universe.roboflow.com/dongruidas-workspace/small-steel-balls/dataset/1'


def get_labels(archive, path, width, height):
    name=PurePosixPath(path).with_suffix('.txt').name
    rows=archive.read(f'train/labels/{name}').decode().splitlines()
    boxes=[]
    for row in filter(str.strip,rows):
        cls,x,y,w,h=map(float,row.split())
        b=(width*(x-w/2),height*(y-h/2),width*(x+w/2),height*(y+h/2))
        if cls!=0 or not (0<w<=1 and 0<h<=1 and 0<=x<=1 and 0<=y<=1):
            raise ValueError(f'Invalid source label: {path}: {row}')
        # A few source boxes cross the image boundary. Preserve their overlap
        # for crop exclusion, but never use a truncated sphere as a positive.
        boxes.append((max(0.,b[0]),max(0.,b[1]),min(width,b[2]),min(height,b[3])))
    return boxes


def select_crop(boxes, width, height, rng):
    # Multiples of four preserve 4:3, including when the source is portrait.
    max_h=min(height,width*3//4)
    if not boxes:
        h=min(max_h,1536)//3*3
        w=h*4//3
        return (int(rng.integers(width-w+1)),int(rng.integers(height-h+1)),w,h,[])
    for _ in range(24):
        j=int(rng.integers(len(boxes)))
        x0,y0,x1,y1=boxes[j]
        if not (1<=x0<x1<=width-1 and 1<=y0<y1<=height-1):
            continue
        size=min(x1-x0,y1-y0)
        target=float(rng.uniform(7,13))
        h=int(np.clip(TILE_H*size/target,TILE_H,max_h))//3*3
        w=h*4//3
        x=int(np.clip((x0+x1)/2-w*rng.uniform(.26,.74),0,width-w))
        y=int(np.clip((y0+y1)/2-h*rng.uniform(.34,.66),0,height-h))
        visible=[]
        clipped=False
        for b in boxes:
            bx,by,ex,ey=b
            if ex<=x or ey<=y or bx>=x+w or by>=y+h:
                continue
            if not (x<=bx<ex<=x+w and y<=by<ey<=y+h and 1<=bx<ex<=width-1 and 1<=by<ey<=height-1):
                clipped=True
                break
            visible.append(b)
        if not clipped and boxes[j] in visible and 5<=size*TILE_H/h<=18:
            return x,y,w,h,visible
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    images=a.output/'images'
    labels=a.output/'labels'
    images.mkdir(parents=True,exist_ok=True)
    labels.mkdir(exist_ok=True)
    with a.zip.open('rb') as handle:
        digest=hashlib.file_digest(handle,'sha256').hexdigest()
    tiles,skipped=[],[]
    rng=np.random.default_rng(20261112)
    with ZipFile(a.zip) as archive:
        yaml=archive.read('data.yaml').decode()
        if "names: ['small_steel_ball']" not in yaml or SOURCE not in yaml or 'license: CC BY 4.0' not in yaml:
            p.error('Archive is not the expected single-class CC BY 4.0 export of Small Steel Balls v1')
        paths=sorted({n for n in archive.namelist() if n.startswith('train/images/') and n.lower().endswith('.jpg')})
        if not paths:
            p.error('Archive has no train images')
        for i,path in enumerate(paths):
            im=cv2.imdecode(np.frombuffer(archive.read(path),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if im is None:
                raise ValueError(f'Image decode failed: {path}')
            height,width=im.shape[:2]
            boxes=get_labels(archive,path,width,height)
            crop=select_crop(boxes,width,height,rng)
            if crop is None:
                skipped.append(path)
                continue
            x,y,w,h,visible=crop
            tile=cv2.resize(im[y:y+h,x:x+w],(TILE_W,TILE_H),interpolation=cv2.INTER_AREA)
            if i%2:
                tile=stress(tile,12000+i)
            name=f'ssb_{i:04}.png'
            if not cv2.imwrite(str(images/name),tile):
                raise OSError(f'Could not write {name}')
            rows=[]
            for x0,y0,x1,y1 in visible:
                coords=((.5*(x0+x1)-x)/w,(.5*(y0+y1)-y)/h,(x1-x0)/w,(y1-y0)/h)
                rows.append('0 '+' '.join(f'{z:.8f}' for z in coords))
            (labels/f'ssb_{i:04}.txt').write_text(''.join(r+'\n' for r in rows))
            tiles.append(dict(name=name,source=SOURCE,creator='dongruidas Workspace',license='CC BY 4.0',
                              group='small-steel-balls-v1/train',source_image=path,crop_xywh=[x,y,w,h],
                              labels=len(rows),sensor_variant=bool(i%2)))
    info=dict(archive_sha256=digest,source_train_images=len(paths),skipped=skipped,tiles=tiles)
    (a.output/'provenance.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(f"Used {len(tiles)}/{len(paths)} training images; {sum(not t['labels'] for t in tiles)} empty tiles, "
          f"{sum(t['labels'] for t in tiles)} steel-ball boxes.")


if __name__=='__main__':
    main()
