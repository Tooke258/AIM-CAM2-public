"""Make train-only YOLO tiles from manually reviewed external frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from train_yolo_steel3mm import TILE_H, TILE_W, stress


def prepare(manifest, out):
    annotations=json.loads(manifest.read_text(encoding='utf-8-sig'))
    (out/'images').mkdir(parents=True,exist_ok=True)
    (out/'labels').mkdir(parents=True,exist_ok=True)
    tiles=[]
    for n,r in enumerate(annotations):
        im=cv2.imread(str(manifest.parent/r['image']))
        if im is None:
            raise ValueError(f"Cannot read {r['image']}")
        x,y,w,h=r['crop_xywh']
        xyxy=r['boxes_xyxy']
        if not (0<=x<x+w<=im.shape[1] and 0<=y<y+h<=im.shape[0]):
            raise ValueError(f"Crop outside source: {r['image']}")
        if abs(w/h-TILE_W/TILE_H)>.015:
            raise ValueError(f"Crop must be 4:3: {r['image']}")
        for x0,y0,x1,y1 in xyxy:
            if not (x<=x0<x1<=x+w and y<=y0<y1<=y+h):
                raise ValueError(f"Box outside reviewed crop: {r['image']}")
        im=cv2.resize(im[y:y+h,x:x+w],(TILE_W,TILE_H),interpolation=cv2.INTER_AREA)
        for k in range(2):
            # At most one additional sensor variant per reviewed crop.
            name=f'tile_{n:04}_{k}.png'
            tile=im if k==0 else stress(im,11000+n)
            if not cv2.imwrite(str(out/'images'/name),tile):
                raise OSError(f'Cannot write tile {name}')
            rows=[]
            for x0,y0,x1,y1 in xyxy:
                coords=np.array([(x0+x1)/2-x,(y0+y1)/2-y,x1-x0,y1-y0])/np.array([w,h,w,h])
                rows.append('0 '+' '.join(f'{v:.8f}' for v in coords))
            (out/'labels'/Path(name).with_suffix('.txt')).write_text(''.join(r+'\n' for r in rows))
            tiles.append(dict(name=name,source=r['source'],creator=r['creator'],license=r['license'],
                              group=r['group'],source_frame=r.get('source_frame'),crop_xywh=r['crop_xywh'],
                              boxes_xyxy=xyxy,transform='crop, resize, blur/noise/RGB565' if k else 'crop, resize'))
    (out/'provenance.json').write_text(json.dumps(dict(tiles=tiles),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.manifest,args.output)
