"""Prepare unlabelled real stills for CAM2 replay with explicit source-to-input maps."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--roi',nargs=4,type=int,required=True)
    p.add_argument('--search-band',nargs=4,type=int)
    a=p.parse_args()
    import cv2
    import numpy as np
    out=a.capture/'npu-input'
    (out/'tiles').mkdir(parents=True,exist_ok=False)
    rows=[]
    for file in sorted(a.capture.glob('frame_*.png')):
        src=cv2.imread(str(file))
        if src is None:
            raise ValueError(file)
        regions=[('full320',(0,0,src.shape[1],src.shape[0])),('native_roi320',a.roi)]
        if a.search_band:
            regions.append(('trough_roi320',a.search_band))
        for setting,(x,y,w,h) in regions:
            if w<1 or h<1 or min(x,y)<0 or x+w>src.shape[1] or y+h>src.shape[0]:
                raise ValueError('Region outside source frame')
            scale=320/max(w,h)
            rw,rh=round(w*scale),round(h*scale)
            px,py=(320-rw)//2,(320-rh)//2
            padded=np.full((320,320,3),114,np.uint8)
            padded[py:py+rh,px:px+rw]=cv2.resize(src[y:y+h,x:x+w],(rw,rh),interpolation=cv2.INTER_LINEAR)
            name=file.stem+'-'+setting+'.png'
            assert cv2.imwrite(str(out/'tiles'/name),padded)
            rows.append(dict(path=file.name,setting=setting,truth_kind='none; real unlabelled diagnostic frame',
                tiles=[dict(name=name,x=x,y=y,scale=scale,pad_x=px,pad_y=py)]))
    if not rows:
        raise ValueError('No source stills')
    (out/'frames.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    print('Prepared',len(rows),'inputs without center ground truth',flush=True)


if __name__=='__main__':
    main()
