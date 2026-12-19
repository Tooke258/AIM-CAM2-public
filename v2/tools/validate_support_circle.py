"""Known-center image fixtures for refinement: moving sphere, changing size, and dropout."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from refine_support_circle import refine_support_circle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step-px',type=float,default=.8)
    p.add_argument('--tracking',action='store_true',help='Exercise Python or native continuation')
    a=p.parse_args()
    if a.library:
        from support_circle_native import NativeSupportCircle
        refine=NativeSupportCircle(a.library)
    else:
        refine=refine_support_circle
    cv2.setNumThreads(1)
    yy,xx=np.mgrid[:320,:512]
    rng=np.random.default_rng(3218)
    errors=[]
    missing=0
    false=0
    modes=[]
    previous=None
    for frame in range(40):
        cx,cy=195.3+a.step_px*frame,159.4+1.5*np.sin(frame*.12)
        radius=46+2*np.sin(frame*.16)
        visible=not 15<=frame<18
        image=np.full(xx.shape,185.,np.float32)
        if visible:
            # A displaced soft cast shadow, then an opaque ball with bright internal reflections.
            shadow=np.exp(-((xx-cx+8)**2+(yy-cy-9)**2)/(2*(radius*.9)**2))
            image-=40*shadow
            distance=np.hypot(xx-cx,yy-cy)
            alpha=np.clip(radius+.5-distance,0,1)
            image=image*(1-alpha)+70*alpha
            image[(xx-cx-13)**2+(yy-cy+12)**2<5**2]=245
            image[(xx-cx+12)**2/12**2+(yy-cy+4)**2/20**2<1]=125
        image=cv2.GaussianBlur(image,(0,0),.65)
        image=np.clip(image+rng.normal(0,.8,image.shape),0,255).astype(np.uint8)
        seed=(cx+float(rng.normal(0,1.5)),cy+float(rng.normal(0,1.5)))
        if previous is not None and (a.library or a.tracking):
            result=refine(image,previous['center'],support_ring_radius=previous['candidates'][0]['support_ring_radius'])
            mode='continue'
            if not result[0] or result[0]['center'] is None:
                result=refine(image,seed);mode='reacquire'
        else:
            result=refine(image,seed);mode='acquire'
        valid=result[0] is not None and result[0]['center'] is not None
        previous=result[0] if valid else None
        modes.append(mode)
        if not visible:
            false+=valid
        elif valid:
            errors.append(float(np.linalg.norm(np.array(result[0]['center'])-[cx,cy])))
        else:
            missing+=1
    summary=dict(qualification='Synthetic known centers only; not real accuracy',visible_frames=37,
                 step_px=a.step_px,
                 supported=len(errors),missing=missing,false_on_dropout=false,
                 center_error_p95_px=float(np.quantile(errors,.95)) if errors else None,
                 maximum_center_error_px=max(errors) if errors else None,modes=modes)
    a.output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
    assert false==0 and missing<=2 and max(errors)<.8,'Synthetic regression failed'


if __name__=='__main__':
    main()
