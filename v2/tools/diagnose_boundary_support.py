"""Explain fine-search failures using unmodified refiners and current pixels."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch
import av
import cv2
import numpy as np
import scale_guided_boundary as guided
from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse
from trough_strip_reference import detect_trough_strip
from trough_width_reference import local_trough_width
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['video','upstream','scale-model','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--frames',nargs='+',type=int,default=[640,647,648,650,651,652,658,663,670,675]);a=p.parse_args()
    cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False)
    model=read(a.scale_model);audits=read(a.upstream/'coarse-audit.json');meta=read(a.upstream/'summary.json')
    if sha(a.video)!=meta['source_sha256']:raise ValueError('Source mismatch')
    rows=[]
    with av.open(str(a.video)) as video:
        for i,f in enumerate(video.decode(video=0)):
            if i not in a.frames:continue
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);ref=detect_trough_strip(gray)
            candidates=audits[i]['kept_candidates'];results=[]
            for coarse in candidates:
                calls=[]
                def wrap(family,fn):
                    def call(*args,**kwargs):
                        diagnostic=kwargs.get('diagnostics',{})
                        fit,reason=fn(*args,**kwargs)
                        calls.append(dict(family=family,seed=list(map(float,args[1])),reason=reason,diagnostic=diagnostic,fit=fit))
                        return fit,reason
                    return call
                with patch.object(guided,'refine_support_ellipse',wrap('ellipse',refine_support_ellipse)):
                    fit,detail=guided.refine_scale_guided(gray,coarse['center'],ref,model,circle_refiner=wrap('circle',refine_support_circle))
                counts=Counter((c['family']+':'+d['stage']) for c in calls for d in c['diagnostic'].get('proposals',[]))
                width=local_trough_width(ref,coarse['center'])
                result=dict(coarse=coarse,local_width_px=width,stage_counts=dict(counts),reason=detail['reason'],detail=detail,calls=calls)
                results.append(result);print(i,coarse['center'],'width',width,dict(counts),flush=True)
            rows.append(dict(frame=i,pts=f.pts,time_base=[f.time_base.numerator,f.time_base.denominator],reference=ref,results=results))
            if candidates:
                center=np.asarray(candidates[0]['center']);cx,cy=np.rint(center).astype(int)
                patch_image=image[max(0,cy-100):cy+100,max(0,cx-100):cx+100]
                cv2.imwrite(str(a.output/f'F{i:04d}-raw.jpg'),cv2.resize(patch_image,(600,600)))
                theta=np.arange(256,dtype=np.float32)*np.float32(2*np.pi/256);radii=np.arange(20,65,.25,dtype=np.float32)
                smooth=cv2.GaussianBlur(gray,(3,3),.8);gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
                mx=(center[0]+np.cos(theta)[:,None]*radii).astype(np.float32);my=(center[1]+np.sin(theta)[:,None]*radii).astype(np.float32)
                gradient=cv2.remap(gx,mx,my,cv2.INTER_LINEAR)*np.cos(theta)[:,None]+cv2.remap(gy,mx,my,cv2.INTER_LINEAR)*np.sin(theta)[:,None]
                heat=np.clip(gradient/2+128,0,255).astype(np.uint8)
                cv2.imwrite(str(a.output/f'F{i:04d}-signed-radial-gradient.jpg'),cv2.applyColorMap(cv2.resize(heat,(720,512)),cv2.COLORMAP_TURBO))
    summary=dict(source_sha256=meta['source_sha256'],frames=rows,algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['diagnose_boundary_support.py','scale_guided_boundary.py','refine_support_circle.py','refine_support_ellipse.py']})
    (a.output/'diagnostics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':main()
