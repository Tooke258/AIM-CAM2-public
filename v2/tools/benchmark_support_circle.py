"""Replay native NV21 luma with fixed center-refinement parameters, PC or CAM2."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from refine_support_circle import refine_support_circle


POLYGON=np.array([(376,424),(1702,516),(1678,670),(375,580)],np.float32)


def select_candidate(candidates):
    for candidate in sorted(candidates,key=lambda c:-c['confidence']):
        x,y,z,w=candidate['box']
        cx,cy=(x+z)/2,(y+w)/2
        diameter=(z-x+w-y)/2
        if candidate['confidence']>=.20 and 60<=diameter<=130 and cv2.pointPolygonTest(POLYGON,(cx,cy),False)>=0:
            return candidate
    return None


def summary(rows):
    accepted=[r for r in rows if r['result'][0] and r['result'][0]['center'] is not None]
    centers=np.array([r['result'][0]['center'] for r in accepted],dtype=float)
    coarse=np.array([r['seed'] for r in accepted],dtype=float)
    out=dict(total=len(rows),supported=len(accepted),no_absolute_truth=True)
    times=[r['processing_ms'] for r in rows if 'processing_ms' in r]
    if len(centers):
        out.update(center_median=np.median(centers,axis=0).tolist(),
                   center_deviation_from_median_p95_px=float(np.quantile(np.linalg.norm(centers-np.median(centers,axis=0),axis=1),.95)),
                   coarse_deviation_from_median_p95_px=float(np.quantile(np.linalg.norm(coarse-np.median(coarse,axis=0),axis=1),.95)),
                   refinement_p50_ms=float(np.quantile(times,.5)) if times else None,
                   refinement_p95_ms=float(np.quantile(times,.95)) if times else None)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--coarse',type=Path)
    p.add_argument('--negative',action='store_true')
    p.add_argument('--sweep',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--library',type=Path,help='Use native C ABI implementation')
    p.add_argument('--tracking',action='store_true',help='Native: carry support-ring initialization, reacquire on failure')
    a=p.parse_args()
    refine=refine_support_circle
    if a.library:
        from support_circle_native import NativeSupportCircle
        refine=NativeSupportCircle(a.library)
    if not a.negative and a.coarse is None:
        p.error('Positive replay needs coarse detections')
    if a.tracking and not a.library:
        p.error('Tracking replay requires native implementation')
    cv2.setNumThreads(1)
    meta=json.loads((a.capture/'capture.json').read_text())
    width,height=meta['delivered_size']
    if a.coarse:
        records=json.loads(a.coarse.read_text())['frames']
        detections={Path(r['path']).stem:r['candidates'] for r in records if r.get('setting','full320')=='full320'}
    rows=[]
    perturbations=[]
    files=sorted(a.capture.glob('frame_*.nv21'))
    # Warm image-processing kernels; exclude this from the measured sample distribution.
    if files:
        first=np.fromfile(files[0],np.uint8,count=width*height).reshape(height,width)
        if a.negative:
            seed=(1013.,542.)
        else:
            candidate=select_candidate(detections[files[0].stem])
            b=candidate['box'] if candidate else (1000,500,1020,550)
            seed=((b[0]+b[2])/2,(b[1]+b[3])/2)
        for _ in range(3):
            refine(first,seed)
    previous=None
    for file in files:
        raw=np.fromfile(file,np.uint8,count=width*height)
        assert raw.size==width*height
        gray=raw.reshape(height,width)
        if a.negative:
            seeds=[(float(x),float(505+(x-400)*.066)) for x in np.linspace(450,1620,13)]
        else:
            candidate=select_candidate(detections[file.stem])
            if candidate is None:
                rows.append(dict(frame=file.name,seed=None,result=[None,'NO COARSE CANDIDATE']))
                continue
            b=candidate['box'];seeds=[((b[0]+b[2])/2,(b[1]+b[3])/2)]
        for seed in seeds:
            processing_started=time.perf_counter()
            path='acquire'
            attempts_ms=0.
            if a.tracking and not a.negative and previous is not None:
                path='continue'
                result=refine(gray,previous['center'],support_ring_radius=previous['candidates'][0]['support_ring_radius'])
                if result[0]:
                    attempts_ms=result[0]['milliseconds']
                if not result[0] or result[0]['center'] is None or np.linalg.norm(np.array(result[0]['center'])-seed)>12:
                    path='reacquire'
                    result=refine(gray,seed)
                    if result[0]:result[0]['milliseconds']+=attempts_ms
            elif a.tracking and a.negative:
                path='continue_probe'
                result=refine(gray,seed,support_ring_radius=47.)
            else:
                result=refine(gray,seed)
            if a.tracking and not a.negative:
                previous=result[0] if result[0] and result[0]['center'] is not None else None
            rows.append(dict(frame=file.name,seed=seed,result=result,path=path,
                             processing_ms=(time.perf_counter()-processing_started)*1000))
            if a.sweep and not a.negative:
                sweep=[]
                for dx in (-4,0,4):
                    for dy in (-4,0,4):
                        trial=refine(gray,(seed[0]+dx,seed[1]+dy))
                        sweep.append(dict(offset=[dx,dy],result=trial))
                accepted=np.array([r['result'][0]['center'] for r in sweep if r['result'][0] and r['result'][0]['center'] is not None])
                perturbations.append(dict(frame=file.name,sweep=sweep,supported=len(accepted),
                    maximum_deviation_from_median_px=float(np.linalg.norm(accepted-np.median(accepted,axis=0),axis=1).max()) if len(accepted) else None))
    output=dict(method='Hough+subpixel support-ring ridge',radius_range=[40,62],search_px=12,
                input='native NV21 Y plane',negative=a.negative,summary=summary(rows),frames=rows,perturbations=perturbations,
                tracking=a.tracking,backend='native' if a.library else 'python',cv2_version=cv2.__version__,numpy_version=np.__version__)
    a.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output['summary']),flush=True)


if __name__=='__main__':
    main()
