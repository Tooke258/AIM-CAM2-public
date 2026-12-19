"""Compare isolated circle state with guarded recovery on independent static captures."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np

from support_boundary_tracker import GuardedBoundaryTracker


def candidates(records,band):
    x0,y0,width,height=band;items=[]
    for r in records:
        for c in r['candidates']:
            x,y,z,w=c['box'];cx,cy=(x+z)/2,(y+w)/2
            if c['confidence']>=.2 and 60<=(z-x+w-y)/2<=130 and x0<=cx<x0+width and y0<=cy<y0+height:
                items.append(c|dict(center=[cx,cy]))
    kept=[]
    for c in sorted(items,key=lambda c:-c['confidence']):
        if all(np.linalg.norm(np.array(c['center'])-q['center'])>16 for q in kept):kept.append(c)
    return kept[:8]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1);summaries=[]
    for case in json.loads(a.manifest.read_text())['cases']:
        cap=Path(case['capture']);width,height=json.loads((cap/'capture.json').read_text())['delivered_size']
        target=json.loads(Path(case['targets']).read_text())['targets'][0];band=target['tray_rect']
        records=json.loads(Path(case['coarse']).read_text())['frames'];by={}
        for r in records:by.setdefault(Path(r['path']).stem,[]).append(r)
        full=GuardedBoundaryTracker(band);classic=GuardedBoundaryTracker(band);rows=[]
        for file in sorted(cap.glob('frame_*.nv21')):
            gray=np.fromfile(file,np.uint8,count=width*height).reshape(height,width);cs=candidates(by[file.stem],band)
            with patch('support_boundary_tracker.refine_support_boundary',return_value=(None,'DISABLED')):
                old=classic.step(gray,cs)
            started=time.perf_counter();new=full.step(gray,cs);duration=(time.perf_counter()-started)*1000
            oc=old['fit']['center'] if old['fit'] else None;nc=new['fit']['center'] if new['fit'] else None
            if old['existing_circle_supported']!=new['existing_circle_supported'] or (oc and oc!=nc):
                raise RuntimeError('Recovery contaminated the isolated circle stream')
            rows.append(dict(frame=file.name,classic=oc,guarded=nc,existing=new['existing_circle_supported'],
                recovery=new['recovery_supported'],source=new['fit']['center_source'] if new['fit'] else None,milliseconds=duration))
        centers=np.array([r['guarded'] for r in rows if r['guarded']])
        summary=dict(name=case['name'],frames=len(rows),classic=sum(r['classic'] is not None for r in rows),
            guarded=len(centers),recovery=sum(r['recovery'] for r in rows),all_classic_centers_unchanged=True,
            deviation_p95_px=float(np.quantile(np.linalg.norm(centers-np.median(centers,axis=0),axis=1),.95)) if len(centers) else None,
            processing_p95_ms=float(np.quantile([r['milliseconds'] for r in rows],.95)),no_absolute_truth=True)
        (a.output/(case['name']+'.json')).write_text(json.dumps(dict(summary=summary,frames=rows),indent=2)+'\n')
        summaries.append(summary);print(json.dumps(summary),flush=True)
    (a.output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__':main()
