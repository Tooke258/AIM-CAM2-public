"""Check static repeatability and cross-method offsets, without absolute truth."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from benchmark_guarded_static import candidates
from boundary_family_tracker import BoundaryFamilyTracker
from support_boundary_tracker import GuardedBoundaryTracker


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1);summaries=[]
    for case in json.loads(a.manifest.read_text())['cases']:
        cap=Path(case['capture']);w,h=json.loads((cap/'capture.json').read_text())['delivered_size']
        band=json.loads(Path(case['targets']).read_text())['targets'][0]['tray_rect'];by={}
        for r in json.loads(Path(case['coarse']).read_text())['frames']:by.setdefault(Path(r['path']).stem,[]).append(r)
        trackers={'guarded':GuardedBoundaryTracker(band),'family':BoundaryFamilyTracker(band)};rows=[]
        for file in sorted(cap.glob('frame_*.nv21')):
            gray=np.fromfile(file,np.uint8,count=w*h).reshape(h,w);cs=candidates(by[file.stem],band);row=dict(frame=file.name)
            for name,tracker in trackers.items():
                out=tracker.step(gray,cs);row[name]=out['fit']['center'] if out['fit'] else None
            rows.append(row)
        summary=dict(name=case['name'],frames=len(rows),no_absolute_truth=True)
        for name in trackers:
            centers=np.array([r[name] for r in rows if r[name] is not None]);summary[name]=dict(supported=len(centers),
                repeatability_p95_px=float(np.quantile(np.linalg.norm(centers-np.median(centers,axis=0),axis=1),.95)) if len(centers) else None)
        deltas=[np.linalg.norm(np.asarray(r['family'])-r['guarded']) for r in rows if r['family'] and r['guarded']]
        summary['method_center_difference_p95_px']=float(np.quantile(deltas,.95)) if deltas else None
        (a.output/(case['name']+'.json')).write_text(json.dumps(dict(summary=summary,frames=rows),indent=2)+'\n');summaries.append(summary);print(json.dumps(summary),flush=True)
    (a.output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__':main()
