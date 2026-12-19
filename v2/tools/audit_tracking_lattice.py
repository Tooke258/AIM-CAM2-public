"""Compare detector-relative and fixed-image seeds without temporal holding."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import av
import cv2
import numpy as np
from audit_tracking_polarity import contact, geometry, sha, stats
from render_boundary_comparisons import Video
from scale_guided_boundary import refine_scale_guided
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip


def render(image,index,t,seed,results):
    canvas=np.full((1080,1920,3),20,np.uint8)
    cv2.putText(canvas,f'Same-frame tracking | F{index} | source PTS {t:.3f}s',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.9,(235,235,235),2,cv2.LINE_AA)
    cx,cy=np.clip(np.rint(seed).astype(int),[112,112],[image.shape[1]-113,image.shape[0]-113])
    for x,name,title in [(0,'optimized','Baseline: detector-relative seeds'),(960,'lattice','Experimental: fixed image lattice')]:
        marked=image.copy();r=results[name]
        if r['ellipse']:
            e=r['ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,255,255),2,cv2.LINE_AA)
            cv2.drawMarker(marked,tuple(map(round,e['center'])),(255,220,60),cv2.MARKER_CROSS,20,2)
        canvas[85:625,x:x+960]=cv2.resize(marked,(960,540))
        canvas[670:990,x+20:x+340]=cv2.resize(marked[cy-112:cy+112,cx-112:cx+112],(320,320))
        cv2.putText(canvas,title,(x+20,70),cv2.FONT_HERSHEY_SIMPLEX,.7,(235,235,235),1,cv2.LINE_AA)
        cv2.putText(canvas,'CANDIDATE' if r['center'] else 'MISSING',(x+365,725),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,220,60),2,cv2.LINE_AA)
        for j,part in enumerate(r['reason'].split('_')):
            cv2.putText(canvas,part,(x+365,770+j*27),cv2.FONT_HERSHEY_SIMPLEX,.57,(225,225,225),1,cv2.LINE_AA)
    cv2.putText(canvas,'Offline source-time replay; unqualified pixel candidates; missing observations remain missing.',(20,1045),cv2.FONT_HERSHEY_SIMPLEX,.7,(180,200,235),1,cv2.LINE_AA)
    return canvas


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','coarse','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--baseline-dir',type=Path);p.add_argument('--render',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    coarse=json.loads(a.coarse.read_text(encoding='utf-8'));model=json.loads(a.model.read_text())
    if sha(a.video)!=coarse['video_sha256']:raise ValueError('Video/coarse hash mismatch')
    by={}
    for row in coarse['frames']:by.setdefault(row['frame'],[]).append(row)
    baseline=None
    if a.baseline_dir:
        if json.loads((a.baseline_dir/'summary.json').read_text())['source_sha256']!=coarse['video_sha256']:raise ValueError('Baseline source mismatch')
        baseline=json.loads((a.baseline_dir/'observations.json').read_text())
    a.output.mkdir(parents=True,exist_ok=False)
    writer=Video(a.output/'comparison.mp4') if a.render else None
    records=[];mismatches=[];changes=[];panels=[];timings=dict(optimized=[],lattice=[]);last=np.array([960.,540.])
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            entries=by[i];tb=[f.time_base.numerator,f.time_base.denominator]
            if (f.pts,tb)!=(entries[0]['pts'],entries[0]['time_base']):raise ValueError('Source PTS mismatch')
            if baseline and (f.pts,tb)!=(baseline[i]['pts'],baseline[i]['time_base']):raise ValueError('Baseline PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            ref=baseline[i]['reference'] if baseline else detect_trough_strip(gray)
            cs=proposals(entries,[350,420,1370,230]);results={}
            if cs:last=np.asarray(cs[0]['center'])
            for name in (['optimized','lattice'] if i%2==0 else ['lattice','optimized']):
                start=time.perf_counter()
                fit,diag=refine_scale_guided(gray,cs[0]['center'],ref,model,seed_policy='coarse' if name=='optimized' else 'image_lattice') if len(cs)==1 else (None,dict(reason='no_unique_coarse_candidate'))
                elapsed=(time.perf_counter()-start)*1000
                if len(cs)==1:timings[name].append(elapsed)
                results[name]=geometry(fit,diag)
            if baseline and any(results['optimized'][k]!=baseline[i][k] for k in results['optimized']):mismatches.append(i)
            old,new=results['optimized'],results['lattice']
            changed=old!=new
            if changed:
                kind='added' if old['center'] is None and new['center'] is not None else ('removed' if old['center'] is not None and new['center'] is None else 'changed')
                distance=float(np.linalg.norm(np.asarray(old['center'])-new['center'])) if old['center'] and new['center'] else None
                changes.append(dict(frame=i,kind=kind,center_shift_px=distance,old_reason=old['reason'],new_reason=new['reason']))
                if kind!='changed' or distance is not None and distance>.5:
                    panels.append(contact(image,i,last,results,names=('raw','optimized','lattice')))
            records.append(dict(frame=i,time_s=entries[0]['time_s'],pts=f.pts,time_base=tb,results=results,measurement_valid=False))
            if writer:writer.push(render(image,i,entries[0]['time_s'],last,results),entries[0]['time_s'],'full_source_clip')
            if i%100==0:print('lattice replay',i,'changed',len(changes),flush=True)
    if len(records)!=len(by) or baseline and len(records)!=len(baseline):raise ValueError('Incomplete replay')
    export=writer.close() if writer else None
    sheets=[]
    for start in range(0,len(panels),6):
        name=f'changes-{start//6+1:02d}.jpg';cv2.imwrite(str(a.output/name),np.vstack(panels[start:start+6]));sheets.append(name)
    summary=dict(frames=len(records),seed_lattice_px=4,temporal_prior_used=False,predictions_inserted=False,measurement_valid=False,
        candidate_counts={name:sum(r['results'][name]['center'] is not None for r in records) for name in timings},
        reasons={name:dict(Counter(r['results'][name]['reason'] for r in records)) for name in timings},
        changes=dict(Counter(r['kind'] for r in changes)),changed_frames=changes,
        common_center_shift_px=stats([r['center_shift_px'] for r in changes if r['center_shift_px'] is not None]),
        frozen_baseline_mismatches=mismatches,fine_search_ms={name:stats(values) for name,values in timings.items()},
        timing_scope='One-thread PC fine search only; alternating order; no camera, decode, reference extraction, YOLO or render time',
        source_sha256=coarse['video_sha256'],coarse_sha256=sha(a.coarse),model_sha256=sha(a.model),
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['scale_guided_boundary.py','refine_support_circle.py','refine_support_ellipse.py','audit_tracking_lattice.py','audit_tracking_polarity.py']},
        added_candidates_not_independently_verified=True,contact_sheets=sheets,export=export)
    for name,data in [('summary.json',summary),('observations.json',records)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['changed_frames','contact_sheets','algorithm_sha256']},indent=2),flush=True)
    if mismatches:raise ValueError('Default branch changed frozen geometry')


if __name__=='__main__':main()
