"""Paired old/optimized/outward replay; candidates are not identity labels."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np
from scale_guided_boundary import refine_scale_guided
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()


def load_before(directory):
    modules = {}
    for name in ['refine_support_circle', 'refine_support_ellipse', 'scale_guided_boundary']:
        spec = importlib.util.spec_from_file_location('_before_'+name, directory/(name+'.py'))
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        modules[name] = module
    scale = modules['scale_guided_boundary']
    scale.refine_support_circle = modules['refine_support_circle'].refine_support_circle
    scale.refine_support_ellipse = modules['refine_support_ellipse'].refine_support_ellipse
    return scale.refine_scale_guided


def geometry(fit, diagnostic):
    return dict(center=fit['center'] if fit else None, ellipse=fit['ellipse'] if fit else None,
                geometry_family=fit['geometry_family'] if fit else None, reason=diagnostic['reason'])


def stats(values):
    a = np.asarray(values, float)
    return (dict(n=len(a), mean=float(a.mean()), p50=float(np.median(a)), p95=float(np.percentile(a, 95)))
            if len(a) else dict(n=0))


def contact(image, frame, center, results, names=('raw','optimized','outward')):
    cx, cy = np.rint(center).astype(int)
    x0, y0 = max(0, cx-90), max(0, cy-90)
    x1, y1 = min(image.shape[1], cx+90), min(image.shape[0], cy+90)
    tiles = []
    for name in names:
        marked = image.copy()
        if name != 'raw' and results[name]['ellipse']:
            e = results[name]['ellipse']
            cv2.ellipse(marked, (tuple(e['center']), tuple(e['diameters']), e['angle_deg']), (0,255,255), 1, cv2.LINE_AA)
            cv2.drawMarker(marked, tuple(map(round,e['center'])), (0,255,255), cv2.MARKER_CROSS, 10, 1)
        tile = cv2.resize(marked[y0:y1,x0:x1], (240,240))
        cv2.rectangle(tile,(0,0),(239,42),(15,15,15),-1)
        cv2.putText(tile, f'F{frame} {name}',(5,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        if name != 'raw':
            cv2.putText(tile,'candidate' if results[name]['center'] else 'MISSING',(5,35),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['video','coarse','model','before-dir','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--baseline-dir',type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    coarse=json.loads(a.coarse.read_text(encoding='utf-8'));model=json.loads(a.model.read_text())
    if sha(a.video)!=coarse['video_sha256']:raise ValueError('Video/coarse hash mismatch')
    by={}
    for row in coarse['frames']:by.setdefault(row['frame'],[]).append(row)
    baseline=None
    if a.baseline_dir:
        if json.loads((a.baseline_dir/'summary.json').read_text())['source_sha256']!=coarse['video_sha256']:
            raise ValueError('Baseline hash mismatch')
        baseline=json.loads((a.baseline_dir/'observations.json').read_text())
    legacy=load_before(a.before_dir)
    functions=dict(before=legacy,optimized=refine_scale_guided,
                   outward=lambda *args:refine_scale_guided(*args,circle_gradient='outward'))
    a.output.mkdir(parents=True,exist_ok=False)
    records=[];panels=[];timings={key:[] for key in functions};changes=[];optimization_mismatches=[];frozen_mismatches=[]
    # Warm numerical/OpenCV paths once before timings. Decode/YOLO/reference
    # extraction are deliberately outside this paired fine-search benchmark.
    warm=np.full((260,320),220,np.uint8)
    cv2.circle(warm,(158,130),45,70,-1)
    reference=dict(valid=True,top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[0,320])
    warm_model=dict(normalized_diameter_median=[.9,.9],normalized_diameter_intervals=[[.88,.92],[.88,.92]],center_x_coverage=[80.,260.])
    for fn in functions.values():fn(warm,[158.,130.],reference,warm_model)
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            entries=by[i];tb=[f.time_base.numerator,f.time_base.denominator]
            if (entries[0]['pts'],entries[0]['time_base'])!=(f.pts,tb):raise ValueError('PTS mismatch')
            if baseline and (baseline[i]['pts'],baseline[i]['time_base'])!=(f.pts,tb):raise ValueError('Baseline PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            reference=baseline[i]['reference'] if baseline else detect_trough_strip(gray)
            cs=proposals(entries,[350,420,1370,230]);results={};diagnostics={}
            order=list(functions);order=order[i%3:]+order[:i%3]
            for key in order:
                started=time.perf_counter()
                fit,diag=functions[key](gray,cs[0]['center'],reference,model) if len(cs)==1 else (None,dict(reason='no_unique_coarse_candidate'))
                elapsed=(time.perf_counter()-started)*1000
                if len(cs)==1:timings[key].append(elapsed)
                results[key]=geometry(fit,diag);diagnostics[key]=diag
            if results['before']!=results['optimized']:optimization_mismatches.append(i)
            if baseline and any(results['before'][key]!=baseline[i][key] for key in results['before']):frozen_mismatches.append(i)
            changed=results['optimized']!=results['outward']
            row=dict(frame=i,time_s=entries[0]['time_s'],pts=f.pts,time_base=tb,results=results,
                     measurement_valid=False,change=changed)
            if changed:
                old,new=results['optimized'],results['outward']
                kind='added' if old['center'] is None and new['center'] is not None else ('removed' if new['center'] is None and old['center'] is not None else 'changed')
                distance=float(np.linalg.norm(np.asarray(old['center'])-new['center'])) if old['center'] and new['center'] else None
                change=dict(frame=i,time_s=row['time_s'],kind=kind,center_shift_px=distance,
                            old_reason=old['reason'],new_reason=new['reason'])
                changes.append(change)
                row['attempt_reasons']={key:dict(Counter(d['reason'] for d in diagnostics[key].get('attempts',[]))) for key in ['optimized','outward']}
                panels.append(contact(image,i,cs[0]['center'],results))
            records.append(row)
            if i%100==0:print('audited',i,'changes',len(changes),'optimization mismatches',len(optimization_mismatches),flush=True)
    if len(records)!=len(by) or (baseline and len(records)!=len(baseline)):raise ValueError('Incomplete replay')
    sheets=[]
    for start in range(0,len(panels),6):
        sheet=np.vstack(panels[start:start+6]);name=f'changes-{start//6+1:02d}.jpg'
        cv2.imwrite(str(a.output/name),sheet);sheets.append(name)
    report=dict(frames=len(records),candidate_counts={key:sum(row['results'][key]['center'] is not None for row in records) for key in functions},
        reason_counts={key:dict(Counter(row['results'][key]['reason'] for row in records)) for key in functions},
        optimization_exact_geometry_mismatches=optimization_mismatches,frozen_baseline_mismatches=frozen_mismatches,
        outward_changes=dict(Counter(row['kind'] for row in changes)),changed_frames=changes,
        paired_fine_search_ms={key:stats(values) for key,values in timings.items()},
        timing_scope='PC CPU one thread, same decoded frame/reference/seed, rotating variant order; excludes camera, YOLO, decode, reference extraction and encoding',
        measurement_valid=False,added_identity_unverified=True,physical_center_accuracy_unknown=True,predictions_inserted=False,
        contact_sheets=sheets,source_sha256=coarse['video_sha256'],coarse_sha256=sha(a.coarse),model_sha256=sha(a.model),
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['refine_support_circle.py','refine_support_ellipse.py','scale_guided_boundary.py','audit_tracking_polarity.py']},
        before_sha256={path.name:sha(path) for path in sorted(a.before_dir.glob('*.py'))})
    for name,data in [('summary.json',report),('observations.json',records)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in report.items() if key not in ['changed_frames','algorithm_sha256','before_sha256']},indent=2),flush=True)
    if optimization_mismatches or frozen_mismatches:raise ValueError('Geometry regression detected')


if __name__=='__main__':main()
