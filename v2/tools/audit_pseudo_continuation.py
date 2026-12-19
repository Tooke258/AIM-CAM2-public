"""Frozen full-video comparison: full pseudo search vs two short-age policies.

Sparse manual pairs enter only after inference. Both fast methods use the same
full-search anchors, frozen scale envelope, cached coarse association and .2 s
maximum anchor age. This is research replay, not an installed app or live test.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time
import av
import cv2
import numpy as np
from pseudo_boundary_continuation import PseudoBoundaryContinuation
from ellipse_numerics_native import NativeEllipseNumerics
from pseudo_boundary_detector import detect_pseudo_boundary
from paired_boundary_calibration import PairGeometry
from fit_pseudo_outer_mapping import predict_mapping
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from tracking_status_dashboard import longest_false_run
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def stats(v):
    return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if len(v) else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clips',type=int,nargs='+',default=[2,3,5]);p.add_argument('--numerics-library',type=Path);a=p.parse_args();cv2.setNumThreads(1)
    numerics=NativeEllipseNumerics(a.numerics_library) if a.numerics_library else None
    reviewed=a.base/'cam2-paired-calibration-20261120/reviewed';envelope=read(reviewed/'automatic-audit/detector.frozen-before-evaluation.json');mapping=read(reviewed/'manual-mapping/model.frozen-before-evaluation.json')
    camera=Path(__file__).resolve().parents[1]/'configs/cam2-bearing-brown4-candidate-20261119.json';geometry=PairGeometry(read(camera))
    if geometry.fingerprint!=mapping['camera_model_fingerprint']:raise ValueError('Camera/mapping mismatch')
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'sources').mkdir()
    names=['audit_pseudo_continuation.py','ellipse_numerics_native.py','pseudo_boundary_continuation.py','profile_boundary_continuation.py','pseudo_boundary_detector.py','refine_support_ellipse.py','trough_reference_batch.py','trough_strip_reference.py','trough_width_reference.py','paired_boundary_calibration.py','rail_spatial.py','fit_pseudo_outer_mapping.py','scale_guided_boundary.py']
    hashes={n:sha(Path(__file__).parent/n) for n in names}
    for n in names:shutil.copy2(Path(__file__).parent/n,a.output/'sources'/n)
    manifest=dict(source_sha256=hashes,max_anchor_age_s=.2,fast_results_refresh_anchor=False,envelope_sha256=sha(reviewed/'automatic-audit/detector.frozen-before-evaluation.json'),mapping_sha256=sha(reviewed/'manual-mapping/model.frozen-before-evaluation.json'),camera_sha256=sha(camera),manual_input_used_during_inference=False,adopted=False)
    manifest['native_library_sha256']=sha(a.numerics_library) if a.numerics_library else None
    (a.output/'frozen-before-run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summaries=[]
    for clip in a.clips:
        video=a.base/f'cam2-motion-batch-20261118-2110/clip_{clip}/source.mp4'
        upstream=a.base/(f'cam2-lock-continuity-20261119/clip5-final' if clip==5 else f'cam2-boundary-ridge-20261119/profile-frozen-clip{clip}')
        base=read(upstream/'observations.json');meta=read(upstream/'summary.json')
        if sha(video)!=meta['source_sha256']:raise ValueError('Source mismatch')
        out=a.output/f'clip{clip}';out.mkdir();rows=[];cases=[];trackers={m:PseudoBoundaryContinuation(m,numerics=numerics) for m in ['gradient','profile']}
        with av.open(str(video)) as source:
            for i,frame in enumerate(source.decode(video=0)):
                old=base[i];t=float(frame.pts*frame.time_base)
                if (frame.pts,[frame.time_base.numerator,frame.time_base.denominator])!=(old['pts'],old['time_base']):raise ValueError('PTS mismatch')
                gray=cv2.cvtColor(frame.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY);start=time.perf_counter();reference=detect_trough_strip(gray,edge_refiner=robust_edge_batch);reference_ms=(time.perf_counter()-start)*1000
                coarse=old['chosen_coarse'];start=time.perf_counter()
                full,detail=detect_pseudo_boundary(gray,coarse,reference,envelope) if coarse else (None,dict(reason='no_current_associated_detection'))
                full_ms=(time.perf_counter()-start)*1000
                record=dict(frame=i,pts=frame.pts,time_base=[frame.time_base.numerator,frame.time_base.denominator],time_s=t,reference_ms=reference_ms)
                outputs=dict(full=(full,dict(source='full',reason=detail['reason'],search_ms=full_ms)))
                for method,tracker in trackers.items():
                    fast,info=tracker.recover(t,gray,coarse,reference,envelope)
                    use_full=fast is None
                    if use_full:
                        candidate=full
                        if full:tracker.remember(t,gray,full,coarse,reference)
                        selected=dict(source='full' if full else 'missing',reason=detail['reason'],fast_reason=info['reason'],search_ms=info['milliseconds']+full_ms)
                    else:candidate=fast;selected=dict(source=method,reason=info['reason'],search_ms=info['milliseconds'])
                    selected['fast_detail']=info;outputs[method]=(candidate,selected)
                    # Save fixed current frames and automatically acquired anchors
                    # for later board microbenchmarks; annotations never supply seeds.
                    if fast and len([c for c in cases if c['method']==method])<4:
                        name=f'case-{method}-{i:04d}.png';cv2.imwrite(str(out/name),gray)
                        cases.append(dict(method=method,frame=i,time_s=t,image=name,anchor=deepcopy(tracker.previous),coarse=coarse,reference=reference,expected_center=fast['center']))
                        anchor_name=f'anchor-{method}-{i:04d}.png'
                        # Profiles themselves belong to an automatically acquired
                        # past image; serialize only the small sampled template.
                        if method=='profile':cases[-1]['profile_anchor']={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in tracker.profile.previous.items()}
                for method,(fit,info) in outputs.items():
                    corrected=None;outside=None
                    if fit:
                        feature=geometry.ellipse(fit['ellipse'],batch_rays=True);xy=np.asarray(feature['normalized_xy']);size=feature['angular_radius_proxy_rad'];bounds=np.asarray(mapping['normalized_xy_bounds'])
                        outside=not bool(np.all(xy>=bounds[:,0]) and np.all(xy<=bounds[:,1]) and mapping['angular_radius_proxy_bounds_rad'][0]<=size<=mapping['angular_radius_proxy_bounds_rad'][1])
                        uv=predict_mapping(mapping,xy);corrected=geometry.bearing.camera.project([*uv,1.]).tolist()
                    record[method]=dict(fit=fit,detail=info,mapped_center=corrected,mapping_outside_empirical_box=outside,measurement_valid=False,angle_valid=False)
                rows.append(record)
                if i%200==0:print('clip',clip,'frame',i,flush=True)
        if len(rows)!=len(base):raise ValueError('Incomplete replay')
        # Manual data accessed only after all predictions for this clip.
        pairs=[r for r in read(reviewed/'manual-pairs.json')['records'] if r['clip']==clip and r['pair_available']]
        manual=[]
        for pair in pairs:
            r=rows[pair['frame']];errors={}
            for method in ['full','gradient','profile']:
                v=r[method];fit=v['fit']
                errors[method]=dict(source=v['detail']['source'],pseudo_delta_px=float(np.linalg.norm(np.asarray(fit['center'])-pair['pseudo_ellipse']['center'])) if fit else None,outer_delta_px=float(np.linalg.norm(np.asarray(v['mapped_center'])-pair['outer_ellipse']['center'])) if fit else None)
            manual.append(dict(id=pair['id'],frame=pair['frame'],role=pair['role'],methods=errors))
        summary=dict(clip=clip,frames=len(rows),source_sha256=meta['source_sha256'],upstream_sha256=sha(upstream/'observations.json'),methods={},manual_checks=manual,adopted=False,angle_valid=False)
        for method in ['full','gradient','profile']:
            selected=[r[method] for r in rows];common=[(r['full']['fit'],r[method]['fit']) for r in rows if r['full']['fit'] and r[method]['fit']]
            summary['methods'][method]=dict(candidates=sum(v['fit'] is not None for v in selected),sources=dict(Counter(v['detail']['source'] for v in selected)),search_ms=stats([v['detail']['search_ms'] for v in selected]),fast_search_ms=stats([v['detail']['search_ms'] for v in selected if v['detail']['source']==method and method!='full']),longest_gap=longest_false_run([v['fit'] is not None for v in selected]),common_full_center_delta_px=stats([float(np.linalg.norm(np.asarray(x['center'])-y['center'])) for x,y in common]),new_without_full=sum(r['full']['fit'] is None and r[method]['fit'] is not None for r in rows),lost_full_candidate=sum(r['full']['fit'] is not None and r[method]['fit'] is None for r in rows),manual_outer_delta_px=stats([r['methods'][method]['outer_delta_px'] for r in manual if r['methods'][method]['outer_delta_px'] is not None]))
        for name,value in [('observations.json',rows),('summary.json',summary),('board-cases.json',cases)]: (out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        summaries.append(summary);print(json.dumps(dict(clip=clip,methods=summary['methods'])),flush=True)
    if hashes!={n:sha(Path(__file__).parent/n) for n in names}:raise ValueError('Code changed during run')
    (a.output/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
