"""Chronological outer-local -> outer-full -> optional pseudo fallback experiment.

Actual staged calls are timed before a separate same-frame full-search control.
Manual labels never enter inference. Cached associated detections are reused;
this experiment does not claim newly verified NPU or object identity behavior.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import shutil
import time
import av
import cv2
import numpy as np
from outer_first_tracking import OuterFirstTracker,OuterLocalRefiner,PseudoMappedFallback,FullOuterSearch,LocalGatePolicy,OUTER_POLICIES
from scale_guided_boundary import refine_scale_guided
from tracking_cpu_native import NativeTrackingCircle,SAMPLING_PROFILES
from ellipse_numerics_native import NativeEllipseNumerics
from mandatory_numerics_native import NativeMandatoryNumerics
from parallel_circle_batches import ParallelCircleBatches
from budgeted_outer_search import BudgetedOuterSearch
from paired_boundary_calibration import PairGeometry
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage
from tracking_status_dashboard import longest_false_run
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def stats(v):return dict(n=len(v),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),mean=float(np.mean(v)),max=float(np.max(v))) if v else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--clips',nargs='+',type=int,default=[2,3,5])
    p.add_argument('--circle-library',type=Path);p.add_argument('--numerics-library',type=Path);p.add_argument('--dll-dir',type=Path,action='append',default=[])
    p.add_argument('--mandatory-library',type=Path)
    p.add_argument('--minimum-seed-successes',type=int,choices=[2,3],default=3)
    p.add_argument('--parallel-circle-batches',action='store_true')
    p.add_argument('--parallel-ellipse-batches',action='store_true')
    p.add_argument('--search-budget',choices=['baseline','tiered','bounded'],default='baseline')
    p.add_argument('--limited-seed-quorum',type=int,choices=[1,2,3],default=3)
    p.add_argument('--circle-profile',choices=list(SAMPLING_PROFILES),default='baseline')
    p.add_argument('--outer-policy',choices=OUTER_POLICIES,default='baseline')
    p.add_argument('--yolo-fallback',action='store_true')
    p.add_argument('--export-manual-cases',action='store_true')
    p.add_argument('--skip-control',action='store_true',help='Run only chronological inference, without extra per-frame control calls')
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False)
    scale_path=Path(__file__).resolve().parents[1]/'docs/data/cam2-trough-coverage-20261119/scale-model.provisional.json';scale=read(scale_path)
    coverage_path=a.base/'cam2-endpoint-reviewed-20261119/coverage-model-18.json';coverage=read(coverage_path)
    reviewed=a.base/'cam2-paired-calibration-20261120/reviewed';envelope=read(reviewed/'automatic-audit/detector.frozen-before-evaluation.json');mapping=read(reviewed/'manual-mapping/model.frozen-before-evaluation.json')
    camera_path=Path(__file__).resolve().parents[1]/'configs/cam2-bearing-brown4-candidate-20261119.json';geometry=PairGeometry(read(camera_path))
    if geometry.fingerprint!=mapping['camera_model_fingerprint']:raise ValueError('Mapping/camera mismatch')
    circle=NativeTrackingCircle(a.circle_library,a.dll_dir,sampling_profile=None if a.circle_profile in ('baseline','fixed32','local1') else SAMPLING_PROFILES[a.circle_profile],coordinate_sampling='fixed32' if a.circle_profile=='fixed32' else 'float') if a.circle_library else None
    if a.search_budget!='baseline' and circle is None:raise ValueError('Budget experiment requires an explicit native backend')
    if a.outer_policy!='baseline' and a.search_budget!='baseline':raise ValueError('Do not combine scheduling and search-budget experiments')
    if a.parallel_circle_batches:
        if circle is None:raise ValueError('Parallel batches require an explicit native backend')
        circle=ParallelCircleBatches(circle,parallel_ellipses=a.parallel_ellipse_batches)
    elif a.parallel_ellipse_batches:raise ValueError('Ellipse lanes require the shared CPU batch executor')
    numerics=NativeEllipseNumerics(a.numerics_library) if a.numerics_library else None
    mandatory=NativeMandatoryNumerics(a.mandatory_library) if a.mandatory_library else None
    reference_fitter=partial(robust_edge_batch,proposal_engine=mandatory.proposals) if mandatory else robust_edge_batch
    names=['replay_outer_first.py','outer_first_tracking.py','boundary_continuation.py','scale_guided_boundary.py','refine_support_circle.py','refine_support_ellipse.py','trough_strip_reference.py','trough_reference_batch.py','trough_width_reference.py','pseudo_boundary_detector.py','pseudo_boundary_continuation.py','paired_boundary_calibration.py','fit_pseudo_outer_mapping.py','tracking_cpu_native.py','ellipse_numerics_native.py','mandatory_numerics_native.py']
    names.append('parallel_circle_batches.py')
    names.append('budgeted_outer_search.py')
    hashes={n:sha(Path(__file__).parent/n) for n in names};(a.output/'sources').mkdir()
    for n in names:shutil.copy2(Path(__file__).parent/n,a.output/'sources'/n)
    manifest=dict(algorithm_sha256=hashes,input_sha256={str(p):sha(p) for p in [scale_path,coverage_path,camera_path,reviewed/'automatic-audit/detector.frozen-before-evaluation.json',reviewed/'manual-mapping/model.frozen-before-evaluation.json']},max_anchor_age_s=.2,fast_refreshes_outer_anchor=False,local_ellipse_enabled=False,local_seed_offsets_px=[[-1,0],[0,0],[1,0]],local_seed_center_spread_limit_px=2,pseudo_allowed_only_after_outer_failure=True,adopted=False)
    manifest['legacy_direct_recovery_before_pseudo']=a.outer_policy=='baseline'
    manifest['outer_policy']=a.outer_policy
    manifest['yolo_center_fallback']=a.yolo_fallback
    manifest['pseudo_before_full']=a.outer_policy in ('pseudo-first','pseudo-first-trusted','pseudo-local-first')
    manifest['early_pseudo_search_mode']='local' if a.outer_policy=='pseudo-local-first' else 'auto'
    manifest['reject_mapping_extrapolation']=a.outer_policy=='pseudo-first-trusted'
    manifest['full_search_after_outer_anchor']=a.outer_policy in ('baseline','pseudo-first','pseudo-first-trusted','pseudo-local-first')
    manifest['cold_start_full_until_first_anchor']=a.outer_policy=='local-pseudo'
    manifest['minimum_seed_successes']=a.minimum_seed_successes
    manifest['parallel_circle_batches']=a.parallel_circle_batches
    manifest['parallel_ellipse_batches']=a.parallel_ellipse_batches
    manifest['search_budget']=a.search_budget
    manifest['limited_seed_quorum']=a.limited_seed_quorum
    manifest['circle_profile']=a.circle_profile
    manifest['independent_control_executed']=not a.skip_control
    manifest['local_perturbations_enabled']=a.circle_profile!='local1'
    if a.circle_profile=='local1':manifest['local_seed_offsets_px']=[[0,0]];manifest['local_seed_center_spread_limit_px']=None
    manifest['expensive_cascades_enabled']=a.search_budget!='bounded' and a.outer_policy in ('baseline','pseudo-first','pseudo-first-trusted','pseudo-local-first')
    manifest['mandatory_library_sha256']=sha(a.mandatory_library) if mandatory else None
    (a.output/'frozen-before-run.json').write_text(json.dumps(manifest,indent=2)+'\n');summaries=[]
    for clip in a.clips:
        video=a.base/f'cam2-motion-batch-20261118-2110/clip_{clip}/source.mp4';upstream=a.base/(f'cam2-lock-continuity-20261119/clip5-final' if clip==5 else f'cam2-boundary-ridge-20261119/profile-frozen-clip{clip}')
        old=read(upstream/'observations.json');meta=read(upstream/'summary.json')
        if sha(video)!=meta['source_sha256']:raise ValueError('Video changed')
        out=a.output/f'clip{clip}';out.mkdir();full=(FullOuterSearch(scale,coverage,circle,numerics) if a.search_budget=='baseline' else BudgetedOuterSearch(scale,coverage,circle,numerics,a.search_budget,a.limited_seed_quorum));fallback=PseudoMappedFallback(envelope,mapping,geometry,numerics)
        control_full=FullOuterSearch(scale,coverage,circle,numerics)
        tracker=OuterFirstTracker(OuterLocalRefiner(scale,circle,numerics,width_numerics=mandatory,gate_policy=LocalGatePolicy(minimum_seed_successes=a.minimum_seed_successes),require_consensus=a.circle_profile!='local1'),full,None if a.search_budget=='bounded' else fallback,None if a.search_budget=='bounded' else full.recover,outer_policy=a.outer_policy,yolo_fallback=a.yolo_fallback);rows=[];cases=[]
        selected_manual=set()
        if a.export_manual_cases:
            # Labels select audit frames only; their coordinates never enter
            # the tracker, reference, initial state or inference payload.
            from benchmark_local_gates import labels
            selected_manual={i for c,i in labels(Path(__file__).resolve().parents[2],a.base) if c==clip}
        with av.open(str(video)) as source:
            for i,frame in enumerate(source.decode(video=0)):
                if (frame.pts,[frame.time_base.numerator,frame.time_base.denominator])!=(old[i]['pts'],old[i]['time_base']):raise ValueError('PTS mismatch')
                t=float(frame.pts*frame.time_base);image=frame.to_ndarray(format='bgr24');start=time.perf_counter();gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);converted=time.perf_counter()
                reference=detect_trough_strip(gray,edge_refiner=reference_fitter,column_sampler=mandatory.columns if mandatory else None);referenced=time.perf_counter();coarse=old[i]['chosen_coarse'];full.begin_frame(gray,reference)
                before=dict(outer=deepcopy(tracker.local.previous),pseudo=deepcopy(fallback.local.previous),was_pseudo=tracker.was_pseudo)
                row=tracker.step(gray,t,coarse,reference,full.coverage_provider);end=time.perf_counter()
                row.update(frame=i,pts=frame.pts,time_base=[frame.time_base.numerator,frame.time_base.denominator],time_s=t,chosen_coarse=coarse)
                row['times_ms'].update(gray_ms=(converted-start)*1000,reference_ms=(referenced-converted)*1000,cpu_total_ms=(end-start)*1000)
                # Separate control execution, never read by the staged policy.
                control_full.begin_frame(gray,reference);control_start=time.perf_counter()
                control,control_detail=((None,dict(reason='control_not_run')) if a.skip_control else control_full(gray,coarse,reference) if coarse and reference.get('valid') else (None,dict(reason='no_current_reference_or_coarse')))
                control_ms=(time.perf_counter()-control_start)*1000
                row.update(control_fit=control,control_reason=control_detail['reason'],control_search_ms=control_ms)
                rows.append(row)
                if i in selected_manual or not a.export_manual_cases and row['source'] in ['OUTER_LOCAL','OUTER_FULL','PSEUDO_MAPPED'] and sum(c['source']==row['source'] for c in cases)<4:
                    name=f'{row["source"]}-{i:04d}.png';cv2.imwrite(str(out/name),gray)
                    cases.append(dict(frame=i,time_s=t,source=row['source'],image=name,coarse=coarse,reference=reference,state_before=before,expected_center=row['center']))
                if i%200==0:print('outer first clip',clip,'frame',i,dict(Counter(r['source'] for r in rows)),flush=True)
        if len(rows)!=len(old):raise ValueError('Incomplete replay')
        manual=[]
        for label in read(reviewed/'manual-pairs.json')['records']:
            if label['clip']!=clip or not label['pair_available']:continue
            row=rows[label['frame']];control=row['control_fit']
            manual.append(dict(id=label['id'],frame=label['frame'],role=label['role'],source=row['source'],output_delta_px=float(np.linalg.norm(np.asarray(row['center'])-label['outer_ellipse']['center'])) if row['center'] is not None else None,control_delta_px=float(np.linalg.norm(np.asarray(control['center'])-label['outer_ellipse']['center'])) if control else None))
        direct=[r for r in rows if r['source'].startswith('OUTER_')];common=[r for r in direct if r['control_fit']]
        summary=dict(clip=clip,frames=len(rows),source_sha256=meta['source_sha256'],upstream_sha256=sha(upstream/'observations.json'),sources=dict(Counter(r['source'] for r in rows)),control_candidates=sum(r['control_fit'] is not None for r in rows),outer_candidates=len(direct),combined_candidates=sum(r['center'] is not None for r in rows),lost_control_frames=[r['frame'] for r in rows if r['control_fit'] and r['center'] is None],common_outer_control_delta_px=stats([float(np.linalg.norm(np.asarray(r['center'])-r['control_fit']['center'])) for r in common]),pseudo_calls=sum('pseudo' in r['attempts'] for r in rows),illegal_pseudo_calls_on_outer_success=[r['frame'] for r in direct if 'pseudo' in r['attempts']],longest_combined_gap=longest_false_run([r['center'] is not None for r in rows]),manual_checks=manual,timings={source:{k:stats([r['times_ms'][k] for r in rows if r['source']==source]) for k in ['step_ms','cpu_total_ms','reference_ms']} for source in sorted(set(r['source'] for r in rows))},control_search_ms=stats([r['control_search_ms'] for r in rows]),adopted=False,measurement_valid=False,angle_valid=False)
        for name,value in [('observations.json',rows),('summary.json',summary),('board-cases.json',cases)]: (out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        summaries.append(summary);print(json.dumps({k:summary[k] for k in ['clip','sources','control_candidates','outer_candidates','combined_candidates','lost_control_frames','common_outer_control_delta_px','pseudo_calls']}),flush=True)
    if hashes!={n:sha(Path(__file__).parent/n) for n in names}:raise ValueError('Source changed during replay')
    (a.output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    if hasattr(circle,'close'):circle.close()


if __name__=='__main__':main()
