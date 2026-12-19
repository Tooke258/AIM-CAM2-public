"""Same frozen outer-contour baseline after dual versus single-crop YOLO ROI.

Uses current associated coarse boxes, no glint, pseudo, fitted mapping, history
fill or detector-center replacement of a failed fine center. Circle-first,
ellipse fallback and original scale gates run in the existing native baseline.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,json,platform,shutil,time
from pathlib import Path
from collections import Counter
from functools import partial
import av,cv2,numpy as np
from tracking_cpu_native import NativeTrackingFrame
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from mandatory_numerics_native import NativeMandatoryNumerics

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else None
def longest_missing(rows):
    best=run=0
    for r in rows:run=0 if r['center'] is not None else run+1;best=max(best,run)
    return best
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-root','baseline-roi','candidate-roi','scale-model','library','mandatory-library','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(exist_ok=False)
    video=a.source_root/'source.mp4';meta=read(a.source_root/'media.json');assert sha(video)==meta['sha256']
    model=read(a.scale_model);native=NativeTrackingFrame(a.library,a.dll_dir);mandatory=NativeMandatoryNumerics(a.mandatory_library)
    fitter=partial(robust_edge_batch,proposal_engine=mandatory.proposals)
    inputs={name:read(folder/'observations.json') for name,folder in [('baseline',a.baseline_roi),('candidate',a.candidate_roi)]}
    for name,rows in inputs.items():
        assert len(rows)==meta['decoded_frames']
        folder=a.baseline_roi if name=='baseline' else a.candidate_roi;manifest=read(folder/'audit-frozen.json')
        assert manifest['source_sha256']==sha(video) and not manifest.get('glint_association_gate',False)
    names=['replay_yolo_roi_outline.py','tracking_cpu_native.py','trough_strip_reference.py','trough_reference_batch.py','trough_width_reference.py','mandatory_numerics_native.py']
    source_dir=a.output/'sources';source_dir.mkdir()
    for n in names:shutil.copy2(Path(__file__).parent/n,source_dir/n)
    frozen=dict(scope=__doc__,source_sha256=sha(video),input_roi_sha256={name:sha((a.baseline_roi if name=='baseline' else a.candidate_roi)/'observations.json') for name in inputs},
        scale_model_sha256=sha(a.scale_model),library_sha256=sha(a.library),mandatory_library_sha256=sha(a.mandatory_library),
        algorithm_sha256={n:sha(source_dir/n) for n in names},native_opencv=native.opencv_version,python_opencv=cv2.__version__,
        radius_range=[32,62],adaptive_radius=False,seed_policy='coarse',gradient_policy='absolute',history_used=False,pseudo_used=False,glint_used=False,
        timing_scope='CPU current-gray conversion + shared trough reference + per-case contour baseline; cached ROI association; excludes YOLO/capture/encoding/display',new_manual_references=0,measurement_valid=False)
    (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2)+'\n');shutil.copy2(a.scale_model,a.output/'scale-model.frozen.json')
    results={name:[] for name in inputs}
    with av.open(str(video)) as c:
        for i,f in enumerate(c.decode(video=0)):
            raw=f.to_ndarray(format='bgr24');begin=time.perf_counter_ns();gray=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY);gray_done=time.perf_counter_ns()
            reference=detect_trough_strip(gray,edge_refiner=fitter,column_sampler=mandatory.columns);ref_done=time.perf_counter_ns()
            # Alternate only the independent per-frame benchmark order, without
            # changing either case's chronological input/state (no state here).
            for name in (['baseline','candidate'] if i%2==0 else ['candidate','baseline']):
                old=inputs[name][i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(old['pts'],old['time_base'])
                coarse=old['chosen_coarse'];start=time.perf_counter_ns();fit=None
                if coarse is None:detail=dict(reason='no_current_associated_roi')
                elif not reference.get('valid'):detail=dict(reason='no_current_trough_scale_reference')
                else:fit,detail=native(gray,coarse['center'],reference,model,circle_gradient='absolute',seed_policy='coarse')
                end=time.perf_counter_ns();state='OUTER_'+fit['geometry_family'].upper() if fit else 'COARSE_ONLY' if coarse else 'NO_ROI'
                results[name].append(dict(frame=i,pts=f.pts,time_base=[f.time_base.numerator,f.time_base.denominator],time_s=float(f.pts*f.time_base),
                    source=state,center=fit['center'] if fit else None,ellipse=fit['ellipse'] if fit else None,fit=fit,reason=detail['reason'],diagnostic=detail,
                    chosen_coarse=coarse,coarse_center=coarse['center'] if coarse else None,coarse_lock=old['lock'],eligible_candidates=old['eligible_candidates'],reference=reference,
                    gray_ms=(gray_done-begin)/1e6,reference_ms=(ref_done-gray_done)/1e6,refinement_ms=(end-start)/1e6,cpu_total_ms=(ref_done-begin+end-start)/1e6,
                    measurement_valid=False,angle_valid=False,prediction_used=False))
            if i%200==0:print('OUTLINE',i,{name:dict(Counter(r['source'] for r in rows)) for name,rows in results.items()},flush=True)
    summaries={}
    for name,rows in results.items():
        assert len(rows)==meta['decoded_frames'];folder=a.output/name;folder.mkdir()
        summary=dict(frames=len(rows),sources=dict(Counter(r['source'] for r in rows)),fine_candidates=sum(r['center'] is not None for r in rows),roi_frames=sum(r['chosen_coarse'] is not None for r in rows),
            reference_frames=sum(r['reference']['valid'] for r in rows),reasons=dict(Counter(r['reason'] for r in rows)),longest_fine_missing=longest_missing(rows),
            refinement_ms=stats([r['refinement_ms'] for r in rows]),conditional_refinement_ms=stats([r['refinement_ms'] for r in rows if r['chosen_coarse'] and r['reference']['valid']]),
            cpu_total_ms=stats([r['cpu_total_ms'] for r in rows]),new_center_error_available=False)
        (folder/'observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');(folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');summaries[name]=summary
    pairs=[(x,y) for x,y in zip(results['baseline'],results['candidate']) if x['center'] is not None and y['center'] is not None]
    deltas=[float(np.linalg.norm(np.asarray(x['center'])-y['center'])) for x,y in pairs]
    comparison=dict(common_fine_frames=len(pairs),common_center_delta_px=stats(deltas),gained_frames=[y['frame'] for x,y in zip(results['baseline'],results['candidate']) if x['center'] is None and y['center'] is not None],lost_frames=[x['frame'] for x,y in zip(results['baseline'],results['candidate']) if x['center'] is not None and y['center'] is None],
        largest_disagreements=sorted([dict(frame=x['frame'],delta_px=d,baseline=x['center'],candidate=y['center']) for (x,y),d in zip(pairs,deltas)],key=lambda r:-r['delta_px'])[:12])
    report=dict(**frozen,cases=summaries,comparison=comparison)
    (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');assert all(sha(Path(__file__).parent/n)==h for n,h in frozen['algorithm_sha256'].items());print(json.dumps(dict(cases=summaries,comparison=comparison)),flush=True)

if __name__=='__main__':main()
