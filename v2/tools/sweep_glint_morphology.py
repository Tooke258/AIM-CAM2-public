"""Compare morphology candidates on existing saved samples, entirely offline."""
from pathlib import Path
from dataclasses import replace
import argparse,json,math,hashlib,copy
import cv2,numpy as np
from centerline_glint_prior import CenterlinePrior,CenterlineGlintDetector
from direct_white_glint import DirectGlintConfig,detect_white_plane
from glint_priority_tracker import GlintPriorityConfig,GlintPriorityTracker
from sweep_glint_photometry import LocalPhotometricHold
from glint_morphology_experiment import detect_morphological_white


def step_with_retry(tracker,adapter,alternate,white,frame,pts,async_yolo=None):
    """Offline counterfactual retry; publish/update history for one result only."""
    keys=[k for k in tracker.__dict__ if k not in ('detector','coarse_filter')]
    def snapshot():return copy.deepcopy({k:getattr(tracker,k) for k in keys})
    before=snapshot()
    r=tracker.step(white,frame,pts,async_yolo=async_yolo)
    if r['raw_glint_center'] is not None:return r,False
    after=snapshot();tracker.__dict__.update(before)
    normal=adapter.detector;adapter.detector=alternate
    try:
        retry=tracker.step(white,frame,pts,async_yolo=async_yolo)
    except Exception:
        tracker.__dict__.update(after)
        raise
    finally:
        adapter.detector=normal
    if retry['raw_glint_center'] is not None:
        retry['stage']='MORPH_FALLBACK_'+retry['stage']
        return retry,True
    tracker.__dict__.update(after)
    return r,True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photometry-results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    original=json.loads(args.photometry_results.read_text(encoding='utf-8'))
    src=Path(original['source']);out=args.output.resolve()
    if src.resolve()==out or src.resolve() in out.parents:raise ValueError('Do not modify source capture')
    out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((src/'summary.json').read_text(encoding='utf-8'))
    samples=[json.loads(x) for x in (src/'preview-samples.jsonl').read_text(encoding='utf-8').splitlines()]
    obs={r['frame']:r for r in [json.loads(x) for x in (src/'observations.jsonl').read_text(encoding='utf-8').splitlines()]}
    meta=json.loads((src/'preview.json').read_text(encoding='utf-8'));shape=tuple(meta['raw_shape'])
    assert (src/'preview.raw').stat().st_size==len(samples)*math.prod(shape)
    raw=np.memmap(src/'preview.raw',np.uint8,mode='r',shape=(len(samples),*shape))
    p=summary['config']['source']['centerline_prior']
    prior=CenterlinePrior(**{k:p[k] for k in ['coefficients','width','band_rows','half_width_px','fitted_columns','fit_residual_p95_px']})
    corridor=original['corridor']
    variants=[('baseline',None,3,7.,4.),('image-dilate3','image-dilate',3,7.,4.),
              ('mask-dilate3-raw','dilate',3,7.,4.),('mask-close3-raw','close',3,7.,4.),
              ('mask-close5-raw','close',5,7.,4.),('mask-close3-hold3','close',3,7.,3.),
              ('mask-close3-acquire6','close',3,6.,4.),('raw-mean7-hold3',None,3,7.,3.),
              ('fallback-image-dilate3','fallback-image',3,7.,4.)]
    detectors={};trackers={};records={};fixed={};fallbacks={}
    for name,operation,size,acquire,hold in variants:
        def detector(white,rect,config,operation=operation,size=size):
            x0,y0,x1,y1=rect;crop=white[y0:y1,x0:x1]
            if operation=='image-dilate':
                return detect_white_plane(cv2.dilate(crop,np.ones((size,size),np.uint8)),config,(x0,y0))
            if operation is None or operation=='fallback-image':return detect_white_plane(crop,config,(x0,y0))
            return detect_morphological_white(crop,config,(x0,y0),operation=operation,kernel_size=size)
        gate=CenterlineGlintDetector(prior,detector)
        adaptive=LocalPhotometricHold(gate,corridor,hold)
        cfg=DirectGlintConfig(maximum_area=256,minimum_mean_excess=acquire,batch_component_filter=True)
        t=GlintPriorityTracker(corridor,cfg,GlintPriorityConfig(nominal_frame_interval_s=1/summary['config']['fps_requested']),detector=adaptive)
        adaptive.tracker=t;trackers[name]=t;detectors[name]=adaptive
        if operation=='fallback-image':
            def image_dilate(white,rect,config):
                x0,y0,x1,y1=rect
                return detect_white_plane(cv2.dilate(white[y0:y1,x0:x1],np.ones((3,3),np.uint8)),config,(x0,y0))
            fallbacks[name]=CenterlineGlintDetector(prior,image_dilate)
        records[name]=[];fixed[name]=[]
    for i,(sample,frame) in enumerate(zip(samples,raw)):
        white=cv2.cvtColor(frame,cv2.COLOR_YUV2BGR_NV21).min(2)
        f=sample['frame'];pts=obs[f]['pts']
        for name,_,_,_,_ in variants:
            detectors[name].read_ns=pts
            if name in fallbacks:
                r,attempted=step_with_retry(trackers[name],detectors[name],fallbacks[name],white,f,pts)
            else:
                r=trackers[name].step(white,f,pts)
            records[name].append({k:r[k] for k in ['frame','pts','raw_glint_center','state','stage','selected','searches','reason']})
            # A fixed-frame probe at the common mean4 hold threshold isolates
            # pixel/mask changes from divergent tracker history.
            fixed[name].append(detectors[name].detector(white,corridor,replace(trackers[name].detector_config,minimum_mean_excess=4.)))
        if i%30==0:print(f'samples {i+1}/{len(samples)}',flush=True)
    old=original['temporal_frames']['acquire7-hold4']
    for oldrow,newrow in zip(old,records['baseline']):
        assert oldrow['raw_glint_center']==newrow['raw_glint_center'],('baseline replay mismatch',oldrow,newrow)
    references=original['references'];report=[]
    for name,_,_,_,_ in variants:
        rows=records[name];shifts=[];changes=[];outside=[]
        for i,(row,ref) in enumerate(zip(rows,references)):
            c=row['raw_glint_center'];q=ref['roi_center']
            if c is not None and q is not None:
                d=math.dist(c,q);shifts.append(d)
                if d>1e-6:changes.append(dict(frame=row['frame'],shift_px=d))
            envelope=original['frames']['w232-m6'][i]['corridor_center']
            if c is not None and max(abs(c[0]-envelope[0]),abs(c[1]-envelope[1]))>40:outside.append(row['frame'])
        targets={str(f):next(r for r in rows if r['frame']==f)['raw_glint_center'] for f in [532,553,1083]}
        item=dict(name=name,selected=sum(r['raw_glint_center'] is not None for r in rows),
            missing_frames=[r['frame'] for r in rows if r['raw_glint_center'] is None],target_frames=targets,
            original_valid_compared=len(shifts),original_valid_exact=sum(d<1e-6 for d in shifts),
            original_valid_shift_median_px=float(np.median(shifts)),original_valid_shift_p95_px=float(np.percentile(shifts,95)),
            original_valid_shift_max_px=max(shifts),changed_original_valid=changes,
            selected_outside_reviewed_coarse_ball_envelope=outside,
            dropped_vs_baseline=[r['frame'] for r,b in zip(rows,records['baseline']) if r['raw_glint_center'] is None and b['raw_glint_center'] is not None],
            recovered_vs_baseline=[r['frame'] for r,b in zip(rows,records['baseline']) if r['raw_glint_center'] is not None and b['raw_glint_center'] is None])
        report.append(item)
    result=dict(source=original['source'],source_sha256=original['source_sha256'],samples=len(samples),
        caveat='Sparse saved images, not real-time or full-rate; altered centroids are not true-center errors; no independent negatives',
        variants=variants,summary=report,frames=records,fixed_mean4=fixed)
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
