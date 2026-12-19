"""Same-frame YOLO assistance on saved NV21 samples, no hardware or network.

Uses the FP32 split-head ONNX that was compiled into the deployed AX model.
NPU quantization/timing are not reproduced. Precomputed same-frame assistance
is an optimistic availability scenario, not a simulation of background timing.
"""
from pathlib import Path
import argparse,json,hashlib,math,time
from collections import Counter
import cv2,numpy as np
from rect_yolo26 import RectOrt
from yolo26_head_decode import decode_heads
from centerline_glint_prior import CenterlinePrior,CenterlineGlintDetector
from direct_white_glint import DirectGlintConfig,detect_white_plane
from glint_priority_tracker import GlintPriorityTracker,GlintPriorityConfig
from sweep_glint_photometry import LocalPhotometricHold
from sweep_glint_morphology import step_with_retry

EXPECTED_ONNX='7a730c5b9cd8a9dd1ff0e3e85ec36be5e5c697bc88247161b4a44172bbc2d3ca'
EXPECTED_AX='6e70ff71c043817bff9637823d4fb0e6ed57550bb0c719168fd2d594c442d2be'


def prepare_wide_rgb(raw):
    """Numpy transcription of aim_nv21_tile_wide's integer RGB interpolation."""
    if raw.shape!=(390,1920) or raw.dtype!=np.uint8:
        raise ValueError('This replay requires the fixed native1920x260 path')
    dy=np.arange(43,dtype=np.float64)
    fy=((dy+.5)*(260./43.)-.5).astype(np.float32)
    sy=fy.astype(np.int64);fy-=sy.astype(np.float32)
    b0=np.rint((np.float32(1)-fy)*np.float32(2048)).astype(np.int64)
    b1=np.rint(fy*np.float32(2048)).astype(np.int64)
    sx=np.arange(320,dtype=np.int64)*6+2
    def pixel(x,y):
        x=x[None,:];y=y[:,None]
        yy=np.maximum(raw[y,x].astype(np.int64)-16,0)*1220542
        v=raw[260+y//2,x&~1].astype(np.int64)-128
        u=raw[260+y//2,(x&~1)+1].astype(np.int64)-128
        return np.stack([np.clip((yy+1673527*v+(1<<19))>>20,0,255),
                         np.clip((yy-852492*v-409993*u+(1<<19))>>20,0,255),
                         np.clip((yy+2116026*u+(1<<19))>>20,0,255)],axis=2)
    a,b=pixel(sx,sy),pixel(sx+1,sy)
    c,d=pixel(sx,sy+1),pixel(sx+1,sy+1)
    rgb=np.full((320,320,3),114,np.uint8)
    rgb[138:181]=((((b0[:,None,None]*(a+b))>>10)+((b1[:,None,None]*(c+d))>>10)+2)>>2).astype(np.uint8)
    return rgb


def decode_proposals(heads):
    objects=decode_heads(heads,conf_th=.2)
    values=np.array([[o.x,o.y,o.w,o.h,o.score] for o in objects],float).reshape(-1,5)
    ids=np.asarray(cv2.dnn.NMSBoxes(values[:,:4].tolist(),values[:,4].tolist(),.2,.7)).ravel() if len(values) else []
    sx,sy=320/1920,43/260
    result=[]
    for i in ids:
        x,y,w,h,score=values[int(i)]
        result.append(dict(box=[x/sx,(y-138)/sy,(x+w)/sx,(y+h-138)/sy],confidence=float(score)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photometry-results',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    model_sha=hashlib.sha256(args.model.read_bytes()).hexdigest()
    if model_sha!=EXPECTED_ONNX:raise ValueError('Not the FP32 model matching deployed NPU source')
    source=json.loads(args.photometry_results.read_text(encoding='utf-8'))
    src=Path(source['source'])
    if out==src.resolve() or src.resolve() in out.parents:raise ValueError('Do not modify original capture')
    out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((src/'summary.json').read_text(encoding='utf-8'))
    if summary['config']['model_sha256']!=EXPECTED_AX:raise ValueError('Original capture used a different NPU model')
    meta=json.loads((src/'preview.json').read_text(encoding='utf-8'))
    if meta['raw_shape']!=[390,1920]:raise ValueError('Different source layout')
    samples=[json.loads(l) for l in (src/'preview-samples.jsonl').read_text(encoding='utf-8').splitlines()]
    obs={r['frame']:r for r in [json.loads(l) for l in (src/'observations.jsonl').read_text(encoding='utf-8').splitlines()]}
    raw=np.memmap(src/'preview.raw',np.uint8,mode='r',shape=(len(samples),390,1920))
    p=summary['config']['source']['centerline_prior']
    prior=CenterlinePrior(**{k:p[k] for k in ['coefficients','width','band_rows','half_width_px','fitted_columns','fit_residual_p95_px']})
    corridor=source['corridor'];net=RectOrt(args.model,320,320,threads=2)
    predictions=[];front_diffs=[]
    for i,(sample,image) in enumerate(zip(samples,raw)):
        rgb=prepare_wide_rgb(image)
        ref=np.full((320,320,3),114,np.uint8)
        bgr=cv2.cvtColor(image,cv2.COLOR_YUV2BGR_NV21)
        ref[138:181]=cv2.cvtColor(cv2.resize(bgr,(320,43)),cv2.COLOR_BGR2RGB)
        front_diffs.append(int(np.abs(rgb.astype(np.int16)-ref.astype(np.int16)).max()))
        begin=time.perf_counter_ns();heads=net.forward(rgb);proposals=decode_proposals(heads)
        elapsed=(time.perf_counter_ns()-begin)/1e6
        f=sample['frame']
        predictions.append(dict(frame=f,pts=obs[f]['pts'],candidates=proposals,pc_forward_decode_ms=elapsed))
        if i%30==0:print(f'YOLO {i+1}/{len(samples)}',flush=True)
    if max(front_diffs)!=0:
        raise AssertionError('Native-wide transcription does not match independent OpenCV inputs')
    variants=[('deployed9-no-yolo',9.,9.,False,False),('deployed9-sameframe-yolo',9.,9.,True,False),
              ('candidate7-4-no-yolo',7.,4.,False,False),('candidate7-4-sameframe-yolo',7.,4.,True,False),
              ('candidate7-4-morph',7.,4.,False,True),('candidate7-4-yolo-morph',7.,4.,True,True)]
    trackers={};adapters={};alternates={};records={}
    def detector(white,rect,config):
        x0,y0,x1,y1=rect
        return detect_white_plane(white[y0:y1,x0:x1],config,(x0,y0))
    def dilate_detector(white,rect,config):
        x0,y0,x1,y1=rect
        return detect_white_plane(cv2.dilate(white[y0:y1,x0:x1],np.ones((3,3),np.uint8)),config,(x0,y0))
    for name,acquire,hold,_,_ in variants:
        adapter=LocalPhotometricHold(CenterlineGlintDetector(prior,detector),corridor,hold)
        tracker=GlintPriorityTracker(corridor,DirectGlintConfig(maximum_area=256,minimum_mean_excess=acquire,batch_component_filter=True),
                                    GlintPriorityConfig(nominal_frame_interval_s=1/summary['config']['fps_requested']),detector=adapter)
        adapter.tracker=tracker;trackers[name]=tracker;adapters[name]=adapter
        alternates[name]=CenterlineGlintDetector(prior,dilate_detector);records[name]=[]
    for i,(sample,image,pred) in enumerate(zip(samples,raw,predictions)):
        white=cv2.cvtColor(image,cv2.COLOR_YUV2BGR_NV21).min(2)
        f,pts=sample['frame'],pred['pts']
        snapshot=lambda *args,pred=pred:dict(status='exact',result=pred)
        for name,_,_,yolo,morph in variants:
            adapters[name].read_ns=pts
            provider=snapshot if yolo else None
            if morph:r,_=step_with_retry(trackers[name],adapters[name],alternates[name],white,f,pts,async_yolo=provider)
            else:r=trackers[name].step(white,f,pts,async_yolo=provider)
            records[name].append({k:r[k] for k in ['frame','pts','raw_glint_center','stage','state','reason','selected','searches','async_yolo']})
    expected=source['temporal_frames']['acquire7-hold4']
    assert all(a['raw_glint_center']==b['raw_glint_center'] for a,b in zip(expected,records['candidate7-4-no-yolo']))
    comparison=[]
    for name,_,_,_,_ in variants:
        rows=records[name];ds=[]
        for r,ref in zip(rows,source['references']):
            if r['raw_glint_center'] is not None and ref['roi_center'] is not None:
                ds.append(math.dist(r['raw_glint_center'],ref['roi_center']))
        comparison.append(dict(name=name,selected=sum(r['raw_glint_center'] is not None for r in rows),
            missing=[r['frame'] for r in rows if r['raw_glint_center'] is None],stages=dict(Counter(r['stage'] for r in rows)),
            original77_compared=len(ds),original77_exact=sum(d<1e-6 for d in ds),original77_max_shift=max(ds,default=None),
            yolo_used=sum(bool(r['async_yolo']['used']) for r in rows)))
    eligible=[r for r in predictions if any(c['confidence']>=.35 for c in r['candidates'])]
    video_frames=[]
    for pred,seed in zip(predictions,source['frames']['w232-m6']):
        candidates=[c for c in pred['candidates'] if c['confidence']>=.35]
        video_frames.append(dict(frame=pred['frame'],qualified_boxes=len(candidates),
            any_box_contains_coarse_ball_reference=any(c['box'][0]<=seed['corridor_center'][0]<c['box'][2] and
                c['box'][1]<=seed['corridor_center'][1]<c['box'][3] for c in candidates)))
    recorded_branch=json.loads((src/'npu-branch.json').read_text(encoding='utf-8'))
    result=dict(source=str(src),source_sha256=source['source_sha256'],model=str(args.model.resolve()),onnx_sha256=model_sha,
        compiled_axmodel_sha256=EXPECTED_AX,backend='ONNX Runtime FP32 CPU; not AX INT8',
        sameframe_availability='optimistic same-frame cached result, NOT NPU scheduling simulation',
        preprocessing='numpy transcription of native wide NV21 four-tap integer conversion',
        opencv_reference_max_byte_difference=max(front_diffs),samples=len(samples),
        frame_lag_policy='original IDs and times preserved; previous saved sample ~0.21s is stale under 100ms rule, not used as a fake 1-frame cache',
        comparison=comparison,predictions=predictions,box_presence=video_frames,frames=records,original_npu_branch=recorded_branch,
        yolo_frames_with_box_over035=len(eligible),
        yolo_frames_with_box_containing_coarse_ball=sum(x['any_box_contains_coarse_ball_reference'] for x in video_frames))
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    small={k:v for k,v in result.items() if k not in ('frames','predictions','box_presence')}
    (out/'summary.json').write_text(json.dumps(small,indent=2),encoding='utf-8')
    print(json.dumps(small),flush=True)


if __name__=='__main__':main()
