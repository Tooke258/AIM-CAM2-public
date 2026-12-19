"""Frozen local gray/color reference comparison; no new ball/YOLO inference.

Render references are used ONLY after detection to compute synthetic agreement.
Control and color video inputs have matching re-encode/PTS. Full-image RGB->NV21
conversion is preparation, excluded from ROI timing; local NV21 conversion is in.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import time
import av
import cv2
import numpy as np
from color_anchor_reference import LocalAnchorReference,bgr_to_nv21_planes,EDGES
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from mandatory_numerics_native import NativeMandatoryNumerics
from trough_width_reference import local_trough_width


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if len(v) else dict(n=0)
def timed(call):
    start=time.perf_counter_ns();value=call();return value,(time.perf_counter_ns()-start)/1e6
def agreement(reference,expected):
    if not reference.get('valid') or not expected.get('valid'):return None
    lo=max(reference['x_coverage'][0],expected['x_coverage'][0]);hi=min(reference['x_coverage'][1],expected['x_coverage'][1])
    if hi<=lo:return None
    xx=np.linspace(lo,hi,65);delta=np.array([np.polyval(reference[k]['coefficients'],xx)-np.polyval(expected[k]['coefficients'],xx) for k in EDGES])
    mid=.5*(np.polyval(expected['top']['coefficients'],xx)+np.polyval(expected['bottom']['coefficients'],xx));index=32;point=[xx[index],mid[index]]
    a=local_trough_width(reference,point);b=local_trough_width(expected,point)
    return dict(edge_mean_abs_px=float(np.mean(np.abs(delta))),edge_max_abs_px=float(np.max(np.abs(delta))),width_delta_px=abs(a-b) if a is not None and b is not None else None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--mandatory-library',type=Path,required=True);a=p.parse_args();cv2.setNumThreads(1)
    target=a.batch/'evaluation';target.mkdir(exist_ok=False);model_path=a.batch/'model.frozen-before-evaluation.json';model=read(model_path);detector=LocalAnchorReference(model)
    native=NativeMandatoryNumerics(a.mandatory_library);fitter=partial(robust_edge_batch,proposal_engine=native.proposals)
    names=['color_anchor_reference.py','evaluate_color_reference_batch.py','trough_strip_reference.py','trough_reference_batch.py','mandatory_numerics_native.py'];hashes={n:sha(Path(__file__).parent/n) for n in names}
    (target/'sources').mkdir()
    for n in names:shutil.copy2(Path(__file__).parent/n,target/'sources'/n)
    freeze=dict(scope=__doc__,model_sha256=sha(model_path),algorithm_sha256=hashes,evaluation_inference_reads_render_labels=False,calibration_clips=[2,3],evaluation_clip=5,all_flags_unqualified=True)
    (target/'frozen-before-run.json').write_text(json.dumps(freeze,indent=2)+'\n');all_summaries=[];controls={};samples=[]
    for clip in [2,3,5]:
        video=a.batch/f'clip{clip}/control-input.mp4';labels=read(a.batch/f'clip{clip}/generation-labels.json');rows=[]
        with av.open(str(video)) as source:
            for i,frame in enumerate(source.decode(video=0)):
                image=frame.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                full,full_ms=timed(lambda:detect_trough_strip(gray,edge_refiner=fitter,column_sampler=native.columns))
                local,local_ms=timed(lambda:detector.infer_gray(gray))
                rows.append(dict(frame=i,time_s=float(frame.pts*frame.time_base),full=full,gray_local=local,full_ms=full_ms,gray_local_ms=local_ms,gray_agreement=agreement(local,labels[i]['render_reference'])))
        if len(rows)!=len(labels):raise ValueError('Incomplete control decode')
        controls[clip]=rows;(target/f'clip{clip}-control.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for clip,variant in [(2,'clean'),(3,'clean'),(5,'clean'),(5,'dim'),(5,'stress')]:
        video=a.batch/f'clip{clip}/{variant}-input.mp4';labels=read(a.batch/f'clip{clip}/generation-labels.json');rows=[];reasons=Counter();control=controls[clip]
        with av.open(str(video)) as source:
            for i,frame in enumerate(source.decode(video=0)):
                image=frame.to_ndarray(format='bgr24');t=float(frame.pts*frame.time_base)
                if abs(t-control[i]['time_s'])>1e-5:raise ValueError('Control/color PTS mismatch')
                rgb,rgb_ms=timed(lambda:detector.infer_color(image))
                y,vu=bgr_to_nv21_planes(image)  # Simulated camera format; NOT timed.
                nv21,nv_ms=timed(lambda:detector.infer_nv21(y,vu));reasons[nv21['reason']]+=1
                row=dict(frame=i,time_s=t,color_rgb=rgb,color_nv21=nv21,rgb_ms=rgb_ms,nv21_ms=nv_ms,
                         rgb_agreement=agreement(rgb,labels[i]['render_reference']),nv21_agreement=agreement(nv21,labels[i]['render_reference']),
                         rgb_nv21_accept_same=rgb['valid']==nv21['valid'],full_control_valid=control[i]['full']['valid'],gray_local_valid=control[i]['gray_local']['valid'])
                rows.append(row)
                selected=(clip==2 and variant=='clean' and i in [0,104]) or (clip==3 and variant=='clean' and i in [51,83]) or (clip==5 and variant=='clean' and i in [110,651]) or (clip==5 and variant in ['dim','stress'] and i in [190,450,651])
                if selected:
                    name=f'C{clip}-{variant}-F{i:04d}';folder=target/'board-samples';folder.mkdir(exist_ok=True)
                    cv2.imwrite(str(folder/(name+'.png')),image);np.concatenate((y.ravel(),vu.ravel())).tofile(folder/(name+'.nv21'))
                    samples.append(dict(id=name,clip=clip,frame=i,variant=variant,image=name+'.png',nv21=name+'.nv21',expected_valid=nv21['valid'],expected_reason=nv21['reason'],expected_reference=nv21,expected_rgb_valid=rgb['valid']))
                if i%350==0:print('evaluated',clip,variant,i,flush=True)
        if len(rows)!=len(control):raise ValueError('Incomplete painted decode')
        matching=[r['nv21_agreement'] for r in rows if r['nv21_agreement'] is not None]
        summary=dict(clip=clip,variant=variant,role='calibration_setup_replay' if clip in [2,3] else 'held_out_clip_not_new_scene',frames=len(rows),paint_reference_valid=sum(l['render_reference']['valid'] for l in labels),
                     full_control_valid=sum(r['full']['valid'] for r in control),gray_local_valid=sum(r['gray_local']['valid'] for r in control),color_rgb_valid=sum(r['color_rgb']['valid'] for r in rows),color_nv21_valid=sum(r['color_nv21']['valid'] for r in rows),
                     rgb_nv21_accept_differences=sum(not r['rgb_nv21_accept_same'] for r in rows),nv21_reasons=dict(reasons),
                     timing_ms=dict(full_control=stats([r['full_ms'] for r in control]),gray_local=stats([r['gray_local_ms'] for r in control]),color_rgb=stats([r['rgb_ms'] for r in rows]),color_nv21=stats([r['nv21_ms'] for r in rows])),
                     synthetic_edge_mean_abs_px=stats([v['edge_mean_abs_px'] for v in matching]),synthetic_edge_max_abs_px=stats([v['edge_max_abs_px'] for v in matching]),synthetic_width_delta_px=stats([v['width_delta_px'] for v in matching if v['width_delta_px'] is not None]),
                     rejected_expected_missing=list(range(180,240)) if variant=='stress' else [],rejected_expected_ambiguous=list(range(420,480)) if variant=='stress' else [],measurement_valid=False,tracking_rate_measured=False,real_colored_marker_tested=False)
        (target/f'clip{clip}-{variant}.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');all_summaries.append(summary);print(json.dumps(summary),flush=True)
    folder=target/'board-samples';shutil.copy2(model_path,folder/'model.json')
    for name in ['color_anchor_reference.py','trough_strip_reference.py','trough_reference_batch.py','trough_width_reference.py','mandatory_numerics_native.py']:shutil.copy2(Path(__file__).parent/name,folder/name)
    (folder/'samples.json').write_text(json.dumps(samples,indent=2,allow_nan=False)+'\n')
    if hashes!={n:sha(Path(__file__).parent/n) for n in names}:raise ValueError('Source changed during evaluation')
    (target/'summary.json').write_text(json.dumps(all_summaries,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
