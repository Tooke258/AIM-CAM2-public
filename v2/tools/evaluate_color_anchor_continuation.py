"""Development regression after fixed-anchor coverage failure; no new calibration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time
import av
import cv2
from color_anchor_reference import bgr_to_nv21_planes
from color_anchor_continuation import ColorAnchorContinuation
from evaluate_color_reference_batch import agreement,stats


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--output-name',default='adaptive-local-first');a=p.parse_args();cv2.setNumThreads(1)
    if Path(a.output_name).name!=a.output_name:raise ValueError('Invalid output name')
    out=a.batch/a.output_name;out.mkdir(exist_ok=False);model_path=a.batch/'model.frozen-before-evaluation.json';model=read(model_path)
    names=['color_anchor_reference.py','color_anchor_continuation.py','evaluate_color_anchor_continuation.py'];hashes={n:sha(Path(__file__).parent/n) for n in names};(out/'sources').mkdir()
    for n in names:shutil.copy2(Path(__file__).parent/n,out/'sources'/n)
    freeze=dict(scope=__doc__,model_sha256=sha(model_path),algorithm_sha256=hashes,clip5_role='development_regression_after_v1_failure',reacquire_roi='three x strips, width32, y330:750 from existing baseline ROI; no full width scan',no_thresholds_or_calibration_retrained=True)
    (out/'frozen-before-run.json').write_text(json.dumps(freeze,indent=2)+'\n');summaries=[]
    bundle=a.batch/'evaluation/board-samples';samples=read(bundle/'samples.json')
    for clip,variant in [(2,'clean'),(3,'clean'),(5,'clean'),(5,'dim'),(5,'stress')]:
        previous=read(a.batch/f'evaluation/clip{clip}-{variant}.json');labels=read(a.batch/f'clip{clip}/generation-labels.json');rows=[];detector=ColorAnchorContinuation(model)
        with av.open(str(a.batch/f'clip{clip}/{variant}-input.mp4')) as source:
            for i,frame in enumerate(source.decode(video=0)):
                y,vu=bgr_to_nv21_planes(frame.to_ndarray(format='bgr24'));before=deepcopy(detector.previous)
                start=time.perf_counter_ns();value=detector.infer_nv21(y,vu);ms=(time.perf_counter_ns()-start)/1e6
                row=dict(previous[i],color_nv21=value,nv21_ms=ms,nv21_agreement=agreement(value,labels[i]['render_reference']));rows.append(row)
                for s in samples:
                    if (s['clip'],s['variant'],s['frame'])==(clip,variant,i):s.update(adaptive_state_before=before,adaptive_expected_valid=value['valid'],adaptive_expected_reason=value['reason'],adaptive_expected_path=value['local_path'])
        values=[r['nv21_agreement'] for r in rows if r['nv21_agreement']]
        summary=dict(clip=clip,variant=variant,frames=len(rows),role=freeze['clip5_role'] if clip==5 else 'calibration_setup_replay',valid=sum(r['color_nv21']['valid'] for r in rows),paths=dict(Counter(r['color_nv21']['local_path'] for r in rows)),reasons=dict(Counter(r['color_nv21']['reason'] for r in rows)),timing_ms=stats([r['nv21_ms'] for r in rows]),successful_timing_ms=stats([r['nv21_ms'] for r in rows if r['color_nv21']['valid']]),local_timing_ms=stats([r['nv21_ms'] for r in rows if r['color_nv21']['local_path']=='local']),reacquire_timing_ms=stats([r['nv21_ms'] for r in rows if r['color_nv21']['local_path']=='reacquire']),synthetic_edge_mean_abs_px=stats([v['edge_mean_abs_px'] for v in values]),synthetic_edge_max_abs_px=stats([v['edge_max_abs_px'] for v in values]),synthetic_width_delta_px=stats([v['width_delta_px'] for v in values if v['width_delta_px'] is not None]),measurement_valid=False)
        (out/f'clip{clip}-{variant}.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');summaries.append(summary);print(json.dumps(summary),flush=True)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n');(bundle/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    if hashes!={n:sha(Path(__file__).parent/n) for n in names}:raise ValueError('Source changed')


if __name__=='__main__':main()
