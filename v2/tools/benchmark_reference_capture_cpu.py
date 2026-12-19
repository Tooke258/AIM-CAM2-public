"""CPU-only frozen-capture replay on PC/CAM2; cached coarse proposals, no camera/NPU."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import cv2
import numpy as np
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends
from scale_guided_boundary import refine_scale_guided


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['capture','pc-observations','scale-model','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output must not already exist')
    meta=json.loads((a.capture/'capture.json').read_text());w,h=meta['delivered_size']
    pc=json.loads(a.pc_observations.read_text());model=json.loads(a.scale_model.read_text());rows=[];cv2.setNumThreads(1)
    for expected in pc:
        name=expected['frame']
        if Path(name).name!=name:raise ValueError('Invalid frame name')
        data=(a.capture/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected['raw_sha256']:raise ValueError('Raw frame hash mismatch')
        raw=np.frombuffer(data,np.uint8).reshape(h*3//2,w)
        gray=cv2.cvtColor(cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21),cv2.COLOR_BGR2GRAY)
        start=time.perf_counter();strip=detect_trough_strip(gray);ends=detect_trough_ends(gray,strip)
        fit=None;diagnostic=dict(reason='no_unique_coarse_candidate');cs=expected['eligible_candidates']
        if len(cs)==1:fit,diagnostic=refine_scale_guided(gray,cs[0]['center'],strip,model)
        ms=(time.perf_counter()-start)*1000
        distance=float(np.linalg.norm(np.asarray(fit['center'])-expected['fit']['center'])) if fit and expected['fit'] else None
        rows.append(dict(frame=name,reason=diagnostic['reason'],center=fit['center'] if fit else None,
            pc_center_distance_px=distance,pc_same_accept_reject=bool(fit)==bool(expected['fit']),
            end_pair=ends['valid'],pc_same_end_accept_reject=ends['valid']==expected['end_reference']['valid'],processing_ms=ms,metric_valid=False))
        print(name,diagnostic['reason'],f'{ms:.1f} ms',flush=True)
    report=dict(platform=platform.platform(),python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,frames=rows,
        cpu_threads=1,cached_pc_coarse_only=True,camera_and_npu_used=False,live_fps_measured=False,
        timing_scope='CPU side/end/fine search; excludes decode, conversion, camera, transport and YOLO',
        processing_p50_ms=float(np.median([r['processing_ms'] for r in rows])),
        processing_p95_ms=float(np.quantile([r['processing_ms'] for r in rows],.95)),
        all_accept_reject_match_pc=all(r['pc_same_accept_reject'] for r in rows),
        all_end_accept_reject_match_pc=all(r['pc_same_end_accept_reject'] for r in rows),
        maximum_common_center_difference_px=max((r['pc_center_distance_px'] for r in rows if r['pc_center_distance_px'] is not None),default=None),
        metric_valid=False)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'}),flush=True)


if __name__=='__main__':main()
