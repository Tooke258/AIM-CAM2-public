"""Same saved-image CPU benchmark on PC/CAM2, with optional board NPU replay.

Images and NPU inputs are preloaded. Coarse detections are cached for the CPU
phase. Stage percentiles must not be added to claim an end-to-end percentile.
No camera, display, physical exposure age or installed app is changed here.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
import cv2
import numpy as np
from paired_boundary_calibration import PairGeometry
from fit_pseudo_outer_mapping import predict_mapping
from pseudo_boundary_detector import detect_pseudo_boundary
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(values):
    v=np.asarray(values,float)
    return dict(n=len(v),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),p99_ms=float(np.quantile(v,.99)),max_ms=float(v.max()),mean_ms=float(v.mean())) if len(v) else dict(n=0)


def environment():
    def contents(path):
        try:return Path(path).read_text().strip()
        except OSError:return None
    return dict(platform=platform.platform(),machine=platform.machine(),python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,cpu_count=os.cpu_count(),opencv_threads=cv2.getNumThreads(),
        cpu0_freq_khz=contents('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),governor=contents('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),thermal_millicelsius=contents('/sys/class/thermal/thermal_zone0/temp'))


def infer_cpu(bgr,coarse,geometry,envelope,mapping,fast_reference=False,batch_rays=False):
    times={};begin=time.perf_counter_ns();gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);now=time.perf_counter_ns();times['gray_conversion']=(now-begin)/1e6
    reference=detect_trough_strip(gray,edge_refiner=robust_edge_batch if fast_reference else None);end=time.perf_counter_ns();times['independent_trough_reference']=(end-now)/1e6;now=end
    fit,detail=detect_pseudo_boundary(gray,coarse,reference,envelope);end=time.perf_counter_ns();times['pseudo_search']=(end-now)/1e6;now=end
    corrected=None;alpha=None
    if fit:
        feature=geometry.ellipse(fit['ellipse'],batch_rays=batch_rays);end=time.perf_counter_ns();times['ray_and_size_proxy']=(end-now)/1e6;now=end
        xy=predict_mapping(mapping,feature['normalized_xy']);end=time.perf_counter_ns();times['mapping_formula']=(end-now)/1e6;now=end
        alpha=math.atan2(float(xy[0]),1.);end=time.perf_counter_ns();times['angle_output']=(end-now)/1e6
        # Optional diagnostic projection is outside business-output compute time.
        started=time.perf_counter_ns();corrected=geometry.bearing.camera.project([*xy,1.]).tolist();times['diagnostic_pixel_projection']=(time.perf_counter_ns()-started)/1e6
    else:
        for name in ['ray_and_size_proxy','mapping_formula','angle_output','diagnostic_pixel_projection']:times[name]=0.
    times['cpu_output_total']=sum(times[k] for k in ['gray_conversion','independent_trough_reference','pseudo_search','ray_and_size_proxy','mapping_formula','angle_output'])
    return dict(pseudo_available=fit is not None,reason=detail['reason'],pseudo_center=fit['center'] if fit else None,mapped_center=corrected,alpha_x_rad=alpha,angle_valid=False,times_ms=times)


def run_npu(root,metadata,output_path,model_path,repeats):
    from maix import image
    from maixcam2_yolo_raw import RawYOLO26
    # The MUD explicitly owns copied outputs and enables the same cache policy
    # as the earlier stable one-to-many board replay. Existing weights read-only.
    expected='5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c'
    if not model_path.is_file():return dict(available=False,reason='compiled_board_model_not_found')
    if sha(model_path)!=expected:return dict(available=False,reason='compiled_board_model_hash_mismatch')
    mud=output_path.parent/'benchmark-yolo26.mud'
    mud.write_text('[basic]\ntype = axmodel\nmodel_npu = '+str(model_path)+'\nmodel_vnpu = '+str(model_path)+'\n\n[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\ninput_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
    begin=time.perf_counter_ns();detector=RawYOLO26(str(mud),integer_boxes=False);load_ms=(time.perf_counter_ns()-begin)/1e6
    inputs=[image.load(str(root/r['npu_tile']),format=image.Format.FMT_RGB888) for r in metadata['samples']]
    def infer(img):
        started=time.perf_counter_ns();objects=detector.detect(img,conf_th=.2,iou_th=.7);kept=[]
        for c in sorted(objects,key=lambda o:-o.score):
            duplicate=False
            for old in kept:
                iw=max(0,min(c.x+c.w,old.x+old.w)-max(c.x,old.x));ih=max(0,min(c.y+c.h,old.y+old.h)-max(c.y,old.y));area=iw*ih;union=c.w*c.h+old.w*old.h-area
                if union>0 and area/union>.7:duplicate=True;break
            if not duplicate:kept.append(c)
        return dict(total_ms=(time.perf_counter_ns()-started)/1e6,forward_ms=detector.last_forward_ms,decode_ms=detector.last_decode_ms,candidates=len(kept))
    for _ in range(12):infer(inputs[0])
    rows=[]
    for repeat in range(repeats):
        for source,img in zip(metadata['samples'],inputs):rows.append(dict(id=source['id'],repeat=repeat,**infer(img)))
    return dict(available=True,compiled_model_sha256=expected,model_load_ms=load_ms,warmup=12,rows=rows,
        total=stats([r['total_ms'] for r in rows]),forward=stats([r['forward_ms'] for r in rows]),decode=stats([r['decode_ms'] for r in rows]),
        scope='single preloaded host-letterboxed band320 input; raw decoder and NMS; excludes live capture, resizing, CPU geometry and display')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmup',type=int,default=1);p.add_argument('--npu-model',type=Path)
    p.add_argument('--fast-reference',action='store_true')
    p.add_argument('--batch-rays',action='store_true')
    a=p.parse_args()
    if a.repeats<1 or a.warmup<0:raise ValueError('Invalid repetitions')
    if a.output.exists():raise ValueError('Output already exists')
    cv2.setNumThreads(1);meta=read(a.bundle/'benchmark.json');geometry=PairGeometry(read(a.bundle/'camera.json'));envelope=read(a.bundle/'detector.json');mapping=read(a.bundle/'mapping.json')
    images=[]
    for s in meta['samples']:
        path=a.bundle/s['image']
        if sha(path)!=s['image_sha256']:raise ValueError('Benchmark image hash mismatch')
        images.append(cv2.imread(str(path)))
    sources={name:sha(a.bundle/name) for name in meta['sources']}
    if sources!=meta['sources']:raise ValueError('Benchmark source hashes mismatch')
    report=dict(environment_before=environment(),metadata_sha256=sha(a.bundle/'benchmark.json'),algorithm_sha256=sources,cpu_rows=[],reference_backend='batched_proposals' if a.fast_reference else 'baseline_polyfit_loop',
        scope='saved BGR images preloaded; cached coarse boxes; CPU grayscale/independent reference/pseudo/rays/mapping/alpha only; no live camera or NPU in CPU phase',warmup_passes=a.warmup,repeats=a.repeats,batch_rays=a.batch_rays)
    for _ in range(a.warmup):
        for s,img in zip(meta['samples'],images):infer_cpu(img,s['coarse'],geometry,envelope,mapping,a.fast_reference,a.batch_rays)
    for repeat in range(a.repeats):
        for s,img in zip(meta['samples'],images):
            row=infer_cpu(img,s['coarse'],geometry,envelope,mapping,a.fast_reference,a.batch_rays);report['cpu_rows'].append(dict(id=s['id'],repeat=repeat,**row))
        print('CPU pass',repeat+1,'/',a.repeats,flush=True)
    rows=report['cpu_rows'];report['cpu_stages']={k:stats([r['times_ms'][k] for r in rows]) for k in rows[0]['times_ms']}
    successes=[r for r in rows if r['pseudo_available']];report['successful_cpu_stages']={k:stats([r['times_ms'][k] for r in successes]) for k in rows[0]['times_ms']}
    report.update(pseudo_outputs=len(successes),total_cases=len(rows),reasons=dict(Counter(r['reason'] for r in rows)),environment_after_cpu=environment())
    if a.npu_model:
        report['npu']=run_npu(a.bundle,meta,a.output,a.npu_model,a.repeats)
    report['environment_after']=environment();a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(cpu_stages=report['cpu_stages'],successful_cpu_stages=report['successful_cpu_stages'],outputs=len(successes),cases=len(rows),npu_total=report.get('npu',{}).get('total'))),flush=True)


if __name__=='__main__':main()
