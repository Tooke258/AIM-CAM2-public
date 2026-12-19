"""CAM2 saved-input body-light timing, conditional on frozen PC proposals.

Two real same-frame NPU passes (full320 + band320) include forward, decode and
per-tile NMS. Their results are workload only: identity uses saved PC proposals
and the pre-frame lock state. This is NOT end-to-end autonomous board tracking.
PNG/SDK load, capture, tile preparation, conversion, mapping, display and queues
are outside timing. No calibrated ball center/angle or live FPS is claimed.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,json,platform,time,zlib
from pathlib import Path
import cv2,numpy as np
from white_glint import GlintConfig,detect_white_glint
from white_trough_region import detect_region,inside_region,macro_dark_roi
from target_lock import TargetLock

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(v):
    return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else None
def nms(objects):
    if not objects:return []
    boxes=[[o.x,o.y,o.w,o.h] for o in objects];scores=[o.score for o in objects]
    selected=np.asarray(cv2.dnn.NMSBoxes(boxes,scores,.2,.7)).ravel()
    return [objects[int(i)] for i in selected]
def restore(state):
    t=TargetLock()
    for k,v in state.items():setattr(t,k,np.asarray(v,float) if k in ('center','velocity') and v is not None else v)
    return t
def choose(image,region,s):
    eligible=[c for c in s['proposals'] if inside_region(c['center'],region)]
    lock=restore(s['lock_before']).step(s['time_s'],eligible,geometry_known=region.get('valid',False));chosen=None
    if lock['current_target_observed']:chosen=min(eligible,key=lambda c:float(np.linalg.norm(np.asarray(c['center'])-lock['coarse_center'])))
    if chosen is None and s['macro_diagnostic']:chosen=macro_dark_roi(image,region)
    return chosen
def source(c):return 'none' if c is None else 'diagnostic_macro_dark_roi' if c.get('setting')=='diagnostic_macro_dark_roi' else 'yolo'
def delta(a,b):return None if a is None or b is None else float(np.linalg.norm(np.asarray(a)-b))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['bundle','output','npu-model']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--repeats',type=int,default=5);a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists() or a.repeats<1:raise ValueError('Output must be new, repeats positive')
    root=a.bundle;fixture=read(root/'fixture.json');config=GlintConfig(**fixture['detector_config'])
    assert all(sha(root/n)==v for n,v in fixture['algorithm_sha256'].items())
    assert sha(a.npu_model)==fixture['npu_model_sha256']
    from maix import image
    from maixcam2_yolo_raw import RawYOLO26
    mud=root/'body-glint-npu.mud'
    mud.write_text('[basic]\ntype = axmodel\nmodel_npu = '+str(a.npu_model)+'\nmodel_vnpu = '+str(a.npu_model)+'\n\n[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\ninput_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
    detector=RawYOLO26(str(mud),integer_boxes=False);inputs=[]
    for s in fixture['samples']:
        for n,h in s['input_sha256'].items():assert sha(root/n)==h
        frame=cv2.imread(str(root/s['image']));assert list(frame.shape)==s['image_shape']
        patch=cv2.imread(str(root/s['patch'])) if s['patch'] else None
        tiles=[image.load(str(root/n),format=image.Format.FMT_RGB888) for n in s['tiles']]
        inputs.append((s,frame,patch,tiles))
    def infer(item):
        s,frame,patch,tiles=item;start=time.perf_counter_ns();signatures=[];counts=[];forward=[];decode=[]
        for tile in tiles:
            objects=nms(detector.detect(tile,conf_th=.2,iou_th=.7));forward.append(detector.last_forward_ms);decode.append(detector.last_decode_ms)
            signatures.append(zlib.crc32(np.asarray([[o.x,o.y,o.w,o.h,o.score] for o in objects],np.float32).tobytes()));counts.append(len(objects))
        nn_done=time.perf_counter_ns();region=fixture.get('fixed_scene_region') or detect_region(frame);scene_done=time.perf_counter_ns()
        chosen=choose(frame,region,s);assoc_done=time.perf_counter_ns()
        glint=detect_white_glint(frame,chosen,config);end=time.perf_counter_ns()
        return dict(id=s['id'],stratum=s['stratum'],source=source(chosen),raw_glint_center=glint['center'],reason=glint['reason'],
            region_box=region.get('box'),npu_signatures=signatures,npu_counts=counts,
            npu_forward_ms=sum(forward),npu_decode_ms=sum(decode),npu_two_pass_ms=(nn_done-start)/1e6,
            scene_ms=(scene_done-nn_done)/1e6,association_macro_ms=(assoc_done-scene_done)/1e6,glint_ms=(end-assoc_done)/1e6,
            conditional_cpu_ms=(end-nn_done)/1e6,conditional_serial_ms=(end-start)/1e6,
            pc_source_match=source(chosen)==s['expected_source'],pc_region_match=region.get('box')==s['expected_region'].get('box'),
            pc_glint_presence_match=(glint['center'] is None)==(s['expected_glint'] is None),pc_glint_delta_px=delta(glint['center'],s['expected_glint']),
            measurement_valid=False,angle_valid=False,prediction_used=False)
    for _ in range(8):infer(inputs[0])
    rows=[]
    for repeat in range(a.repeats):
        for item in inputs:rows.append(dict(repeat=repeat,**infer(item)))
    # Separate ROI-only pass and fixed-region conditional CPU pass. Both keep
    # the exact saved same-frame support; no repeated detector call is hidden.
    roi_rows=[];fixed_rows=[]
    for repeat in range(a.repeats):
        for s,frame,patch,tiles in inputs:
            if patch is not None:
                start=time.perf_counter_ns();g=detect_white_glint(patch,dict(box=s['box_local']),config);end=time.perf_counter_ns()
                raw=(np.asarray(g['center'])+s['origin']).tolist() if g['center'] is not None else None
                roi_rows.append(dict(id=s['id'],stratum=s['stratum'],repeat=repeat,ms=(end-start)/1e6,raw_glint_center=raw,pc_delta_px=delta(raw,s['expected_glint']),presence_match=(raw is None)==(s['expected_glint'] is None)))
            start=time.perf_counter_ns();chosen=choose(frame,s['expected_region'],s);assoc=time.perf_counter_ns();g=detect_white_glint(frame,chosen,config);end=time.perf_counter_ns()
            fixed_rows.append(dict(id=s['id'],stratum=s['stratum'],repeat=repeat,association_macro_ms=(assoc-start)/1e6,glint_ms=(end-assoc)/1e6,ms=(end-start)/1e6,source=source(chosen),raw_glint_center=g['center']))
    keys=['source','raw_glint_center','reason','region_box','npu_signatures','npu_counts']
    stable=all(all(rows[i][k]==rows[i+j*len(inputs)][k] for k in keys) for i in range(len(inputs)) for j in range(1,a.repeats))
    metrics=['npu_forward_ms','npu_decode_ms','npu_two_pass_ms','scene_ms','association_macro_ms','glint_ms','conditional_cpu_ms','conditional_serial_ms']
    result=dict(scope=__doc__,region_policy='fixed_scene_setup' if fixture.get('fixed_scene_region') else 'per_frame_white_scan',samples=len(inputs),repeats=a.repeats,rows=rows,roi_rows=roi_rows,fixed_region_rows=fixed_rows,
        fixture_sha256=sha(root/'fixture.json'),npu_model_sha256=fixture['npu_model_sha256'],repeats_identical=stable,
        agreement=dict(source=all(r['pc_source_match'] for r in rows),region=all(r['pc_region_match'] for r in rows),glint_presence=all(r['pc_glint_presence_match'] for r in rows),max_glint_delta_px=max([r['pc_glint_delta_px'] for r in rows if r['pc_glint_delta_px'] is not None],default=None)),
        strata={s:dict(samples=sum(v['stratum']==s for v in fixture['samples']),pipeline={k:stats([r[k] for r in rows if r['stratum']==s]) for k in metrics},roi_only_ms=stats([r['ms'] for r in roi_rows if r['stratum']==s]),fixed_region_cpu_ms=stats([r['ms'] for r in fixed_rows if r['stratum']==s])) for s in sorted(set(v['stratum'] for v in fixture['samples']))},
        environment=dict(platform=platform.platform(),python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,cv2_threads=cv2.getNumThreads(),cpu_affinity=sorted(os.sched_getaffinity(0))),algorithm_sha256=fixture['algorithm_sha256'])
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(strata=result['strata'],agreement=result['agreement'],stable=stable)),flush=True)

if __name__=='__main__':main()
