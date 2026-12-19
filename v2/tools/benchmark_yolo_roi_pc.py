"""PC CUDA batch-one ABBA timing with fresh detections and frozen pre-frame state.

Includes input ROI preparation, CUDA predict/NMS, restored-box association and
raw glint. Excludes file decoding, display, calibration and capture. The state
before each selected frame is replayed from its full-sequence audit. This is
sampled conditional latency, not live throughput or CAM2 NPU performance.
"""
import argparse,hashlib,json,os,platform,subprocess,time
from pathlib import Path
import av,cv2,numpy as np
from yolo_roi_input import make_tile,restore_box
from target_lock import TargetLock
from white_glint import GlintConfig,detect_white_glint
from glint_candidate_gate import disambiguate_glint

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v)))
def iou(a,b):
    x=np.maximum(a[:2],b[:2]);y=np.minimum(a[2:],b[2:]);area=float(np.maximum(y-x,0).prod())
    return area/max(1e-9,float((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1]))-area)
def gpu():
    r=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True)
    return dict(returncode=r.returncode,text=r.stdout.strip())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-root','baseline','candidate','weights','model','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False);os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings')
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1);torch.set_num_threads(4);model=YOLO(str(a.weights));model.model.end2end=False
    config=GlintConfig(**read(a.model)['detector_config']);audits={name:read(path/'observations.json') for name,path in [('baseline',a.baseline),('candidate',a.candidate)]}
    n=len(audits['baseline']);ids=sorted(set(np.linspace(0,n-1,12).round().astype(int).tolist()+[52,204,357,358,359,360,494,623,626,849,852]))
    states={}
    for name,rows in audits.items():
        t=TargetLock();states[name]={}
        for r in rows:
            if r['frame'] in ids:states[name][r['frame']]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in vars(t).items()}
            lock=t.step(r['time_s'],r['eligible_candidates'],geometry_known=r['scene_region']['valid']);assert lock==r['lock']
    inputs={}
    with av.open(str(a.source_root/'source.mp4')) as c:
        for i,f in enumerate(c.decode(video=0)):
            if i in ids:inputs[i]=f.to_ndarray(format='bgr24')
    snapshot=dict(scope=__doc__,source_sha256=sha(a.source_root/'source.mp4'),weights_sha256=sha(a.weights),detector_model_sha256=sha(a.model),ids=ids,
        input_array_sha256={str(i):hashlib.sha256(v.tobytes()).hexdigest() for i,v in inputs.items()},new_manual_truth=0,
        gpu_initial=gpu(),environment=dict(python=platform.python_version(),torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,cuda_device=torch.cuda.get_device_name(0)),
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['benchmark_yolo_roi_pc.py','yolo_roi_input.py','target_lock.py','white_glint.py','glint_candidate_gate.py']})
    (a.output/'frozen.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    def infer(name,i):
        image=inputs[i];saved=audits[name][i];torch.cuda.synchronize();start=time.perf_counter_ns()
        rois=[(0,0,1920,1080),(0,200,1920,880)] if name=='baseline' else [(400,440,1300,260)]
        tiles=[make_tile(image,r) for r in rois];prepared=time.perf_counter_ns();candidates=[]
        for tile,transform in tiles:
            result=model.predict(tile,imgsz=320,conf=.2,iou=.7,max_det=300,device='0',rect=False,verbose=False)[0]
            for box,score in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                b=restore_box(box,transform);point=(b[:2]+b[2:])/2
                if float(score)>=.2 and np.isfinite(b).all() and np.all(b[2:]>b[:2]) and 0<=point[0]<1920 and 200<=point[1]<1080:candidates.append(dict(box=b.tolist(),center=point.tolist(),confidence=float(score)))
        torch.cuda.synchronize();network_done=time.perf_counter_ns();kept=[]
        for c in sorted(candidates,key=lambda c:-c['confidence']):
            if all(iou(np.asarray(c['box']),np.asarray(k['box']))<.5 for k in kept):kept.append(c)
        x0,y0,x1,y1=saved['scene_region']['box'];eligible=[c for c in kept if x0<=c['center'][0]<x1 and y0<=c['center'][1]<y1];probes=[]
        if name=='candidate':eligible,_,probes=disambiguate_glint(image,eligible,config)
        tracker=TargetLock()
        for k,v in states[name][i].items():setattr(tracker,k,np.asarray(v,float) if k in ('center','velocity') and v is not None else v)
        lock=tracker.step(saved['time_s'],eligible,geometry_known=True);chosen=None
        if lock['current_target_observed']:chosen=min(eligible,key=lambda c:float(np.linalg.norm(np.asarray(c['center'])-lock['coarse_center'])))
        cached=next((g for c,g in probes if c is chosen),None);glint=cached if cached is not None else detect_white_glint(image,chosen,config);end=time.perf_counter_ns()
        expected=saved['raw_glint_center'];raw=glint['center'];d=None if raw is None or expected is None else float(np.linalg.norm(np.asarray(raw)-expected))
        return dict(case=name,frame=i,network_calls=len(tiles),prepare_ms=(prepared-start)/1e6,yolo_ms=(network_done-prepared)/1e6,
            post_glint_ms=(end-network_done)/1e6,total_ms=(end-start)/1e6,raw_glint_center=raw,reason=glint['reason'],lock_reason=lock['reason'],
            audit_presence_match=(raw is None)==(expected is None),audit_glint_delta_px=d,measurement_valid=False,angle_valid=False)
    for _ in range(4):
        for name in ['baseline','candidate']:infer(name,ids[0])
    rows=[];phases=[]
    for phase,name in enumerate(['baseline','candidate','candidate','baseline']):
        phases.append(dict(phase=phase,case=name,before=gpu()))
        for i in ids:rows.append(dict(phase=phase,**infer(name,i)))
        phases[-1]['after']=gpu()
    result=dict(**snapshot,rows=rows,phases=phases,summary={name:{k:stats([r[k] for r in rows if r['case']==name]) for k in ['prepare_ms','yolo_ms','post_glint_ms','total_ms']} for name in audits},
        comparison_with_full_sequence=dict(presence_agreements=sum(r['audit_presence_match'] for r in rows),rows=len(rows),max_common_glint_delta_px=max([r['audit_glint_delta_px'] for r in rows if r['audit_glint_delta_px'] is not None],default=None)))
    (a.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(summary=result['summary'],agreement=result['comparison_with_full_sequence'],phases=phases)),flush=True)

if __name__=='__main__':main()
