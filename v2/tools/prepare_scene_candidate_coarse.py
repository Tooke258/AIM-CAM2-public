"""PC CUDA research: each current white-scene candidate gets its own 320 pass.

No largest-white-region identity assumption. Up to three passes, not a single
NPU-call optimization. Scene polygons are provisional and not metrology.
"""
import argparse,hashlib,json,os,shutil
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['video','weights','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False);os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings')
    import av,cv2,numpy as np,torch
    from ultralytics import YOLO
    from moving_white_trough import detect_moving_white_region
    from white_trough_region import inside_region
    from yolo_roi_input import make_tile,restore_box
    cv2.setNumThreads(1);torch.set_num_threads(4);model=YOLO(str(a.weights));model.model.end2end=False
    names=['prepare_scene_candidate_coarse.py','moving_white_trough.py','white_trough_region.py','yolo_roi_input.py'];src=a.output/'sources';src.mkdir()
    for n in names:shutil.copy2(Path(__file__).parent/n,src/n)
    manifest=dict(scope=__doc__,video_sha256=sha(a.video),weights_sha256=sha(a.weights),algorithm_sha256={n:sha(src/n) for n in names},max_scene_candidates=3,confidence=.2,iou=.7)
    (a.output/'frozen.json').write_text(json.dumps(manifest,indent=2)+'\n');frames=[];batch=[];refs=[]
    def flush():
        if not batch:return
        results=model.predict(batch,imgsz=320,conf=.2,iou=.7,max_det=300,device='0',rect=False,verbose=False)
        for result,(row,transform,scene,j) in zip(results,refs):
            for b,score in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                b=restore_box(b,transform);center=(b[:2]+b[2:])/2
                if inside_region(center,dict(scene,valid=True)):
                    row['candidates'].append(dict(box=b.tolist(),confidence=float(score),source_scene_index=j))
        batch.clear();refs.clear()
    with av.open(str(a.video)) as container:
        for i,f in enumerate(container.decode(video=0)):
            image=f.to_ndarray(format='bgr24');scene=detect_moving_white_region(image);scenes=scene['candidates'][:3]
            row=dict(frame=i,setting='scene_candidates320',time_s=float(f.pts*f.time_base),pts=f.pts,time_base=[f.time_base.numerator,f.time_base.denominator],candidates=[],scene_regions=scenes,inference_calls=len(scenes));frames.append(row)
            for j,s in enumerate(scenes):
                x0,y0,x1,y1=s['box'];tile,transform=make_tile(image,[x0,y0,x1-x0,y1-y0]);batch.append(tile);refs.append((row,transform,s,j))
                if len(batch)>=24:flush()
            if i%150==0:print('SCENE_CANDIDATES',i,flush=True)
        flush()
    out=dict(**manifest,video=str(a.video),weights=str(a.weights),image_size=[image.shape[1],image.shape[0]],settings=['scene_candidates320'],frames=frames,exposure_timestamps_available=False)
    (a.output/'coarse.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');assert all(sha(Path(__file__).parent/n)==h for n,h in manifest['algorithm_sha256'].items())
    print(json.dumps(dict(frames=len(frames),model_calls=sum(r['inference_calls'] for r in frames))),flush=True)

if __name__=='__main__':main()
