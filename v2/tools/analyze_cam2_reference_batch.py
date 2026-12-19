"""New NV21 batch: frozen YOLO-many / scale-guided boundary and endcap diagnostics.

No training, scale-table updates or physical qualification. Reuse of a previous
session's provisional envelope is explicitly an unvalidated transfer experiment.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np
from track_video_bearing import proposals
from scale_guided_boundary import refine_scale_guided
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends,image_strip_coordinate
from replay_trough_ends import draw_reference


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['capture','weights','scale-model','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'yolo-settings')
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1);torch.set_num_threads(4)
    meta=json.loads((a.capture/'capture.json').read_text());session=json.loads((a.capture/'session.json').read_text())
    if not meta['completed'] or meta['camera_format']!='nv21':raise ValueError('Need completed NV21 capture')
    w,h=meta['delivered_size'];files=sorted(a.capture.glob('frame_*.nv21'))
    if [w,h]!=[1920,1080] or len(files)!=meta['recorded']:raise ValueError('This diagnostic uses frozen 1080p scene windows')
    scale=json.loads(a.scale_model.read_text());model=YOLO(str(a.weights));model.model.end2end=False
    rows=[];tiles=[]
    for index,path in enumerate(files):
        raw=np.frombuffer(path.read_bytes(),np.uint8)
        if raw.size!=w*h*3//2:raise ValueError('Unexpected NV21 size')
        image=cv2.cvtColor(raw.reshape(h*3//2,w),cv2.COLOR_YUV2BGR_NV21);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        inputs=[];maps=[]
        for setting,rect in [('full320',[0,0,w,h]),('band320',[350,420,1370,230])]:
            x,y,bw,bh=rect;factor=320/max(bw,bh);rw,rh=round(bw*factor),round(bh*factor);px,py=(320-rw)//2,(320-rh)//2
            padded=np.full((320,320,3),114,np.uint8);padded[py:py+rh,px:px+rw]=cv2.resize(image[y:y+bh,x:x+bw],(rw,rh))
            inputs.append(padded);maps.append((setting,rect,factor,px,py))
        detections=model.predict(inputs,imgsz=320,conf=.2,iou=.7,max_det=300,device='0',rect=False,verbose=False)
        coarse=[]
        for result,(setting,rect,factor,px,py) in zip(detections,maps):
            cs=[]
            for box,confidence in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                box=box.astype(float);box[[0,2]]=(box[[0,2]]-px)/factor+rect[0];box[[1,3]]=(box[[1,3]]-py)/factor+rect[1]
                cs.append(dict(box=box.tolist(),confidence=float(confidence)))
            coarse.append(dict(setting=setting,candidates=cs))
        candidates=proposals(coarse,[350,420,1370,230]);start=time.perf_counter()
        strip=detect_trough_strip(gray);ends=detect_trough_ends(gray,strip);fit=None;debug=dict(reason='no_unique_coarse_candidate')
        if len(candidates)==1:fit,debug=refine_scale_guided(gray,candidates[0]['center'],strip,scale)
        elapsed=(time.perf_counter()-start)*1000
        chart=image_strip_coordinate(strip,ends,fit['center']) if fit else dict(valid=False,reason='no_supported_center',metric_valid=False)
        row=dict(frame=path.name,raw_sha256=sha(path),coarse=coarse,eligible_candidates=candidates,reference=strip,
            end_reference=ends,fit=fit,diagnostic=debug,image_coordinate=chart,reference_end_and_fine_ms=elapsed,
            metric_valid=False,center_projection_qualified=False)
        rows.append(row);marked=draw_reference(image,strip,ends)
        if fit:
            e=fit['ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,190,255),2,cv2.LINE_AA)
            cv2.drawMarker(marked,tuple(map(round,fit['center'])),(0,190,255),cv2.MARKER_CROSS,16,2)
        cv2.imwrite(str(a.output/f'overlay-{index:04d}.jpg'),marked)
        tile=np.full((280,960,3),20,np.uint8);tile[0:280]=cv2.resize(marked[330:750,300:1740],(960,280))
        cv2.putText(tile,f'{index}: '+debug['reason'],(5,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,100,255),1,cv2.LINE_AA);tiles.append(tile)
    cv2.imwrite(str(a.output/'contact.jpg'),np.vstack(tiles))
    centers=np.asarray([r['fit']['center'] for r in rows if r['fit']],float)
    summary=dict(frames=len(rows),single_coarse_frames=sum(len(r['eligible_candidates'])==1 for r in rows),
        side_reference_frames=sum(r['reference']['valid'] for r in rows),end_pair_candidate_frames=sum(r['end_reference']['valid'] for r in rows),
        fine_candidate_frames=len(centers),reasons=dict(Counter(r['diagnostic']['reason'] for r in rows)),
        end_reasons=dict(Counter(r['end_reference']['reason'] for r in rows)),
        candidate_center_peak_to_peak_px=np.ptp(centers,axis=0).tolist() if len(centers) else None,
        center_spread_not_absolute_accuracy=True,metric_valid=False,no_training_performed=True,provisional_scale_transfer_unvalidated=True,
        grayscale_domain='OpenCV BGR2GRAY after NV21-to-BGR conversion',
        weights_sha256=sha(a.weights),scale_model_sha256=sha(a.scale_model),capture_sha256=sha(a.capture/'capture.json'),
        session_sha256=sha(a.capture/'session.json'),frame_clock_id=session['frame_clock_id'],exposure_timestamp_valid=False,
        angle_source=session['pitch_source'],angle_measured=session['pitch_measured'],camera_capture=meta,
        timing_scope='Reference, endcap and fine CPU search only; not live end-to-end or measured FPS',
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['analyze_cam2_reference_batch.py','trough_strip_reference.py','trough_end_reference.py','scale_guided_boundary.py','refine_support_circle.py','refine_support_ellipse.py']})
    for name,data in [('observations.json',rows),('summary.json',summary)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
