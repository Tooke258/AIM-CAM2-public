"""Temporary CAM2 -> PC raw ROI benchmark server; no App/weights changes.

Saved mode isolates transfer from sensor latency. Live mode exports NV21 luma,
with camera.read return timestamps, software cropping, and no YOLO/fine search.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import threading
import time
import uuid
import zlib
import cv2
import numpy as np
from roi_stream_protocol import *


def serve_run(sock,request,session,bundle,allow_live):
    mode=request['mode'];fps=float(request['fps']);duration=float(request['duration_s']);rect=request['roi_xywh'];x,y,w,h=rect
    if mode not in ['saved','live'] or not 1<=fps<=120 or not .2<=duration<=60:raise ValueError('Invalid run settings')
    if len(rect)!=4 or not all(type(v) is int for v in rect) or min(x,y)<0 or min(w,h)<=0 or x+w>1920 or y+h>1080:raise ValueError('Invalid source ROI')
    if mode=='live' and not allow_live:raise ValueError('Live capture not enabled')
    if mode=='live' and request.get('live_worker')=='process':
        from roi_capture_process import serve_live_process
        return serve_live_process(sock,request,session)
    images=[];cam=None;source_meta={};slot=LatestFrame();stop=threading.Event();rows=[];produced=[];schedule_missed=0
    if mode=='saved':
        definition=json.loads((bundle/'benchmark.json').read_text())
        for sample in definition['samples']:
            path=bundle/sample['image'];image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape!=(1080,1920):raise ValueError('Expected saved 1080p images')
            images.append((sample['id'],image))
        source_meta=dict(input_manifest_sha256=hashlib.sha256((bundle/'benchmark.json').read_bytes()).hexdigest(),timestamp_reference='paced_saved_image_release',exposure_timestamp_valid=False,encoding='opencv_gray8')
    else:
        from maix import camera,image
        cam=camera.Camera(width=1920,height=1080,format=image.Format.FMT_YVU420SP,fps=round(fps))
        try:
            cam.skip_frames(15);cam.clear_buff()
            source_meta=dict(timestamp_reference='camera_read_return',exposure_timestamp_valid=False,encoding='nv21_y8',requested_fps=fps,camera_reported_fps=cam.fps(),exposure_us=cam.exposure(),gain=cam.gain(),exposure_mode=str(cam.exp_mode()),crop_implementation='software_from_full_1080p_nv21')
        except BaseException:
            cam.close();raise
    started=time.monotonic_ns()
    send_message(sock,STARTED,dict(session_id=session,mode=mode,roi_xywh=rect,source_size=[1920,1080],source_meta=source_meta,sndbuf=sock.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF),opencv=cv2.__version__,numpy=np.__version__))
    def produce():
        nonlocal schedule_missed
        try:
            start=time.monotonic_ns();end=start+int(duration*1e9);period=1e9/fps;index=0
            while not stop.is_set():
                if mode=='saved':
                    deadline=start+int(index*period)
                    if deadline>=end:break
                    remaining=(deadline-time.monotonic_ns())/1e9
                    if remaining>0:stop.wait(remaining)
                    if stop.is_set():break
                    now=time.monotonic_ns()
                    due=int((now-start)/period)
                    if due>index:schedule_missed+=due-index;index=due
                    if start+int(index*period)>=end:break
                    source_ns=now;source_id,gray=images[index%len(images)];read_ns=0
                else:
                    if time.monotonic_ns()>=end:break
                    before=time.monotonic_ns();frame=cam.read(block=True,block_ms=1000);source_ns=time.monotonic_ns();read_ns=source_ns-before
                    if frame is None:raise RuntimeError('Camera read timeout')
                    if [frame.width(),frame.height()]!=[1920,1080]:raise RuntimeError('Delivered image mode changed')
                    data=frame.to_bytes()
                    if len(data)!=1920*1080*3//2:raise RuntimeError('Unexpected packed NV21 buffer')
                    gray=np.frombuffer(data,np.uint8,count=1920*1080).reshape(1080,1920);source_id='live_read_'+str(index)
                payload=np.ascontiguousarray(gray[y:y+h,x:x+w]).tobytes();crc=zlib.crc32(payload);ready=time.monotonic_ns()
                meta=dict(session_id=session,frame_id=index,source_id=source_id,source_ns=source_ns,ready_ns=ready,roi_xywh=rect,width=w,height=h,source_size=[1920,1080],scale_xy=[1.,1.],encoding=source_meta['encoding'],crc32=crc,read_call_ns=read_ns)
                produced.append(dict(frame_id=index,source_ns=source_ns,ready_ns=ready,read_call_ns=read_ns,crc32=crc))
                slot.put((meta,payload));index+=1
        except BaseException as exc:slot.finish(f'{type(exc).__name__}: {exc}')
        finally:slot.finish(slot.error)
    thread=threading.Thread(target=produce,name='roi-producer',daemon=True);thread.start()
    try:
        while True:
            item=slot.take()
            if item is None:break
            meta,payload=item;meta['send_ns']=time.monotonic_ns();meta['slot_dropped_before']=slot.dropped
            send_message(sock,FRAME,meta,payload);after=time.monotonic_ns()
            rows.append(dict(frame_id=meta['frame_id'],send_ns=meta['send_ns'],send_done_ns=after))
    finally:
        stop.set();thread.join(timeout=3)
        if cam is not None:cam.close()
    report=dict(mode=mode,roi_xywh=rect,requested_fps=fps,duration_s=duration,session_id=session,source_meta=source_meta,producer_frames=len(produced),sent_frames=len(rows),application_slot_dropped=slot.dropped,schedule_missed=schedule_missed,started_ns=started,ended_ns=time.monotonic_ns(),producer_rows=produced,sender_rows=rows)
    send_message(sock,END,dict(session_id=session,report_encoding='json'),json.dumps(report,separators=(',',':'),allow_nan=False).encode('utf-8'));return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bind',default='10.6.100.1');p.add_argument('--port',type=int,default=18765)
    p.add_argument('--saved-bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-live',action='store_true');a=p.parse_args()
    if a.output.exists():p.error('Output exists')
    cv2.setNumThreads(1);session=uuid.uuid4().hex;runs=[]
    listener=socket.socket();listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);listener.bind((a.bind,a.port));listener.listen(1);listener.settimeout(180)
    print('ROI_STREAM_READY',a.bind,a.port,flush=True)
    try:
        sock,peer=listener.accept()
        with sock:
            tune_socket(sock);send_message(sock,HELLO,dict(session_id=session,platform=platform.platform(),python=platform.python_version(),protocol_version=VERSION,peer=peer,live_allowed=a.allow_live))
            while True:
                kind,meta,payload,received=recv_message(sock)
                if payload:raise ValueError('Unexpected control payload')
                if kind==SYNC:
                    t1=received['complete_ns'];send_message(sock,SYNC_REPLY,dict(t0=meta['t0'],t1=t1,t2=time.monotonic_ns()))
                elif kind==START:runs.append(serve_run(sock,meta,session,a.saved_bundle,a.allow_live))
                elif kind==CLOSE:break
                else:raise ValueError('Unexpected control message')
    except BaseException as exc:
        print(type(exc).__name__,str(exc),flush=True)
        raise
    finally:
        listener.close();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(session_id=session,runs=runs),indent=2)+'\n')


if __name__=='__main__':main()
