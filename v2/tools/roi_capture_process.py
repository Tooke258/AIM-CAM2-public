"""Isolate blocking MaixPy capture from network publishing; one shared ROI slot.

Only the child owns Camera. No unbounded multiprocessing queue or pickled image
stream. RawArray is copied under a short lock; overwritten waiting frames count
as drops. Sensor exposure timestamps and unique frames remain unverified.
"""
import multiprocessing as mp
import time
import zlib
import numpy as np
from roi_stream_protocol import STARTED,FRAME,END,send_message
import json
import socket


def _capture(request,shared,state,lock,wake,done,stop,control):
    cam=None;rows=[]
    try:
        from maix import camera,image
        fps=request['fps'];x,y,w,h=request['roi_xywh'];target=np.frombuffer(shared,np.uint8)
        cam=camera.Camera(width=1920,height=1080,format=image.Format.FMT_YVU420SP,fps=round(fps))
        cam.skip_frames(15);cam.clear_buff()
        meta=dict(timestamp_reference='camera_read_return',exposure_timestamp_valid=False,encoding='nv21_y8',requested_fps=fps,camera_reported_fps=cam.fps(),exposure_us=cam.exposure(),gain=cam.gain(),exposure_mode=str(cam.exp_mode()),crop_implementation='software_from_full_1080p_nv21',worker='isolated_process_shared_latest_roi')
        control.send(('started',meta));end=time.monotonic_ns()+int(request['duration_s']*1e9);index=0
        while not stop.is_set() and time.monotonic_ns()<end:
            before=time.monotonic_ns();frame=cam.read(block=True,block_ms=1000);source=time.monotonic_ns()
            if frame is None:raise RuntimeError('Camera read timeout')
            if [frame.width(),frame.height()]!=[1920,1080]:raise RuntimeError('Delivered mode changed')
            data=frame.to_bytes()
            if len(data)!=1920*1080*3//2:raise RuntimeError('Unexpected packed NV21 buffer')
            gray=np.frombuffer(data,np.uint8,count=1920*1080).reshape(1080,1920)
            payload=np.ascontiguousarray(gray[y:y+h,x:x+w]).tobytes();crc=zlib.crc32(payload)
            with lock:
                if state[0]>state[5]:state[6]+=1
                target[:]=np.frombuffer(payload,np.uint8)
                ready=time.monotonic_ns();state[0]=index;state[1]=source;state[2]=ready;state[3]=crc;state[4]=source-before;state[7]+=1
                wake.set()
            rows.append(dict(frame_id=index,source_ns=source,ready_ns=ready,read_call_ns=source-before,crc32=crc));index+=1
        cam.close();cam=None
        done.set();wake.set();control.send(('finished',dict(source_meta=meta,producer_rows=rows,application_slot_dropped=state[6])))
    except BaseException as exc:
        done.set();wake.set();control.send(('error',f'{type(exc).__name__}: {exc}'))
    finally:
        if cam is not None:cam.close()
        control.close()


def serve_live_process(sock,request,session):
    context=mp.get_context('spawn');x,y,w,h=request['roi_xywh'];shared=context.RawArray('B',w*h);state=context.RawArray('q',8);state[0]=state[5]=-1
    lock=context.Lock();wake=context.Event();done=context.Event();stop=context.Event();parent,child=context.Pipe(duplex=False)
    process=context.Process(target=_capture,args=(request,shared,state,lock,wake,done,stop,child),name='roi-camera',daemon=True)
    sent=[];started=time.monotonic_ns();process.start();child.close()
    try:
        if not parent.poll(7.):raise RuntimeError('Camera worker startup timeout')
        kind,meta=parent.recv()
        if kind!='started':raise RuntimeError(str(meta))
        send_message(sock,STARTED,dict(session_id=session,mode='live',roi_xywh=request['roi_xywh'],source_size=[1920,1080],source_meta=meta,sndbuf=sock.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF)))
        while True:
            wake.wait(.2);item=None
            with lock:
                if state[0]>state[5]:
                    payload=np.frombuffer(shared,np.uint8).tobytes();frame_id,source,ready,crc,read_ns=state[:5];state[5]=frame_id
                    item=(dict(session_id=session,frame_id=frame_id,source_id='live_read_'+str(frame_id),source_ns=source,ready_ns=ready,roi_xywh=request['roi_xywh'],width=w,height=h,source_size=[1920,1080],scale_xy=[1.,1.],encoding='nv21_y8',crc32=crc,read_call_ns=read_ns,slot_dropped_before=state[6]),payload)
                wake.clear()
            if item is None:
                if done.is_set():break
                if not process.is_alive():raise RuntimeError('Camera worker exited unexpectedly')
                continue
            meta,payload=item;meta['send_ns']=time.monotonic_ns();send_message(sock,FRAME,meta,payload)
            sent.append(dict(frame_id=meta['frame_id'],send_ns=meta['send_ns'],send_done_ns=time.monotonic_ns()))
        if not parent.poll(2.):raise RuntimeError('Missing capture report')
        kind,result=parent.recv()
        if kind!='finished':raise RuntimeError(str(result))
        report=dict(mode='live',roi_xywh=request['roi_xywh'],requested_fps=request['fps'],duration_s=request['duration_s'],session_id=session,source_meta=result['source_meta'],producer_frames=len(result['producer_rows']),sent_frames=len(sent),application_slot_dropped=result['application_slot_dropped'],schedule_missed=0,started_ns=started,ended_ns=time.monotonic_ns(),producer_rows=result['producer_rows'],sender_rows=sent)
        send_message(sock,END,dict(session_id=session,report_encoding='json'),json.dumps(report,separators=(',',':'),allow_nan=False).encode());return report
    finally:
        stop.set();process.join(3.)
        if process.is_alive():process.terminate();process.join(1.)
        parent.close()
