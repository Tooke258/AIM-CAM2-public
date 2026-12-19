"""PC receiver for paired CAM2 raw ROI throughput and clock-qualified age tests.

One-way estimates depend on clock calibration/asymmetry. Exact exposure latency,
sensor unique-frame rate, YOLO and localization performance are not measured.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import time
import numpy as np
from roi_stream_protocol import *


def distribution(values):
    values=np.asarray(values,float)
    return dict(n=len(values),mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.quantile(values,.95)),p99=float(np.quantile(values,.99)),max=float(np.max(values))) if len(values) else dict(n=0)


def calibrate(sock,count=24):
    samples=[]
    for _ in range(count):
        t0=time.monotonic_ns();send_message(sock,SYNC,dict(t0=t0));kind,meta,payload,received=recv_message(sock)
        if kind!=SYNC_REPLY or meta['t0']!=t0 or payload:raise ValueError('Wrong synchronization reply')
        samples.append(dict(t0=t0,t1=meta['t1'],t2=meta['t2'],t3=received['complete_ns'],**sync_estimate(t0,meta['t1'],meta['t2'],received['complete_ns'])))
    best=min(samples,key=lambda s:s['network_rtt_ns'])
    return dict(best=best,samples=samples)


def summarize(rows,sender,before,after,wall_ms):
    # Conservative envelope of best samples before/after; not a hard bound under
    # arbitrary clock drift. Report estimates and calibration envelope separately.
    low=min(before['best']['offset_low_ns'],after['best']['offset_low_ns']);high=max(before['best']['offset_high_ns'],after['best']['offset_high_ns']);offset=(low+high)/2
    half=(high-low)/2/1e6
    def age(row,key):return (row['received_complete_ns']+offset-row[key])/1e6
    for row in rows:
        row['transport_estimate_ms']=age(row,'send_ns');row['source_age_estimate_ms']=age(row,'source_ns')
    ids=[r['frame_id'] for r in rows];source_times=[r['source_ns'] for r in rows];received=[r['received_complete_ns'] for r in rows]
    if len(rows)<2:raise ValueError('Insufficient frames')
    interval=lambda seq:np.diff(np.asarray(seq,dtype=np.int64))/1e6
    source_intervals=interval(source_times);receive_intervals=interval(received)
    summary=dict(received_frames=len(rows),producer_frames=sender['producer_frames'],sent_frames=sender['sent_frames'],application_slot_dropped=sender['application_slot_dropped'],schedule_missed=sender['schedule_missed'],received_id_gaps=sum(b-a-1 for a,b in zip(ids,ids[1:])),payload_bytes=sum(r['payload_bytes'] for r in rows),wire_bytes=sum(r['wire_bytes'] for r in rows),wall_ms=wall_ms,source_rate_hz=(len(rows)-1)*1e9/(source_times[-1]-source_times[0]),receive_rate_hz=(len(rows)-1)*1e9/(received[-1]-received[0]),payload_MB_s=sum(r['payload_bytes'] for r in rows[1:])/((received[-1]-received[0])/1e9)/1e6,source_interval_ms=distribution(source_intervals),receive_interval_ms=distribution(receive_intervals),prepare_ms=distribution([(r['ready_ns']-r['source_ns'])/1e6 for r in rows]),application_wait_ms=distribution([(r['send_ns']-r['ready_ns'])/1e6 for r in rows]),sender_sendall_ms=distribution([(r['send_done_ns']-r['send_ns'])/1e6 for r in sender['sender_rows']]),transport_estimate_ms=distribution([r['transport_estimate_ms'] for r in rows]),source_age_estimate_ms=distribution([r['source_age_estimate_ms'] for r in rows]),calibration_envelope_halfwidth_ms=half,offset_before_after_change_ms=(after['best']['offset_mid_ns']-before['best']['offset_mid_ns'])/1e6,minimum_sync_network_rtt_before_ms=before['best']['network_rtt_ns']/1e6,minimum_sync_network_rtt_after_ms=after['best']['network_rtt_ns']/1e6,crc_all_valid=True,exposure_latency_measured=False,unique_sensor_frame_rate_proven=False)
    summary['source_age_first_quarter_p50_ms']=float(np.median([r['source_age_estimate_ms'] for r in rows[:max(1,len(rows)//4)]]))
    summary['source_age_last_quarter_p50_ms']=float(np.median([r['source_age_estimate_ms'] for r in rows[-max(1,len(rows)//4):]]))
    summary['transmitted_source_sample_rate_hz']=summary.pop('source_rate_hz')
    producer_times=[r['source_ns'] for r in sender['producer_rows']]
    summary['producer_rate_hz']=(len(producer_times)-1)*1e9/(producer_times[-1]-producer_times[0]) if len(producer_times)>1 else None
    summary['producer_interval_ms']=distribution(interval(producer_times))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--host',default='10.6.100.1');p.add_argument('--port',type=int,default=18765)
    p.add_argument('--mode',choices=['saved','live'],default='saved');p.add_argument('--fps',type=float,default=60);p.add_argument('--duration',type=float,default=10)
    p.add_argument('--live-worker',choices=['thread','process'],default='thread')
    p.add_argument('--roi',type=int,nargs=4,action='append',required=True,metavar=('X','Y','W','H'));p.add_argument('--output',type=Path,required=True);p.add_argument('--save-first-payload',action='store_true');a=p.parse_args()
    if a.output.exists():p.error('Output already exists')
    a.output.mkdir(parents=True);runs=[];hello={};error=None;rows=[];request=None
    try:
        with socket.create_connection((a.host,a.port),timeout=8.) as sock:
            tune_socket(sock);kind,hello,payload,_=recv_message(sock)
            if kind!=HELLO or payload:raise ValueError('Missing handshake')
            for run_id,roi in enumerate(a.roi):
                before=calibrate(sock);request=dict(mode=a.mode,fps=a.fps,duration_s=a.duration,roi_xywh=roi,live_worker=a.live_worker)
                send_message(sock,START,request);kind,start,payload,_=recv_message(sock)
                if kind!=STARTED or payload:raise ValueError('Run did not start')
                rows=[];last_id=-1;begin=time.monotonic_ns();first_sha=None
                while True:
                    kind,meta,payload,received=recv_message(sock)
                    if kind==END:
                        if meta.get('session_id')!=hello['session_id'] or meta.get('report_encoding')!='json':raise ValueError('Wrong end report')
                        sender=json.loads(payload);break
                    if kind!=FRAME:raise ValueError('Unexpected frame message')
                    validate_frame(meta,payload,last_id,hello['session_id']);last_id=meta['frame_id']
                    if meta['roi_xywh']!=roi:raise ValueError('Requested ROI changed')
                    if not rows:
                        first_sha=hashlib.sha256(payload).hexdigest()
                        if a.save_first_payload:(a.output/f'run{run_id}-first.gray8').write_bytes(payload)
                    rows.append(dict(meta,received_header_ns=received['header_ns'],received_complete_ns=received['complete_ns'],wire_bytes=received['wire_bytes'],payload_bytes=len(payload)))
                wall_ms=(time.monotonic_ns()-begin)/1e6;after=calibrate(sock)
                summary=summarize(rows,sender,before,after,wall_ms)
                if len(rows)!=sender['sent_frames']:raise ValueError('Sent/received count mismatch')
                report=dict(request=request,started=start,first_payload_sha256=first_sha,summary=summary,calibration_before=before,calibration_after=after,rows=rows,sender=sender)
                (a.output/f'run{run_id}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');runs.append(dict(request=request,started=start,summary=summary))
                print(json.dumps(runs[-1]),flush=True)
            send_message(sock,CLOSE,{})
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc))
        if rows and request:(a.output/'incomplete-run.json').write_text(json.dumps(dict(request=request,error=error,rows=rows),indent=2)+'\n')
        raise
    finally:
        sources={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['receive_roi_stream.py','roi_stream_protocol.py']}
        (a.output/'summary.json').write_text(json.dumps(dict(scope=__doc__,receiver_platform=platform.platform(),receiver_python=platform.python_version(),hello=hello,runs=runs,error=error,completed=error is None,source_sha256=sources),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
