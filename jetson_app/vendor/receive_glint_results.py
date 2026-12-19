"""PC/Jetson AIMO receiver; ACK is independent of log flush and console output."""
import argparse
from collections import deque
import json
from pathlib import Path
import socket
import time
from glint_result_protocol import (HELLO,FRAME,END,HEARTBEAT,SYNC,SYNC_REPLY,HELLO_ACK,
    SYNC_BODY,SYNC_REPLY_BODY,recv_packet,decode_json,decode_frame,ack_packet,envelope,clock_offset_bounds)


def receive(sock,seconds,write,report,*,sync_interval_s=10.,clock_max_age_s=15.,stop_event=None):
    if not .05<=sync_interval_s<=60.:raise ValueError('Invalid clock exchange interval')
    if not .05<=clock_max_age_s<=60.:raise ValueError('Invalid clock exchange age')
    sock.settimeout(3.);sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    kind,body,_=recv_packet(sock)
    if kind!=HELLO:raise ValueError('Expected AIMO HELLO')
    hello=decode_json(body)
    if (hello.get('protocol'),hello.get('version'),hello.get('mode_id'),hello.get('frame_wire_bytes'))!=('AIMO',1,1,96):
        raise ValueError('Unsupported result stream')
    if hello.get('pixel',{}).get('image_size')!=[1920,1080]:raise ValueError('Unexpected delivered image mode')
    session=hello['session_id'];sock.sendall(ack_packet(session,HELLO_ACK))
    write(dict(event='hello',metadata=hello))
    begin=time.monotonic();last_report=begin;last_sync=-100.;pending_sync=None
    last_frame=-1;frames=0;gaps=0;latest=None;exchanges=deque(maxlen=8);sync_count=0
    while (not seconds or time.monotonic()-begin<seconds) and not (stop_event and stop_event.is_set()):
        now=time.monotonic()
        if pending_sync is None and now-last_sync>=(.2 if sync_count<5 else sync_interval_s):
            pending_sync=time.monotonic_ns();sock.sendall(envelope(SYNC,SYNC_BODY.pack(pending_sync)));last_sync=now
        kind,body,received=recv_packet(sock)
        if kind==FRAME:
            value=decode_frame(body,session,last_frame)
            sock.sendall(ack_packet(session,value['frame_id']))
            gap=value['frame_id']-last_frame-1 if last_frame>=0 else 0
            last_frame=value['frame_id'];frames+=1;gaps+=gap
            value.update(event='frame',receiver_ns=received,application_sequence_gap=gap,
                         clock_id=hello.get('clock',{}).get('clock_id'),
                         read_result_ms=(value['result_ns']-value['read_ns'])/1e6,
                         read_send_ms=(value['send_ns']-value['read_ns'])/1e6)
            # No cross-clock subtraction until a fresh exchange is available.
            # Bounds assume negligible drift during/between recent exchanges.
            recent=[e for e in exchanges if 0<=received-e['receiver_ns']<=clock_max_age_s*1e9]
            if recent:
                best=min(recent,key=lambda e:e['network_rtt_ns'])
                age_low=(received+best['offset_low_ns']-value['read_ns'])/1e6
                age_high=(received+best['offset_high_ns']-value['read_ns'])/1e6
                value.update(estimated_read_receive_age_ms=[age_low,age_high],clock_exchange_age_ms=(received-best['receiver_ns'])/1e6,
                    clock_offset_interval_ns=[best['offset_low_ns'],best['offset_high_ns']],
                    freshness='estimated_stale' if age_low>hello['transport']['max_age_ms'] else
                              'estimated_within_limit' if 0<=age_low<=age_high<=hello['transport']['max_age_ms'] else 'uncertain')
            else:value.update(estimated_read_receive_age_ms=None,clock_offset_interval_ns=None,freshness='unknown')
            latest=value;write(value)
        elif kind==SYNC_REPLY:
            if len(body)!=SYNC_REPLY_BODY.size:raise ValueError('Wrong clock reply size')
            t0,t1,t2=SYNC_REPLY_BODY.unpack(body)
            if t0!=pending_sync:raise ValueError('Unexpected clock reply')
            exchange=clock_offset_bounds(t0,t1,t2,received)
            exchange.update(receiver_ns=received,event='clock_exchange');exchanges.append(exchange);write(exchange)
            pending_sync=None;sync_count+=1
        elif kind==HEARTBEAT:
            status=decode_json(body)
            if status.get('session_id')!=session:raise ValueError('Heartbeat session mismatch')
            write(dict(event='heartbeat',status=status))
        elif kind==END:
            status=decode_json(body)
            if status.get('session_id')!=session:raise ValueError('END session mismatch')
            write(dict(event='end',status=status));break
        else:raise ValueError('Unexpected server packet')
        if now-last_report>=1:
            report(dict(session_id=session,frames=frames,application_gaps=gaps,latest=latest));last_report=now
    result=dict(event='receiver_summary',session_id=session,frames=frames,application_gaps=gaps,
                elapsed_s=time.monotonic()-begin,exposure_timestamp_valid=False)
    write(result);report(result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='10.6.100.1');p.add_argument('--port',type=int,default=18766)
    p.add_argument('--seconds',type=float,default=0);p.add_argument('--output',type=Path,help='New JSONL path; never overwrites')
    a=p.parse_args()
    if not 0<=a.seconds<=86400 or not 1024<=a.port<=65535:p.error('Invalid duration/port')
    file=None
    try:
        if a.output:
            a.output.parent.mkdir(parents=True,exist_ok=True);file=a.output.open('x',encoding='utf-8',buffering=65536)
        write=lambda value:file.write(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n') if file else None
        with socket.create_connection((a.host,a.port),timeout=3.) as sock:
            receive(sock,a.seconds,write,lambda value:print(json.dumps(value,allow_nan=False),flush=True))
    except KeyboardInterrupt:pass
    finally:
        if file:file.close()


if __name__=='__main__':main()
