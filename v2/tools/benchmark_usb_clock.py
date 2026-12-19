"""AIMO receiver preserving all four clock stamps; no system clock adjustment."""
import argparse,json,select,socket,time
from pathlib import Path
from glint_result_protocol import (HELLO,FRAME,END,HEARTBEAT,SYNC,SYNC_REPLY,HELLO_ACK,
    SYNC_BODY,SYNC_REPLY_BODY,recv_packet,decode_json,decode_frame,ack_packet,envelope,clock_offset_bounds)

def receive(sock,seconds,write,report,sync_period=.5,burst_count=20,burst_period=.05):
    if seconds<=0 or sync_period<=0 or burst_period<=0 or burst_count<0:raise ValueError('Invalid benchmark schedule')
    sock.settimeout(10);sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    kind,body,hello_received=recv_packet(sock)
    if kind!=HELLO:raise ValueError('Expected HELLO')
    hello=decode_json(body)
    if (hello.get('protocol'),hello.get('version'),hello.get('mode_id'),hello.get('frame_wire_bytes'))!=('AIMO',1,1,96):raise ValueError('Unsupported AIMO stream')
    if hello.get('pixel',{}).get('image_size')!=[1920,1080]:raise ValueError('Unexpected image mode')
    session=hello['session_id'];sock.sendall(ack_packet(session,HELLO_ACK))
    write(dict(event='hello',metadata=hello,receiver_ns=hello_received,receiver_clock=vars(time.get_clock_info('monotonic')),
        local_endpoint=sock.getsockname(),peer_endpoint=sock.getpeername(),sync_period_s=sync_period,burst_count=burst_count,burst_period_s=burst_period))
    begin=time.monotonic();deadline=begin+seconds;next_sync=begin;pending=None
    last_frame=-1;frames=gaps=exchanges=0;last_report=begin;ended=False
    while time.monotonic()<deadline:
        now=time.monotonic()
        if pending is not None and time.monotonic_ns()-pending>3_000_000_000:raise TimeoutError('SYNC reply timed out')
        if pending is None and now>=next_sync:
            pending=time.monotonic_ns();sock.sendall(envelope(SYNC,SYNC_BODY.pack(pending)))
        wait=.1 if pending is not None else min(.1,max(0,next_sync-time.monotonic()))
        if not select.select([sock],[],[],wait)[0]:continue
        kind,body,received=recv_packet(sock)
        if kind==FRAME:
            value=decode_frame(body,session,last_frame)
            # ACK immediately, before JSON encoding or filesystem work.
            sock.sendall(ack_packet(session,value['frame_id']))
            gap=value['frame_id']-last_frame-1 if last_frame>=0 else 0
            last_frame=value['frame_id'];frames+=1;gaps+=gap
            value.update(event='frame',receiver_ns=received,application_sequence_gap=gap)
            write(value)
        elif kind==SYNC_REPLY:
            if len(body)!=SYNC_REPLY_BODY.size:raise ValueError('Invalid SYNC reply size')
            t0,t1,t2=SYNC_REPLY_BODY.unpack(body)
            if t0!=pending:raise ValueError('Unexpected SYNC reply')
            bounds=clock_offset_bounds(t0,t1,t2,received)
            write(dict(event='clock_exchange',index=exchanges,t0_host_ns=t0,t1_device_ns=t1,t2_device_ns=t2,t3_host_ns=received,
                device_service_ns=t2-t1,host_round_trip_ns=received-t0,**bounds))
            pending=None;exchanges+=1
            next_sync=time.monotonic()+(burst_period if exchanges<burst_count else sync_period)
        elif kind in (HEARTBEAT,END):
            status=decode_json(body)
            if status.get('session_id')!=session:raise ValueError('Status session mismatch')
            write(dict(event='heartbeat' if kind==HEARTBEAT else 'end',status=status,receiver_ns=received))
            if kind==END:ended=True;break
        else:raise ValueError('Unexpected AIMO packet')
        if time.monotonic()-last_report>=1:
            report(dict(session_id=session,frames=frames,application_gaps=gaps,clock_exchanges=exchanges,last_frame_id=last_frame));last_report=time.monotonic()
    result=dict(event='receiver_summary',frames=frames,application_gaps=gaps,clock_exchanges=exchanges,elapsed_s=time.monotonic()-begin,
        clean_end=ended,pending_sync_at_end=pending is not None,session_id=session,exposure_timestamp_valid=False)
    write(result);report(result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--host',default='10.6.100.1');p.add_argument('--port',type=int,default=18766)
    p.add_argument('--seconds',type=float,default=240);p.add_argument('--output',type=Path,required=True);p.add_argument('--sync-period',type=float,default=.5)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8',buffering=65536) as log:
        def write(value):log.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
        with socket.create_connection((a.host,a.port),timeout=3) as sock:receive(sock,a.seconds,write,lambda value:print(json.dumps(value),flush=True),a.sync_period)

if __name__=='__main__':main()
