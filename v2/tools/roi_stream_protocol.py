"""Research ROI transport v1. Timestamps are monotonic, never assumed exposure.

One TCP connection, PC-initiated. Small control packets share the connection;
frame payloads are uncompressed uint8. No algorithm or control validity implied.
"""
import json
import socket
import struct
import time
import zlib

HEADER=struct.Struct('!4sBBHII')
MAGIC=b'AIMR';VERSION=1;MAX_META=65536;MAX_PAYLOAD=8*1024*1024
HELLO=1;SYNC=2;SYNC_REPLY=3;START=4;STARTED=5;FRAME=6;END=7;ERROR=8;CLOSE=9


def recv_exact(sock,count):
    out=bytearray(count);view=memoryview(out);done=0
    while done<count:
        n=sock.recv_into(view[done:])
        if n==0:raise EOFError(f'Truncated message: {done}/{count} bytes')
        done+=n
    return out


def send_message(sock,kind,meta,payload=b''):
    text=json.dumps(meta,separators=(',',':'),allow_nan=False).encode('utf-8')
    size=len(payload)
    if kind not in range(1,10) or len(text)>MAX_META or size>MAX_PAYLOAD:raise ValueError('Invalid message size/type')
    sock.sendall(HEADER.pack(MAGIC,VERSION,kind,0,len(text),size)+text)
    if size:sock.sendall(payload)


def recv_message(sock):
    magic,version,kind,reserved,ml,pl=HEADER.unpack(recv_exact(sock,HEADER.size))
    header_ns=time.monotonic_ns()
    if magic!=MAGIC or version!=VERSION or reserved or kind not in range(1,10) or ml>MAX_META or pl>MAX_PAYLOAD:raise ValueError('Invalid protocol header')
    meta=json.loads(recv_exact(sock,ml))
    if not isinstance(meta,dict):raise ValueError('Metadata must be an object')
    payload=recv_exact(sock,pl);done_ns=time.monotonic_ns()
    return kind,meta,payload,dict(header_ns=header_ns,complete_ns=done_ns,wire_bytes=HEADER.size+ml+pl)


def tune_socket(sock,buffer_bytes=65536):
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,buffer_bytes)
    sock.settimeout(8.)


def sync_estimate(t0,t1,t2,t3):
    """Board minus PC clock estimate; bounds assume fixed offset and causal wire."""
    if t3<t0 or t2<t1:raise ValueError('Nonmonotonic clock sample')
    low=t2-t3;high=t1-t0
    if high<low:raise ValueError('Negative network round trip')
    return dict(offset_low_ns=low,offset_high_ns=high,offset_mid_ns=(low+high)/2.,network_rtt_ns=high-low)


def validate_frame(meta,payload,last_id,session):
    w,h=meta['width'],meta['height'];rect=meta['roi_xywh'];sw,sh=meta['source_size']
    if meta['session_id']!=session or meta['frame_id']<=last_id:raise ValueError('Wrong session or out-of-order frame')
    if not all(type(v) is int for v in [w,h,sw,sh,*rect]) or len(rect)!=4:raise ValueError('Invalid geometry type')
    x,y,rw,rh=rect
    if min(w,h,sw,sh)<=0 or min(x,y)<0 or (rw,rh)!=(w,h) or x+w>sw or y+h>sh or len(payload)!=w*h:raise ValueError('Invalid payload geometry')
    if meta['encoding'] not in ['opencv_gray8','nv21_y8'] or meta['scale_xy']!=[1.,1.]:raise ValueError('Unsupported pixel transform')
    if not meta['source_ns']<=meta['ready_ns']<=meta['send_ns']:raise ValueError('Invalid frame timestamp order')
    if zlib.crc32(payload)!=meta['crc32']:raise ValueError('Payload CRC mismatch')


class LatestFrame:
    """One waiting frame. In-flight TCP bytes are separate and cannot be revoked."""
    def __init__(self):
        import threading
        self.condition=threading.Condition();self.value=None;self.done=False;self.error=None;self.dropped=0
    def put(self,value):
        with self.condition:
            if self.value is not None:self.dropped+=1
            self.value=value;self.condition.notify()
    def finish(self,error=None):
        with self.condition:self.done=True;self.error=error;self.condition.notify_all()
    def take(self):
        with self.condition:
            self.condition.wait_for(lambda:self.value is not None or self.done)
            value=self.value;self.value=None
            if value is None and self.error:raise RuntimeError(self.error)
            return value
