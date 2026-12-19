"""AIMO v1: framed TCP observations. No camera imports or implicit qualification."""
import json
import math
import struct
import time
import uuid
import zlib

MAGIC=b'AIMO';VERSION=1
PREFIX=struct.Struct('!4sBBHI');HEADER=struct.Struct('!4sBBHII')
FRAME_BODY=struct.Struct('!16sQQQQffffIHHHHI')
ACK_BODY=struct.Struct('!16sQ');SYNC_BODY=struct.Struct('!Q');SYNC_REPLY_BODY=struct.Struct('!QQQ')
HELLO,FRAME,END,HEARTBEAT,ACK,SYNC,SYNC_REPLY=range(1,8)
HELLO_ACK=(1<<64)-1;MAX_BODY=16384
HAS_GLINT=1;CURRENT_ASSOCIATION=2;TARGET_LOCKED=4;PREDICTION_USED=8
BALL_CENTER_VALID=16;ANGLE_VALID=32;EXPOSURE_TIME_VALID=64;UNSENT_SATURATED=128
STATE_CODES={'ACQUIRING':1,'COARSE':2,'FINE':3,'COAST':4,'LOST':5}
STATE_NAMES={v:k for k,v in STATE_CODES.items()}
REASON_CODES={'ok':0,'no_glint':1,'ambiguous':2,'no_association':3,'acquiring':4,'coast':5,'lost':6,'invalid_pixel':7,'other':255}
REASON_NAMES={v:k for k,v in REASON_CODES.items()}
SOURCE_NONE=0;SOURCE_RAW_WHITE_GLINT=1


def envelope(kind,body):
    if kind not in range(1,8) or len(body)>MAX_BODY:raise ValueError('Invalid packet kind/size')
    prefix=PREFIX.pack(MAGIC,VERSION,kind,0,len(body))
    return prefix+struct.pack('!I',zlib.crc32(prefix+body)&0xffffffff)+body


def json_packet(kind,value):
    return envelope(kind,json.dumps(value,separators=(',',':'),allow_nan=False).encode('utf-8'))


def recv_exact(sock,count):
    parts=bytearray(count);view=memoryview(parts);offset=0
    while offset<count:
        got=sock.recv_into(view[offset:])
        if not got:raise EOFError('Peer closed or truncated packet')
        offset+=got
    return bytes(parts)


def recv_packet(sock):
    header=recv_exact(sock,HEADER.size)
    magic,version,kind,reserved,size,crc=HEADER.unpack(header)
    if magic!=MAGIC or version!=VERSION or reserved or kind not in range(1,8) or size>MAX_BODY:
        raise ValueError('Unsupported AIMO header')
    body=recv_exact(sock,size);received_ns=time.monotonic_ns()
    if zlib.crc32(header[:PREFIX.size]+body)&0xffffffff!=crc:raise ValueError('AIMO CRC mismatch')
    return kind,body,received_ns


def decode_json(body):
    value=json.loads(body.decode('utf-8'))
    if not isinstance(value,dict):raise ValueError('Expected JSON object')
    return value


def session_bytes(value):return uuid.UUID(str(value)).bytes


def ack_packet(session_id,frame_id):return envelope(ACK,ACK_BODY.pack(session_bytes(session_id),frame_id))


def observation(row,image_size=(1920,1080)):
    """Own a small immutable view. Raw glints never become qualified centers/angles."""
    frame,read_ns,result_ns=row['frame'],row['pts'],row['done_ns']
    if any(type(v) is not int or v<0 for v in [frame,read_ns,result_ns]) or frame>=HELLO_ACK or result_ns<read_ns:
        raise ValueError('Invalid observation sequence/timestamps')
    point=row.get('raw_glint_center');pixel=None
    if point is not None and len(point)==2:
        u,v=map(float,point)
        if math.isfinite(u) and math.isfinite(v) and 0<=u<image_size[0] and 0<=v<image_size[1]:pixel=(u,v)
    # Direct glint tracking can associate a current pixel component without a
    # current YOLO box. Preserve legacy behavior when this field is absent.
    associated=row.get('current_association',row.get('coarse_center') is not None) is True
    state=row.get('state','LOST');flags=0
    if pixel is not None:flags|=HAS_GLINT
    if associated:flags|=CURRENT_ASSOCIATION
    if state in ('COARSE','FINE') and associated:flags|=TARGET_LOCKED
    if row.get('prediction_used'):flags|=PREDICTION_USED
    if 'ambiguous' in row.get('lock_reason',''):reason='ambiguous'
    elif state=='COAST':reason='coast'
    elif state=='LOST':reason='lost'
    elif not associated:reason='no_association'
    elif point is not None and pixel is None:reason='invalid_pixel'
    elif pixel is None:reason='no_glint'
    elif state=='ACQUIRING':reason='acquiring'
    else:reason='ok'
    confidence=(row.get('chosen_coarse') or {}).get('confidence')
    if confidence is not None:
        confidence=float(confidence)
        if not math.isfinite(confidence) or not 0<=confidence<=1:confidence=None
    return dict(frame_id=frame,read_ns=read_ns,result_ns=result_ns,pixel=pixel,alpha_rad=None,
        detector_confidence=confidence,flags=flags,state=state,reason=reason,
        source=SOURCE_RAW_WHITE_GLINT if pixel is not None else SOURCE_NONE,mode_id=1)


def frame_packet(session_id,value,send_ns,unsent_total):
    if send_ns<value['result_ns']:raise ValueError('Send timestamp precedes result')
    flags=value['flags'];maximum=(1<<32)-1
    if unsent_total>maximum:flags|=UNSENT_SATURATED
    pixel=value['pixel'] or (math.nan,math.nan)
    confidence=value['detector_confidence']
    body=FRAME_BODY.pack(session_bytes(session_id),value['frame_id'],value['read_ns'],value['result_ns'],send_ns,
        *pixel,math.nan,math.nan if confidence is None else confidence,flags,
        STATE_CODES.get(value['state'],255),value['source'],REASON_CODES[value['reason']],value['mode_id'],min(unsent_total,maximum))
    return envelope(FRAME,body)


def decode_frame(body,session_id,last_frame=-1):
    if len(body)!=FRAME_BODY.size:raise ValueError('Wrong AIMO frame length')
    sid,frame,read_ns,result_ns,send_ns,u,v,alpha,confidence,flags,state,source,reason,mode,unsent=FRAME_BODY.unpack(body)
    if sid!=session_bytes(session_id) or frame<=last_frame or not read_ns<=result_ns<=send_ns or mode!=1:
        raise ValueError('Wrong session, mode, sequence or timestamp order')
    if flags&~255 or state not in STATE_NAMES or reason not in REASON_NAMES or source not in (SOURCE_NONE,SOURCE_RAW_WHITE_GLINT):
        raise ValueError('Unknown AIMO flags/state/source')
    if flags&HAS_GLINT:
        if source!=SOURCE_RAW_WHITE_GLINT or not math.isfinite(u) or not math.isfinite(v) or not 0<=u<1920 or not 0<=v<1080:
            raise ValueError('Invalid glint pixel')
        pixel=[u,v]
    else:
        if not math.isnan(u) or not math.isnan(v) or source!=SOURCE_NONE:raise ValueError('Missing pixel must be NaN')
        pixel=None
    if flags&(ANGLE_VALID|BALL_CENTER_VALID|EXPOSURE_TIME_VALID) or not math.isnan(alpha):
        raise ValueError('AIMO v1 raw-glint stream cannot qualify center, angle or exposure')
    if not math.isnan(confidence) and (not math.isfinite(confidence) or not 0<=confidence<=1):raise ValueError('Invalid detector confidence')
    return dict(session_id=str(uuid.UUID(bytes=sid)),frame_id=frame,read_ns=read_ns,result_ns=result_ns,send_ns=send_ns,
        pixel=pixel,alpha_rad=None,angle_valid=False,ball_center_valid=False,exposure_timestamp_valid=False,
        observation_type='raw_white_glint' if pixel is not None else 'none',
        current_association=bool(flags&CURRENT_ASSOCIATION),target_locked=bool(flags&TARGET_LOCKED),
        prediction_used=bool(flags&PREDICTION_USED),detector_confidence=None if math.isnan(confidence) else confidence,
        state=STATE_NAMES[state],reason=REASON_NAMES[reason],mode_id=mode,unsent_total=unsent,
        unsent_saturated=bool(flags&UNSENT_SATURATED),flags=flags)


def clock_offset_bounds(t0,t1,t2,t3):
    """Device minus receiver offset interval, assuming negligible clock drift over exchange."""
    low=t2-t3;high=t1-t0
    if t3<t0 or t2<t1 or high<low:raise ValueError('Invalid clock exchange')
    return dict(offset_low_ns=low,offset_high_ns=high,offset_mid_ns=(low+high)/2,network_rtt_ns=high-low)
