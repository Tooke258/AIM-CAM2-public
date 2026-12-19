"""Bounded owned frame slots with same-frame pixel/NPU join.

One producer publishes immutable pixels before NPU completion. A consumer may
compute independent reference work meanwhile, but must join the same lease's
NPU result before releasing. Latest mode only overwrites unclaimed READY slots.
"""
from dataclasses import dataclass
import time
import numpy as np

FREE,WRITING,READY,READING=range(4)
STATE,GEN,FRAME,STAMP,OFFER,PREP,PUBLISH,CRC,NPU_DONE,NPU_FRAME,NPU_TIME,NPU_SIG,NPU_COUNT=range(13)
FIELDS=13


@dataclass(frozen=True)
class FrameLease:
    slot:int
    generation:int
    frame_id:int


class LocalFramePool:
    def __init__(self,context,payload_bytes,max_frames,slots=3,latest=False):
        if slots<2 or payload_bytes<1 or max_frames<1:raise ValueError('Invalid pool capacity')
        self.payload_bytes=payload_bytes;self.slots=slots;self.latest=latest
        self.payload=context.RawArray('B',slots*payload_bytes);self.meta=context.RawArray('q',slots*FIELDS)
        self.condition=context.Condition();self.done=context.Value('b',False,lock=False);self.stopped=context.Value('b',False,lock=False)
        self.drop_ids=context.RawArray('q',max_frames);self.drop_count=context.Value('q',0,lock=False)

    def _index(self,slot,key):return slot*FIELDS+key
    def _get(self,slot,key):return self.meta[self._index(slot,key)]
    def _set(self,slot,key,value):self.meta[self._index(slot,key)]=int(value)
    def _check(self,lease,state):
        if self._get(lease.slot,GEN)!=lease.generation or self._get(lease.slot,FRAME)!=lease.frame_id or self._get(lease.slot,STATE) not in state:raise RuntimeError('Stale lease or invalid slot ownership')
    def _drop(self,slot):
        if self._get(slot,STATE)!=READY or not self._get(slot,NPU_DONE):raise RuntimeError('Cannot discard in-flight or owned slot')
        n=self.drop_count.value
        if n>=len(self.drop_ids):raise RuntimeError('Drop audit overflow')
        self.drop_ids[n]=self._get(slot,FRAME);self.drop_count.value=n+1;self._set(slot,STATE,FREE)

    def acquire_write(self,frame_id):
        with self.condition:
            while True:
                if self.stopped.value:raise RuntimeError('Pool stopped')
                free=[s for s in range(self.slots) if self._get(s,STATE)==FREE]
                if not free and self.latest:
                    replace=[s for s in range(self.slots) if self._get(s,STATE)==READY and self._get(s,NPU_DONE)]
                    if replace:
                        s=min(replace,key=lambda s:self._get(s,FRAME));self._drop(s);free=[s]
                if free:
                    s=free[0];generation=self._get(s,GEN)+1
                    self._set(s,GEN,generation);self._set(s,FRAME,frame_id);self._set(s,STATE,WRITING);self._set(s,NPU_DONE,0);self._set(s,NPU_FRAME,-1)
                    return FrameLease(s,generation,frame_id)
                self.condition.wait(.2)

    def buffer(self,lease):
        # The holder's state transition, not a long-held mutex, protects pixels.
        return np.frombuffer(self.payload,np.uint8,count=self.payload_bytes,offset=lease.slot*self.payload_bytes)

    def publish_pixels(self,lease,source_timestamp_ns,offer_ns,prepare_done_ns,crc):
        with self.condition:
            self._check(lease,[WRITING])
            for key,value in [(STAMP,source_timestamp_ns),(OFFER,offer_ns),(PREP,prepare_done_ns),(CRC,crc),(PUBLISH,time.monotonic_ns())]:self._set(lease.slot,key,value)
            self._set(lease.slot,STATE,READY);self.condition.notify_all()

    def finish_npu(self,lease,frame_id,signature,count):
        with self.condition:
            self._check(lease,[READY,READING])
            if frame_id!=lease.frame_id:raise ValueError('NPU frame mismatch')
            for key,value in [(NPU_FRAME,frame_id),(NPU_TIME,time.monotonic_ns()),(NPU_SIG,signature),(NPU_COUNT,count),(NPU_DONE,1)]:self._set(lease.slot,key,value)
            self.condition.notify_all()

    def claim(self):
        with self.condition:
            while True:
                if self.stopped.value:raise RuntimeError('Pool stopped')
                ready=[s for s in range(self.slots) if self._get(s,STATE)==READY]
                if ready:
                    s=(max if self.latest else min)(ready,key=lambda s:self._get(s,FRAME))
                    if self.latest:
                        for old in ready:
                            if old!=s and self._get(old,NPU_DONE):self._drop(old)
                    self._set(s,STATE,READING)
                    return FrameLease(s,self._get(s,GEN),self._get(s,FRAME))
                if self.done.value:return None
                self.condition.wait(.2)

    def snapshot(self,lease):
        with self.condition:
            self._check(lease,[READING]);return list(self.meta[lease.slot*FIELDS:(lease.slot+1)*FIELDS])

    def join_npu(self,lease):
        with self.condition:
            while True:
                self._check(lease,[READING])
                if self.stopped.value:raise RuntimeError('Pool stopped')
                if self._get(lease.slot,NPU_DONE):
                    if self._get(lease.slot,NPU_FRAME)!=lease.frame_id:raise RuntimeError('Cross-frame NPU result')
                    return list(self.meta[lease.slot*FIELDS:(lease.slot+1)*FIELDS])
                self.condition.wait(.2)

    def release(self,lease):
        with self.condition:
            self._check(lease,[READING])
            if not self._get(lease.slot,NPU_DONE):raise RuntimeError('Cannot release before same-frame join')
            self._set(lease.slot,STATE,FREE);self.condition.notify_all()

    def finish(self):
        with self.condition:self.done.value=True;self.condition.notify_all()
    def stop(self):
        with self.condition:self.stopped.value=True;self.condition.notify_all()
