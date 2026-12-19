"""Bounded diagnostic flight recorder; no camera/network side effects.

Copy actual owned NV21 into a pre-touched ring, freeze after one event's post
window, and write only after capture. This never supplies tracking decisions.
"""
import copy
import hashlib
import json
import threading
from pathlib import Path
import numpy as np


class TriggeredNv21Evidence:
    def __init__(self,shape,pre_frames=60,post_frames=90,expected_region=None,max_bytes=192*1024*1024):
        if len(shape)!=2 or any(type(v) is not int or v<2 for v in shape) or shape[0]%3 or shape[1]%2:
            raise ValueError('Packed even NV21 shape required')
        if any(type(v) is not int or not 0<=v<=300 for v in (pre_frames,post_frames)):
            raise ValueError('Pre/post frames must be in 0..300')
        if expected_region is not None and (len(expected_region)!=4 or
                not all(type(v) is int for v in expected_region) or
                expected_region[2]<=expected_region[0] or expected_region[3]<=expected_region[1]):
            raise ValueError('Integer expected region required')
        self.shape=tuple(shape);self.pre=pre_frames;self.post=post_frames;self.capacity=pre_frames+post_frames+1
        self.allocated_bytes=self.capacity*shape[0]*shape[1]
        if self.allocated_bytes>max_bytes:raise ValueError('Evidence RAM budget exceeded')
        self.pixels=np.empty((self.capacity,*shape),np.uint8);self.pixels.fill(0)
        self.ids=np.full(self.capacity,-1,np.int64);self.times=np.zeros(self.capacity,np.int64)
        self.audits=[None]*self.capacity;self.expected_region=expected_region
        self.owner=threading.get_native_id();self.last_frame=None;self.last_read=None
        self.total_frames=0;self.copied_frames=0;self.trigger=None;self.frozen=False;self.saved=None

    def _owner(self):
        if self.owner!=threading.get_native_id():raise RuntimeError('Evidence requires one owner thread')
        if self.saved is not None:raise RuntimeError('Evidence already saved')

    def push(self,raw,frame_id,read_ns):
        self._owner()
        if type(frame_id) is not int or frame_id<0 or type(read_ns) is not int or read_ns<0:
            raise ValueError('Nonnegative actual frame/time required')
        if self.last_frame is not None and (frame_id!=self.last_frame+1 or read_ns<=self.last_read):
            raise ValueError('Contiguous frame IDs and increasing read times required')
        if raw.dtype!=np.uint8 or raw.shape!=self.shape:raise ValueError('Evidence NV21 mode changed')
        self.last_frame,self.last_read=frame_id,read_ns;self.total_frames+=1
        if self.frozen:return False
        slot=frame_id%self.capacity
        np.copyto(self.pixels[slot],raw);self.ids[slot]=frame_id;self.times[slot]=read_ns;self.audits[slot]=None
        self.copied_frames+=1
        return True

    @staticmethod
    def _audit(result,queries):
        keys=['frame','pts','raw_glint_center','current_observed','state','stage','reason','selected',
              'predicted_search_center','observation_age_s','motion_gate_interval_s','async_yolo',
              'yolo_error','coarse_observation','yolo_called','measurement_valid','angle_valid','ball_identity_qualified']
        out={k:copy.deepcopy(result[k]) for k in keys if k in result}
        searches=result.get('searches',[]);out['searches']=[];remaining=256
        truncated=len(searches)>8
        for search in searches[:8]:
            candidates=search.get('candidates',[]);take=min(remaining,len(candidates));remaining-=take
            item={k:copy.deepcopy(search[k]) for k in ['stage','rect','reason'] if k in search}
            item.update(candidates=copy.deepcopy(candidates[:take]),candidate_count=len(candidates),
                        candidates_truncated=take<len(candidates))
            truncated|=take<len(candidates);out['searches'].append(item)
        out['candidate_audit_truncated']=truncated
        out['npu_queries']=[]
        for query in queries[:4]:
            value={k:copy.deepcopy(query[k]) for k in ['query_frame','query_read_ns','status'] if k in query}
            snap=query.get('snapshot',{});value['snapshot']={k:copy.deepcopy(v) for k,v in snap.items() if k!='result'}
            result_value=snap.get('result')
            if result_value is not None:
                value['snapshot']['result']={k:copy.deepcopy(v) for k,v in result_value.items() if k!='candidates'}
                value['snapshot']['result']['candidates']=copy.deepcopy(result_value.get('candidates',[])[:32])
                value['snapshot']['result']['audit_candidates_truncated']=len(result_value.get('candidates',[]))>32
            out['npu_queries'].append(value)
        out['npu_audit_truncated']=len(queries)>4
        return out

    def attach(self,frame_id,read_ns,result,queries=()):
        self._owner()
        if frame_id!=self.last_frame or read_ns!=self.last_read or result.get('frame')!=frame_id or result.get('pts')!=read_ns:
            raise ValueError('Evidence image/audit frame-time mismatch')
        if self.frozen:return False
        slot=frame_id%self.capacity
        if self.ids[slot]!=frame_id:raise RuntimeError('Evidence slot ownership mismatch')
        self.audits[slot]=self._audit(result,queries)
        reasons=[];point=result.get('raw_glint_center')
        if point is None:reasons.append('current_glint_missing')
        if result.get('stage')!='LOCAL':reasons.append('nonlocal_search_stage')
        if point is not None and self.expected_region is not None:
            x0,y0,x1,y1=self.expected_region
            if not x0<point[0]<x1 or not y0<point[1]<y1:reasons.append('outside_static_target_region')
        if self.trigger is None and reasons:
            self.trigger=dict(frame_id=frame_id,read_ns=read_ns,reasons=reasons)
        if self.trigger is not None and frame_id>=self.trigger['frame_id']+self.post:self.frozen=True
        return True

    def save(self,directory):
        if self.saved is not None:return self.saved
        self._owner();directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        selected=sorted((int(f),i) for i,f in enumerate(self.ids) if f>=0)
        if self.trigger is not None:
            lo=self.trigger['frame_id']-self.pre;hi=self.trigger['frame_id']+self.post
            selected=[(f,i) for f,i in selected if lo<=f<=hi]
        digest=hashlib.sha256()
        with (directory/'frames.nv21').open('xb') as raw,(directory/'frames.jsonl').open('x',encoding='utf-8') as index:
            for ordinal,(frame_id,slot) in enumerate(selected):
                buffer=memoryview(self.pixels[slot]);raw.write(buffer);digest.update(buffer)
                value=dict(index=ordinal,frame_id=frame_id,read_return_ns=int(self.times[slot]),audit=self.audits[slot])
                index.write(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n')
        self.saved=dict(schema='aim-triggered-nv21-evidence-v1',shape=list(self.shape),
            capacity=self.capacity,allocated_pixel_bytes=self.allocated_bytes,pre_frames=self.pre,post_frames=self.post,
            trigger=self.trigger,frozen=self.frozen,capture_frames_seen=self.total_frames,pixel_copies=self.copied_frames,
            stored_frames=len(selected),first_frame=selected[0][0] if selected else None,last_frame=selected[-1][0] if selected else None,
            raw_sha256=digest.hexdigest(),raw_bytes=len(selected)*self.shape[0]*self.shape[1],
            expected_region=self.expected_region,region_scope='static fixture check, not per-frame ball-center truth',
            timestamp_reference='actual SDK read return; no exposure timestamp',
            no_trigger_policy='retain last capacity frames',writes_during_capture=False)
        (directory/'evidence.json').write_text(json.dumps(self.saved,indent=2)+'\n',encoding='utf-8')
        return self.saved
