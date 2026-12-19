"""Bounded, latest-only NPU side branch. No device imports or process on import.

One slot is owned by inference; the other may hold the newest pending image.
Producer admission/result lookup never waits for the NPU or a held data lock.
Images are copied into owned slots before publication. Results keep source IDs.
"""
import json
import math
import multiprocessing as mp
import time
import numpy as np

COUNTERS=('accepted','replaced','input_busy_dropped','processed','backend_errors',
          'result_overwritten','pending_canceled','copy_errors')
FREE,PENDING,PROCESSING=0,1,2
MAX_RESULT_BYTES=32768


def _worker(shared,shape,initializer,kwargs,cpu,ready):
    backend=None
    try:
        if cpu is not None:
            import os
            os.sched_setaffinity(0,{cpu})
        backend=initializer(**kwargs)
        frames=np.frombuffer(shared['pixels'],np.uint8).reshape((2,*shape))
        ready.send(dict(ready=True,backend=getattr(backend,'info',{})))
        ready.close()
        while not shared['stop'].is_set():
            shared['wake'].wait(.1)
            with shared['input_lock']:
                slot=shared['pending'].value
                shared['wake'].clear()
                if slot<0:
                    continue
                shared['pending'].value=-1
                shared['states'][slot]=PROCESSING
                frame_id,pts,offered=shared['metadata'][slot*3:slot*3+3]
            started=time.monotonic_ns()
            view=frames[slot].view();view.setflags(write=False)
            try:
                value=backend(view,int(frame_id),int(pts))
                if value.get('frame')!=frame_id or value.get('pts')!=pts:
                    raise ValueError('Backend source frame/time mismatch')
                candidates=[]
                for c in value.get('candidates',[]):
                    box=c.get('box',[]);score=c.get('confidence')
                    if len(box)!=4 or not all(math.isfinite(float(v)) for v in box) or not math.isfinite(float(score)):
                        raise ValueError('Invalid NPU proposal')
                    if not 0<=score<=1 or box[2]<=box[0] or box[3]<=box[1]:
                        raise ValueError('Invalid NPU proposal geometry/score')
                    candidates.append(dict(box=[float(v) for v in box],confidence=float(score)))
                truncated=len(candidates)>32
                candidates=sorted(candidates,key=lambda c:-c['confidence'])[:32]
                result=dict(frame=int(frame_id),pts=int(pts),offered_ns=int(offered),started_ns=started,completed_ns=time.monotonic_ns(),
                            candidates=candidates,truncated=truncated,error=None)
            except BaseException as error:
                shared['counts'][4]+=1
                result=dict(frame=int(frame_id),pts=int(pts),offered_ns=int(offered),started_ns=started,completed_ns=time.monotonic_ns(),
                            candidates=[],truncated=False,error=repr(error)[:1024])
            data=json.dumps(result,allow_nan=False,separators=(',',':')).encode('utf-8')
            if len(data)>MAX_RESULT_BYTES:
                raise RuntimeError('NPU result exceeds bounded buffer')
            with shared['result_lock']:
                if shared['generation'].value>shared['seen'].value:
                    shared['counts'][5]+=1
                shared['result'][:len(data)]=data
                shared['result_length'].value=len(data)
                shared['generation'].value+=1
            with shared['input_lock']:
                shared['states'][slot]=FREE
                shared['counts'][3]+=1
        with shared['input_lock']:
            if shared['pending'].value>=0:
                shared['states'][shared['pending'].value]=FREE
                shared['pending'].value=-1
                shared['counts'][6]+=1
    except BaseException as error:
        try:ready.send(dict(ready=False,error=repr(error)))
        except (OSError,ValueError):pass
        shared['failed'].set()
    finally:
        if backend is not None and hasattr(backend,'close'):
            try:backend.close()
            except BaseException:shared['failed'].set()


class LatestYolo:
    def __init__(self,shape,initializer,kwargs=None,cpu=None,context=None):
        if not shape or any(type(v) is not int or v<=0 for v in shape):
            raise ValueError('Positive fixed image shape required')
        self.shape=tuple(shape);self.context=context or mp.get_context('spawn')
        c=self.context
        self.shared=dict(pixels=c.RawArray('B',2*math.prod(shape)),states=c.RawArray('i',2),
            metadata=c.RawArray('q',6),pending=c.Value('i',-1,lock=False),input_lock=c.Lock(),
            wake=c.Event(),stop=c.Event(),failed=c.Event(),counts=c.RawArray('q',len(COUNTERS)),
            result=c.RawArray('B',MAX_RESULT_BYTES),result_length=c.Value('i',0,lock=False),
            result_lock=c.Lock(),generation=c.Value('q',0,lock=False),seen=c.Value('q',0,lock=False))
        self.frames=np.frombuffer(self.shared['pixels'],np.uint8).reshape((2,*shape))
        self.receive,send=c.Pipe(duplex=False)
        self.process=c.Process(target=_worker,args=(self.shared,self.shape,initializer,kwargs or {},cpu,send))
        self.send=send;self.started=False;self.closed=False;self.last_source=None
        self.lookups=self.lookup_busy=self.lookups_used=0

    def start(self,timeout=30.):
        if self.started or self.closed:raise RuntimeError('NPU branch already started/closed')
        self.process.start();self.send.close();self.started=True
        deadline=time.monotonic()+timeout
        while not self.receive.poll(min(.05,max(0.,deadline-time.monotonic()))):
            if not self.process.is_alive():
                self.close();raise RuntimeError('NPU worker exited during initialization')
            if time.monotonic()>=deadline:
                self.close();raise TimeoutError('NPU branch initialization')
        try:value=self.receive.recv()
        except EOFError:
            self.close();raise RuntimeError('NPU startup channel closed unexpectedly') from None
        self.receive.close()
        if not value.get('ready'):
            self.close();raise RuntimeError(value)
        self.backend_info=value.get('backend',{})
        return value

    def offer(self,image,frame_id,read_ns):
        if image.dtype!=np.uint8 or image.shape!=self.shape:
            raise ValueError('NPU image differs from fixed uint8 shape')
        return self.offer_from(frame_id,read_ns,lambda dest:np.copyto(dest,image))

    def offer_from(self,frame_id,read_ns,fill):
        """fill(destination) runs synchronously under an admitted input lease.

        Used to crop NV21 directly into the owned slot, avoiding an extra copy.
        It must finish quickly, never retain destination, and never call NPU.
        """
        if not self.started or self.closed:raise RuntimeError('NPU branch not running')
        if type(frame_id) is not int or type(read_ns) is not int or min(frame_id,read_ns)<0:
            raise ValueError('Integer source frame/time required')
        if self.last_source is not None and (frame_id<=self.last_source[0] or read_ns<=self.last_source[1]):
            raise ValueError('Strictly increasing admitted source frame/time required')
        if self.shared['failed'].is_set() or not self.process.is_alive():return False
        if not self.shared['input_lock'].acquire(False):
            self.shared['counts'][2]+=1;return False
        try:
            pending=self.shared['pending'].value
            slot=pending if pending>=0 else next((i for i in range(2) if self.shared['states'][i]==FREE),None)
            if slot is None:
                self.shared['counts'][2]+=1;return False
            if pending>=0:self.shared['counts'][1]+=1
            try:fill(self.frames[slot])
            except BaseException:
                self.shared['states'][slot]=FREE;self.shared['pending'].value=-1
                self.shared['counts'][7]+=1
                raise
            self.shared['metadata'][slot*3:slot*3+3]=[frame_id,read_ns,time.monotonic_ns()]
            self.shared['states'][slot]=PENDING;self.shared['pending'].value=slot
            self.shared['counts'][0]+=1;self.last_source=(frame_id,read_ns)
        finally:self.shared['input_lock'].release()
        self.shared['wake'].set()
        return True

    def lookup(self,frame_id,read_ns,max_age_ns=100_000_000,max_frame_lag=2):
        """Never waits. Older boxes are hints, not current image measurements."""
        self.lookups+=1
        if not self.started or self.closed:return dict(status='closed',result=None)
        if not self.shared['result_lock'].acquire(False):
            self.lookup_busy+=1;return dict(status='busy',result=None)
        try:
            length=self.shared['result_length'].value
            if not length:return dict(status='empty',result=None)
            value=json.loads(bytes(self.shared['result'][:length]))
            self.shared['seen'].value=self.shared['generation'].value
        finally:self.shared['result_lock'].release()
        age=read_ns-value['pts'];lag=frame_id-value['frame']
        status=('future' if lag<0 or age<0 else 'frame_mismatch' if lag==0 and age!=0 else
                'stale' if age>max_age_ns or lag>max_frame_lag else
                'error' if value['error'] else 'truncated' if value['truncated'] else
                'exact' if lag==0 else 'hint')
        usable=status in ('exact','hint')
        if usable:self.lookups_used+=1
        return dict(status=status,result=value if usable else None,age_ns=age,frame_lag=lag)

    def stats(self):
        return dict(**{k:int(v) for k,v in zip(COUNTERS,self.shared['counts'])},
            lookups=self.lookups,lookup_busy=self.lookup_busy,usable_lookups=self.lookups_used,
            max_processing=1,max_pending=1,result_capacity=1,failed=self.shared['failed'].is_set())

    def close(self,timeout=5.):
        if self.closed:return self.stats()
        self.closed=True;forced=False
        self.shared['stop'].set();self.shared['wake'].set()
        if self.started:
            self.process.join(timeout)
            if self.process.is_alive():
                forced=True;self.process.terminate();self.process.join(2.)
        self.receive.close();self.send.close()
        return dict(**self.stats(),forced_stop=forced)
