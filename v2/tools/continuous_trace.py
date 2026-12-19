"""Bounded background recording; backpressure is measured, never hidden drops."""
from collections import Counter
import json
import math
from pathlib import Path
import queue
import threading
import time
import numpy as np


class BoundedWriter:
    def __init__(self, write, close, capacity):
        if capacity < 1:
            raise ValueError('Positive writer capacity required')
        self.queue = queue.Queue(capacity)
        self.write, self.close_files = write, close
        self.error = None
        self.submitted = self.written = self.high_water = self.backpressure = 0
        self.wait_ns = 0
        self.closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    break
                self.write(item)
                self.written += 1
        except BaseException as error:
            self.error = error
        finally:
            try:
                self.close_files()
            except BaseException as error:
                self.error = self.error or error

    def check(self):
        if self.error is not None:
            raise RuntimeError('Background recorder failed') from self.error

    def _put(self, item):
        begin = time.monotonic_ns()
        blocked = False
        while True:
            self.check()
            try:
                self.queue.put_nowait(item)
                break
            except queue.Full:
                blocked = True
                try:
                    self.queue.put(item, timeout=.05)
                    break
                except queue.Full:
                    continue
        self.wait_ns += time.monotonic_ns()-begin
        self.backpressure += int(blocked)
        self.high_water = max(self.high_water, self.queue.qsize())

    def submit(self, item):
        if self.closed:
            raise RuntimeError('Recorder already closed')
        self._put(item)
        self.submitted += 1

    def close(self):
        if not self.closed:
            try:
                self._put(None)
                self.thread.join(30)
                if self.thread.is_alive():
                    raise TimeoutError('Recorder drain timed out')
                self.check()
                if self.submitted != self.written:
                    raise RuntimeError('Recorder accounting mismatch')
            finally:
                self.closed = True
        self.check()
        return dict(submitted=self.submitted,written=self.written,capacity=self.queue.maxsize,
                    queue_high_water=self.high_water,backpressure_events=self.backpressure,
                    submit_wait_ms=self.wait_ns/1e6,closed=self.closed)


class JsonlWriter(BoundedWriter):
    def __init__(self, path, capacity=128):
        file = Path(path).open('w',encoding='utf-8',buffering=65536)
        def write(row):
            file.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        super().__init__(write,file.close,capacity)


class PreviewWriter(BoundedWriter):
    def __init__(self, output, shape, capacity=8):
        output = Path(output)
        data = (output/'preview.raw').open('wb',buffering=1024*1024)
        meta = (output/'preview-samples.jsonl').open('w',encoding='utf-8',buffering=65536)
        self.shape = tuple(shape)
        def write(item):
            sample, frame = item
            if frame.shape != self.shape or frame.dtype != np.uint8 or not frame.flags.c_contiguous:
                raise ValueError('Preview layout changed')
            data.write(memoryview(frame).cast('B'))
            meta.write(json.dumps(sample,separators=(',',':'))+'\n')
        def close():
            try:data.close()
            finally:meta.close()
        super().__init__(write,close,capacity)


class Histogram:
    """Fixed RAM; exact count/mean/max, 0.05ms quantile bins up to 1000ms."""
    def __init__(self, step=.05, limit=1000.):
        self.step=step;self.limit=limit
        self.bins=np.zeros(math.ceil(limit/step)+1,np.int64)
        self.n=0;self.total=0.;self.maximum=0.;self.overflow=0
    def add(self, value):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Expected finite nonnegative timing')
        self.n+=1;self.total+=value;self.maximum=max(self.maximum,value)
        self.overflow+=int(value>=self.limit)
        self.bins[min(int(value/self.step),len(self.bins)-1)]+=1
    def result(self):
        cumulative=np.cumsum(self.bins)
        def quantile(q):
            if not self.n:return None
            index=int(np.searchsorted(cumulative,max(1,math.ceil(self.n*q))))
            return None if index==len(self.bins)-1 else index*self.step
        return dict(n=self.n,mean=self.total/self.n if self.n else None,p50=quantile(.5),
                    p95=quantile(.95),p99=quantile(.99),max=self.maximum if self.n else None,
                    quantile_method='fixed histogram lower edge',quantile_bin_ms=self.step,overflow=self.overflow)


class Cadence:
    def __init__(self):
        self.first=self.last=None;self.count=0;self.gaps=0;self.intervals=Histogram()
    def add(self, ns):
        if self.last is not None:
            delta=(ns-self.last)/1e6
            if delta<=0:raise ValueError('Nonmonotonic cadence')
            self.intervals.add(delta);self.gaps+=int(delta>=1000/30)
        else:self.first=ns
        self.last=ns;self.count+=1
    def result(self):
        if self.count<2:return None
        return dict(hz=(self.count-1)*1e9/(self.last-self.first),intervals_ms=self.intervals.result(),gaps_ge_33_33_ms=self.gaps)


class ConsumerSummary:
    def __init__(self):
        self.frames=self.coarse=self.glints=0
        self.states=Counter();self.sources=Counter();self.output=Cadence()
        self.metrics={k:Histogram() for k in ['source_age_ms','b_total_ms','npu_forward_ms','preview_copy_ms']}
    def add(self,row):
        i=self.frames
        if (row['frame'],row['transport_sequence'],row['slot_generation'])!=(i,i,i//2+1):
            raise RuntimeError('Output sequence mismatch')
        self.frames+=1;self.coarse+=row['coarse_center'] is not None;self.glints+=row['raw_glint_center'] is not None
        self.states[row['state']]+=1;self.sources[row['reason']]+=1;self.output.add(row['done_ns'])
        for key,metric in self.metrics.items():metric.add(row[key])
    def result(self):
        return dict(frames=self.frames,current_coarse_frames=self.coarse,raw_glint_frames=self.glints,
                    states=dict(self.states),sources=dict(self.sources),output_cadence=self.output.result(),
                    **{k:v.result() for k,v in self.metrics.items()})


def validate_streams(output):
    """Constant-memory post-capture check of every producer/result pairing."""
    output=Path(output);count=0
    with (output/'producer.jsonl').open() as a,(output/'observations.jsonl').open() as b:
        while True:
            left,right=a.readline(),b.readline()
            if not left and not right:return count
            if not left or not right:raise RuntimeError('Recorder frame count mismatch')
            p,r=json.loads(left),json.loads(right)
            if (p['frame'],r['frame'],r['transport_sequence'],r['slot_generation'],r['pts'])!=(count,count,count,count//2+1,p['source_ns']):
                raise RuntimeError('Producer/result pairing mismatch')
            count+=1
