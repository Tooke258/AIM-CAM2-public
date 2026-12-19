"""Two CPU lanes for independent native circle initializations.

Default mode parallelizes native circle continuations; ellipse batches are an
additional opt-in experiment. Candidate qualification, ordering and temporal
state stay on the calling lane. Every helper call is joined before returning,
including caller-side exceptions, so a frame lease may safely be released after
the algorithm returns.
"""
from concurrent.futures import ThreadPoolExecutor
import threading
import time


class ParallelCircleBatches:
    def __init__(self,circle,parallel_ellipses=False):
        self.circle=circle;self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='aim-circle')
        self.history=[];self.frame_id=None;self.closed=False;self.active=False
        self.parallel_ellipses=parallel_ellipses

    def __call__(self,*args,**kwargs):return self.circle(*args,**kwargs)

    def _run(self,gray,seeds,indices,kwargs,function):
        start=time.monotonic_ns();cpu=time.thread_time_ns();items=[]
        for i in indices:items.append((i,function(gray,seeds[i],**kwargs)))
        end=time.monotonic_ns()
        return items,dict(start_ns=start,end_ns=end,cpu_ms=(time.thread_time_ns()-cpu)/1e6,thread_id=threading.get_native_id(),count=len(indices))

    def batch(self,gray,seeds,**kwargs):
        if kwargs.get('support_ring_radius') is None:raise ValueError('Parallel batches require a continuation radius')
        return self._batch(gray,seeds,self.circle,'circle',kwargs)

    def ellipse_batch(self,gray,seeds,radius_range,diameter):
        if not self.parallel_ellipses:raise RuntimeError('Ellipse batches not enabled')
        from refine_support_ellipse import refine_support_ellipse
        def fit(image,seed):
            initial=dict(center=seed.tolist(),diameters=[diameter,diameter],angle_deg=0.)
            return refine_support_ellipse(image,seed,radius_range,initial_ellipse=initial,continuation_only=True)
        return self._batch(gray,seeds,fit,'ellipse',{})

    def _batch(self,gray,seeds,function,family,kwargs):
        if self.closed:raise RuntimeError('Circle batch executor closed')
        if self.active:raise RuntimeError('Nested/concurrent batch ownership is unsupported')
        if 'diagnostics' in kwargs:raise ValueError('Each seed must own its diagnostics')
        # A radius hint avoids Hough/RNG-dependent proposal generation. The
        # production native continuation implementation uses call-local buffers.
        seeds=list(seeds)
        if len(seeds)<2:return [function(gray,s,**kwargs) for s in seeds]
        self.active=True;future=None;start=time.monotonic_ns()
        try:
            future=self.executor.submit(self._run,gray,seeds,list(range(1,len(seeds),2)),kwargs,function)
            own,main=self._run(gray,seeds,list(range(0,len(seeds),2)),kwargs,function)
            wait=time.monotonic_ns();other,helper=future.result();end=time.monotonic_ns()
            output=[None]*len(seeds)
            for i,result in own+other:output[i]=result
            self.history.append(dict(frame_id=self.frame_id,family=family,seed_count=len(seeds),start_ns=start,end_ns=end,join_wait_ms=(end-wait)/1e6,main=main,helper=helper,
                overlap_ms=max(0,min(main['end_ns'],helper['end_ns'])-max(main['start_ns'],helper['start_ns']))/1e6))
            return output
        finally:
            try:
                if future is not None:future.result()
            finally:self.active=False

    def reset_profile(self):
        if self.active:raise RuntimeError('Cannot reset an active batch')
        self.history=[]

    def profile(self):return list(self.history)

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=False);self.closed=True
