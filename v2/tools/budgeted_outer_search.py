"""Research-only limited search; partial coverage is explicitly reported.

Nine current-image circle seeds, a configurable supported-fit quorum and the
existing score/center ambiguity gate are required for early acceptance. This cannot certify
absence of competitors in the unsearched region. Tiered mode escalates failed
limited search; bounded mode returns missing and disables expensive cascades.
"""
from copy import deepcopy
import time
import numpy as np
from outer_first_tracking import FullOuterSearch
from scale_guided_boundary import refine_scale_guided


class FrameCircleCache:
    def __init__(self,circle):self.circle=circle;self.parallel_ellipses=False;self.reset()
    def reset(self):self.results={};self.calls=0;self.hits=0;self.gray=None
    def key(self,gray,seed,kwargs):
        if self.gray is None:self.gray=gray
        elif self.gray is not gray:raise RuntimeError('Cache cannot cross frame views')
        return (tuple(map(float,seed)),tuple(kwargs.get('radius_range',(40,62))),float(kwargs.get('support_ring_radius',0)),kwargs.get('angular_policy','sectors'),kwargs.get('gradient_policy','absolute'),float(kwargs.get('search_px',12.)))
    def __call__(self,gray,seed,radius_range=(40,62),**kwargs):
        kwargs=dict(kwargs,radius_range=radius_range);kwargs.pop('diagnostics',None);key=self.key(gray,seed,kwargs)
        if key in self.results:self.hits+=1;return deepcopy(self.results[key])
        value=self.circle(gray,seed,**kwargs);self.results[key]=deepcopy(value);self.calls+=1;return value
    def batch(self,gray,seeds,**kwargs):
        keys=[self.key(gray,s,kwargs) for s in seeds];missing=[i for i,k in enumerate(keys) if k not in self.results];self.hits+=len(seeds)-len(missing)
        if missing:
            selected=[seeds[i] for i in missing]
            values=(self.circle.batch(gray,selected,**kwargs) if hasattr(self.circle,'batch') else [self.circle(gray,s,**kwargs) for s in selected])
            for i,value in zip(missing,values):self.results[keys[i]]=deepcopy(value);self.calls+=1
        return [deepcopy(self.results[k]) for k in keys]


class BudgetedOuterSearch(FullOuterSearch):
    def __init__(self,model,coverage,circle_refiner,numerics=None,mode='tiered',minimum_supported_seeds=3):
        if mode not in ('tiered','bounded'):raise ValueError('Unknown search budget')
        if minimum_supported_seeds not in (1,2,3):raise ValueError('Invalid limited seed quorum')
        self.cache=FrameCircleCache(circle_refiner);super().__init__(model,coverage,self.cache,numerics);self.mode=mode
        self.quorum=minimum_supported_seeds
        self.offsets=sorted([(x,y) for x in [-4,0,4] for y in [-4,0,4]],key=lambda p:p[0]**2+p[1]**2)
    def begin_frame(self,gray,reference):super().begin_frame(gray,reference);self.cache.reset()
    def __call__(self,gray,coarse,reference):
        start=time.perf_counter()
        fit,detail=refine_scale_guided(gray,coarse['center'],reference,self.model,circle_refiner=self.cache,search_offsets=self.offsets,allow_ellipse=False,minimum_proposals=self.quorum)
        if fit is None and any(a.get('scale_check',{}).get('reason')=='outside_reviewed_scale_coverage' for a in detail.get('attempts',[])):
            coverage=self.coverage_provider()
            if coverage is not None:fit,detail=refine_scale_guided(gray,coarse['center'],reference,self.model,circle_refiner=self.cache,coverage_reference=coverage,search_offsets=self.offsets,allow_ellipse=False,minimum_proposals=self.quorum)
        if fit is not None:
            fit=dict(fit,search_complete=False,unsearched_competitors_excluded=False)
            detail=dict(detail,search_scope='limited',limited_reason=detail['reason'])
        elif self.mode=='tiered':
            limited_reason=detail['reason'];fit,detail=super().__call__(gray,coarse,reference)
            detail=dict(detail,search_scope='full',limited_reason=limited_reason)
        else:detail=dict(detail,reason='budget_exhausted_without_supported_boundary',limited_reason=detail['reason'],search_scope='limited')
        detail.update(native_circle_calls=self.cache.calls,circle_cache_hits=self.cache.hits,budget_mode=self.mode,limited_seed_quorum=self.quorum,milliseconds=(time.perf_counter()-start)*1000)
        return fit,detail
