"""Separate circle and recovery states; prefer native-style current-image continuation."""
import numpy as np

from refine_support_circle import refine_support_circle
from refine_support_boundary import refine_support_boundary


def inside(center,band):
    x,y,w,h=band
    return x<=center[0]<x+w and y<=center[1]<y+h


class GuardedBoundaryTracker:
    def __init__(self,band,recovery_radius_range=(32,62),tracking=True):
        self.band=band;self.recovery_radius_range=recovery_radius_range;self.tracking=tracking
        self.classic_previous=None;self.recovery_previous=None;self.last_output_source=None

    def step(self,gray,candidates):
        valid=[];attempts=[];path='acquire';previous=self.classic_previous
        if self.tracking and previous and candidates:
            old_fit,old_coarse=previous
            c=min(candidates,key=lambda c:np.linalg.norm(np.array(c['center'])-old_coarse['center']))
            delta=np.array(c['center'])-old_coarse['center']
            if np.linalg.norm(delta)<=160:
                # As in the native tracker, first fit current edges from the last
                # center. Only then try a coarse-displacement seed for fast motion.
                # These are initializations, never a clamp or an output deadband.
                seeds=[('classic_continue',np.array(old_fit['center']))]
                if np.linalg.norm(delta)>1e-6:seeds.append(('classic_motion_seed',np.array(old_fit['center'])+delta))
                for mode,seed in seeds:
                    diagnostic={}
                    fit,reason=refine_support_circle(gray,seed,radius_range=(40,62),
                        support_ring_radius=old_fit['candidates'][0]['support_ring_radius'],diagnostics=diagnostic)
                    attempts.append(dict(seed=seed.tolist(),reason=reason,mode=mode,diagnostic=diagnostic))
                    if fit and fit['center'] is not None and inside(fit['center'],self.band) and np.linalg.norm(np.array(fit['center'])-c['center'])<=12:
                        valid.append((fit,c));path='continue';break
        if not valid:
            path='reacquire' if self.tracking and previous else 'acquire'
            for c in candidates:
                diagnostic={};fit,reason=refine_support_circle(gray,c['center'],radius_range=(40,62),diagnostics=diagnostic)
                attempts.append(dict(seed=c['center'],reason=reason,mode='classic_acquire',diagnostic=diagnostic))
                if fit and fit['center'] is not None and inside(fit['center'],self.band):valid.append((fit,c))
        fit=chosen=None
        if valid:
            fit,chosen=valid[0]
            if any(np.linalg.norm(np.array(v[0]['center'])-fit['center'])>2 for v in valid[1:]):fit=chosen=None
        # This state depends exclusively on the original algorithm's own results.
        self.classic_previous=(fit,chosen) if fit else None
        classic_supported=fit is not None
        if classic_supported:
            self.recovery_previous=None
            fit=dict(fit);fit['center_source']='existing_circle';fit['center_quality']='existing_path'
        else:
            recovered=[]
            if self.tracking and self.recovery_previous and candidates:
                old_fit,old_coarse=self.recovery_previous
                c=min(candidates,key=lambda c:np.linalg.norm(np.array(c['center'])-old_coarse['center']))
                delta=np.array(c['center'])-old_coarse['center']
                if np.linalg.norm(delta)<=160:
                    seed=np.array(old_fit['center'])+delta;diagnostic={}
                    candidate,reason=refine_support_boundary(gray,seed,radius_range=self.recovery_radius_range,
                        support_ring_radius=old_fit['candidates'][0]['support_ring_radius'],diagnostics=diagnostic)
                    attempts.append(dict(seed=seed.tolist(),reason=reason,mode='recovery_continue',diagnostic=diagnostic))
                    if candidate and candidate['center'] is not None and inside(candidate['center'],self.band) and np.linalg.norm(np.array(candidate['center'])-c['center'])<=12:recovered.append((candidate,c))
            if not recovered:
                for c in candidates:
                    diagnostic={};candidate,reason=refine_support_boundary(gray,c['center'],radius_range=self.recovery_radius_range,diagnostics=diagnostic)
                    attempts.append(dict(seed=c['center'],reason=reason,mode='recovery_acquire',diagnostic=diagnostic))
                    if candidate and candidate['center'] is not None and inside(candidate['center'],self.band):recovered.append((candidate,c))
            if recovered:
                fit,chosen=recovered[0]
                if any(np.linalg.norm(np.array(v[0]['center'])-fit['center'])>2 for v in recovered[1:]):fit=chosen=None
            if fit:
                self.recovery_previous=(fit,chosen)
                fit=dict(fit);fit['center_source']='recovery_'+fit['center_source'];fit['center_quality']='provisional_recovery'
                path='recovery_candidate'
            else:self.recovery_previous=None
        source=fit['center_source'] if fit else None
        changed=source is not None and self.last_output_source is not None and source!=self.last_output_source
        self.last_output_source=source
        return dict(fit=fit,chosen=chosen,attempts=attempts,path=path,existing_circle_supported=classic_supported,
                    recovery_supported=fit is not None and not classic_supported,source_changed=changed)
