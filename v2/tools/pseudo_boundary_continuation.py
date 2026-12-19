"""Experimental short-age continuation of an explicitly acquired pseudo boundary.

Only full current-image pseudo acquisition refreshes the anchor. Every fast
output requires new pixels, an independent current width and the frozen pseudo
scale envelope. No previous outer-edge observation or manual ellipse is a seed.
"""
from copy import deepcopy
import time
import numpy as np
from profile_boundary_continuation import ProfileBoundaryContinuation
from refine_support_ellipse import refine_support_ellipse
from trough_width_reference import local_trough_width


class PseudoBoundaryContinuation:
    def __init__(self,method='gradient',max_age_s=.2,numerics=None):
        if method not in ('gradient','profile') or not np.isfinite(max_age_s) or max_age_s<=0:raise ValueError('Invalid continuation policy')
        self.method=method;self.max_age_s=max_age_s;self.previous=None;self.numerics=numerics
        self.profile=ProfileBoundaryContinuation(max_age_s)

    def remember(self,t,gray,fit,coarse,reference):
        if fit.get('geometry_family')!='internal_reflection':raise ValueError('Explicit pseudo acquisition required')
        width=local_trough_width(reference,fit['center'])
        if width is None:return
        self.previous=dict(t=t,ellipse=deepcopy(fit['ellipse']),coarse=list(coarse['center']),width=width)
        if self.method=='profile':self.profile.remember(t,gray,fit,coarse,reference)

    def recover(self,t,gray,coarse,reference,envelope):
        started=time.perf_counter();detail={};p=self.previous
        def result(fit,reason):return fit,dict(detail,reason=reason,milliseconds=(time.perf_counter()-started)*1000)
        if p is None or not 0<t-p['t']<=self.max_age_s:return result(None,'no_recent_pseudo_anchor')
        if coarse is None:return result(None,'no_current_associated_detection')
        width=local_trough_width(reference,coarse['center'])
        if width is None:return result(None,'independent_width_unavailable')
        ratio=width/p['width'];delta=np.asarray(coarse['center'])-p['coarse']
        if not .9<=ratio<=1.1:return result(None,'pseudo_scale_change_too_large')
        diameters=np.asarray(p['ellipse']['diameters'])*ratio
        if np.linalg.norm(delta)>2*max(diameters):return result(None,'pseudo_displacement_too_large')
        detail['anchor_age_s']=t-p['t']
        if self.method=='profile':
            # Full pseudo acquisition already uses this independent width domain;
            # no outer-silhouette scale model is reused here.
            scale=dict(envelope,center_x_coverage=reference['x_coverage'])
            fit,info=self.profile.recover(t,gray,coarse,reference,scale)
            detail['profile']=info
            if fit is None:return result(None,info['reason'])
            fit=dict(fit,geometry_family='internal_reflection',center_source='current_pseudo_profile_registration')
            return result(fit,'current_pseudo_profile_candidate')
        initial=dict(center=(np.asarray(p['ellipse']['center'])+delta).tolist(),diameters=diameters.tolist(),angle_deg=p['ellipse']['angle_deg'])
        fit,reason=refine_support_ellipse(gray,initial['center'],tuple(envelope['radius_range_px']),initial_ellipse=initial,continuation_only=True,numerics=self.numerics)
        if fit is None or fit['center'] is None:return result(None,reason)
        accepted=[];bounds=np.asarray(envelope['normalized_diameter_intervals'])
        for candidate in fit['candidates']:
            w=local_trough_width(reference,candidate['center'])
            if w is None:continue
            shape=np.sort(candidate['ellipse']['diameters'])/w
            if np.all(shape>=bounds[:,0]) and np.all(shape<=bounds[:,1]) and np.linalg.norm(np.asarray(candidate['center'])-coarse['center'])<=12:accepted.append(candidate)
        if not accepted:return result(None,'no_current_pseudo_scale_candidate')
        accepted.sort(key=lambda c:-c['score']);best=accepted[0]
        if max(np.linalg.norm(np.asarray(c['center'])-best['center']) for c in accepted if c['score']>=best['score']-.04)>2:return result(None,'ambiguous_internal_reflection_candidates')
        return result(dict(center=best['center'],ellipse=best['ellipse'],candidates=accepted,geometry_family='internal_reflection',center_source='current_pseudo_signed_gradient',measurement_valid=False,prediction_used=False),'current_pseudo_gradient_candidate')
