"""Outer-edge first scheduling; pseudo mapping is called only after outer failure.

Current-pixel local refinement never renews the full-search anchor's lifetime.
The pseudo route owns separate state and cannot initialize an outer anchor.
All packets remain unqualified image observations, not physical measurements.
"""
from copy import deepcopy
from dataclasses import dataclass
import math
import time
import cv2
import numpy as np
from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse
from scale_guided_boundary import scale_compatible,refine_scale_guided
from trough_width_reference import local_trough_width
from pseudo_boundary_continuation import PseudoBoundaryContinuation
from pseudo_boundary_detector import detect_pseudo_boundary
from fit_pseudo_outer_mapping import predict_mapping
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage
from boundary_continuation import BoundaryContinuation

OUTER_POLICIES=('baseline','local-pseudo','pseudo-only','pseudo-first','pseudo-first-trusted','pseudo-local-first')


class FullOuterSearch:
    def __init__(self,model,coverage,circle_refiner=None,numerics=None):self.model=model;self.coverage=coverage;self.circle=circle_refiner;self.numerics=numerics;self.frame_cache={}
    def begin_frame(self,gray,reference):self.gray=gray;self.reference=reference;self.frame_cache={}
    def coverage_provider(self):
        if 'coverage' not in self.frame_cache:
            ends=detect_trough_ends(self.gray,self.reference)
            self.frame_cache['coverage']=ImageChartFrameCoverage(self.coverage,ends) if ends['valid'] else None
        return self.frame_cache['coverage']
    def __call__(self,gray,coarse,reference):
        fit,detail=refine_scale_guided(gray,coarse['center'],reference,self.model,circle_refiner=self.circle)
        outside=any(a.get('scale_check',{}).get('reason')=='outside_reviewed_scale_coverage' for a in detail.get('attempts',[]))
        if fit is None and detail['reason']=='no_scale_supported_current_boundary' and outside:
            coverage=self.coverage_provider()
            if coverage is not None:fit,detail=refine_scale_guided(gray,coarse['center'],reference,self.model,circle_refiner=self.circle,coverage_reference=coverage)
        return fit,detail
    def recover(self,gray,t,coarse,reference,anchor):
        if anchor is None:return None,dict(reason='no_recent_supported_shape')
        history=BoundaryContinuation(circle_refiner=self.circle,numerics=self.numerics);history.previous=deepcopy(anchor)
        return history.recover(gray,t,coarse,reference,self.model,self.coverage_provider())


@dataclass(frozen=True)
class LocalGatePolicy:
    """Opt-in research gates. Defaults retain the reviewed scheduling policy."""
    center_spread_px:float=2.
    minimum_seed_successes:int=3
    circle_diameter_difference_px:float=2.

    def __post_init__(self):
        if not np.isfinite(self.center_spread_px) or self.center_spread_px<=0:raise ValueError('Invalid center spread')
        if self.minimum_seed_successes not in (2,3):raise ValueError('Two or three seed successes required')
        if not np.isfinite(self.circle_diameter_difference_px) or self.circle_diameter_difference_px<0:raise ValueError('Invalid circle gate')


class OuterLocalRefiner:
    def __init__(self,scale_model,circle_refiner=None,numerics=None,max_anchor_age_s=.2,allow_ellipse=False,require_consensus=True,width_numerics=None,gate_policy=None):
        self.model=scale_model;self.circle=refine_support_circle if circle_refiner is None else circle_refiner
        self.numerics=numerics;self.max_age=max_anchor_age_s;self.previous=None
        self.allow_ellipse=allow_ellipse;self.require_consensus=require_consensus
        self.width_numerics=width_numerics
        self.gates=LocalGatePolicy() if gate_policy is None else gate_policy

    def reset(self):self.previous=None

    def remember(self,t,fit,coarse,reference):
        if fit.get('geometry_family') not in ('circle','ellipse'):raise ValueError('Outer anchor requires direct circle/ellipse')
        width=local_trough_width(reference,fit['center'])
        if width is not None:self.previous=dict(t=t,ellipse=deepcopy(fit['ellipse']),coarse=list(coarse['center']),width=width)

    def recover(self,gray,t,coarse,reference,coverage_provider=None):
        p=self.previous
        if p is None or not 0<t-p['t']<=self.max_age:return None,dict(reason='outer_anchor_missing_or_expired')
        width_provider=self.width_numerics.prepare_width(reference) if self.width_numerics is not None else None
        width=local_trough_width(reference,coarse['center']) if width_provider is None else width_provider(coarse['center'])
        if width is None:return None,dict(reason='trough_width_unavailable')
        ratio=width/p['width']
        if not .9<=ratio<=1.1:return None,dict(reason='outer_scale_change_too_large')
        diameters=np.asarray(p['ellipse']['diameters'])*ratio;delta=np.asarray(coarse['center'])-p['coarse']
        if np.linalg.norm(delta)>2*max(diameters):return None,dict(reason='outer_displacement_too_large')
        seed=np.asarray(p['ellipse']['center'])+delta
        if max(diameters)-min(diameters)<=self.gates.circle_diameter_difference_px:
            radius=float(np.mean(diameters)/2)
            if not 32<=radius<=62:return None,dict(reason='unsupported_scale_for_refiner')
            fit,reason=self.circle(gray,seed,(32,62),support_ring_radius=radius,angular_policy='balanced',gradient_policy='absolute')
            if fit and fit['center']:
                r=fit['candidates'][0]['support_ring_radius'];fit=dict(fit,ellipse=dict(center=fit['center'],diameters=[2*r,2*r],angle_deg=0.),geometry_family='circle')
        else:
            if not self.allow_ellipse:return None,dict(reason='outer_ellipse_requires_full_search')
            e=dict(center=seed.tolist(),diameters=diameters.tolist(),angle_deg=p['ellipse']['angle_deg'])
            fit,reason=refine_support_ellipse(gray,seed,(32,62),initial_ellipse=e,continuation_only=True,numerics=self.numerics)
            if fit:fit=dict(fit,geometry_family='ellipse')
        if fit is None or fit['center'] is None:return None,dict(reason=reason)
        def supported(candidate):
            coverage=None
            if not self.model['center_x_coverage'][0]<=candidate['center'][0]<=self.model['center_x_coverage'][1] and coverage_provider is not None:coverage=coverage_provider()
            check=scale_compatible(candidate['ellipse'],reference,self.model,coverage,width_provider=width_provider)
            if not check['consistent']:return False,dict(reason=check['reason'],scale_check=check)
            if np.linalg.norm(np.asarray(candidate['center'])-coarse['center'])>12:return False,dict(reason='outer_coarse_association_gate')
            e=candidate['ellipse'];theta=np.arange(128,dtype=np.float32)*np.float32(2*np.pi/128)
            ct,st=np.cos(theta),np.sin(theta);a,b=np.asarray(e['diameters'])/2;angle=math.radians(e['angle_deg']);co,si=math.cos(angle),math.sin(angle);cx,cy=e['center']
            bx=cx+a*ct*co-b*st*si;by=cy+a*ct*si+b*st*co
            nx=ct/a*co-st/b*si;ny=ct/a*si+st/b*co;length=np.hypot(nx,ny);nx/=length;ny/=length
            inside=cv2.remap(gray,(bx-4*nx).astype(np.float32)[:,None],(by-4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
            outside=cv2.remap(gray,(bx+4*nx).astype(np.float32)[:,None],(by+4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
            contrast=outside-inside
            if np.median(contrast)<8 or np.mean(contrast>=8)<.6:return False,dict(reason='weak_outer_current_contrast')
            return True,dict(reason='current_outer_scale_and_contrast',scale_check=check)
        valid,check=supported(fit)
        if not valid:return None,check
        consensus=None
        if self.require_consensus and fit['geometry_family']=='circle':
            # Test the local basin at +/- one pixel, retaining the same shape
            # hint. This is initialization sensitivity, not independent truth.
            candidates=[fit]
            batched=(self.circle.batch(gray,[seed+[-1.,0.],seed+[1.,0.]],radius_range=(32,62),support_ring_radius=radius,angular_policy='balanced',gradient_policy='absolute') if hasattr(self.circle,'batch') else None)
            for index,dx in enumerate([-1.,1.]):
                second,reason=(batched[index] if batched is not None else self.circle(gray,seed+[dx,0.],(32,62),support_ring_radius=radius,angular_policy='balanced',gradient_policy='absolute'))
                if second is None or second['center'] is None:
                    if self.gates.minimum_seed_successes==3:return None,dict(reason='outer_local_perturbation_failed',offset_x=dx,local_reason=reason)
                    continue
                r=second['candidates'][0]['support_ring_radius'];second=dict(second,ellipse=dict(center=second['center'],diameters=[2*r,2*r],angle_deg=0.),geometry_family='circle')
                valid,second_check=supported(second)
                if not valid:return None,dict(reason='outer_local_perturbation_rejected',local_check=second_check)
                candidates.append(second)
                consensus=max(float(np.linalg.norm(np.asarray(a['center'])-b['center'])) for a in candidates for b in candidates)
                if consensus>self.gates.center_spread_px:return None,dict(reason='ambiguous_outer_local_seeds',center_spread_px=consensus)
            if len(candidates)<self.gates.minimum_seed_successes:return None,dict(reason='outer_local_perturbation_failed',successful_seeds=len(candidates))
            fit=max(candidates,key=lambda c:c['candidates'][0]['score'])
        return dict(fit,center_source='current_outer_local_refinement',measurement_valid=False,prediction_used=False),dict(reason='provisional_outer_local',anchor_age_s=t-p['t'],scale_check=check,local_seed_center_spread_px=consensus)


class PseudoMappedFallback:
    def __init__(self,envelope,mapping,geometry,numerics=None):
        self.envelope=envelope;self.mapping=mapping;self.geometry=geometry
        self.local=PseudoBoundaryContinuation(numerics=numerics)

    def reset(self):self.local.previous=None;self.local.profile.previous=None

    def __call__(self,gray,t,coarse,reference,mode='auto'):
        if mode not in ('auto','local','full'):raise ValueError('Invalid pseudo search mode')
        if mode=='full':fit=None;detail=dict(reason='local_not_requested');source='pseudo_full'
        else:fit,detail=self.local.recover(t,gray,coarse,reference,self.envelope);source='pseudo_local'
        if fit is None and mode!='local':
            fit,detail=detect_pseudo_boundary(gray,coarse,reference,self.envelope);source='pseudo_full'
            if fit:self.local.remember(t,gray,fit,coarse,reference)
        if fit is None:return None,dict(reason=detail['reason'],search_source=source)
        feature=self.geometry.ellipse(fit['ellipse'],batch_rays=True);xy=np.asarray(feature['normalized_xy']);size=feature['angular_radius_proxy_rad'];bounds=np.asarray(self.mapping['normalized_xy_bounds'])
        outside=not bool(np.all(xy>=bounds[:,0]) and np.all(xy<=bounds[:,1]) and self.mapping['angular_radius_proxy_bounds_rad'][0]<=size<=self.mapping['angular_radius_proxy_bounds_rad'][1])
        mapped=predict_mapping(self.mapping,xy);center=self.geometry.bearing.camera.project([*mapped,1.]).tolist()
        return dict(center=center,ellipse=None,geometry_family='mapped_internal_reflection',observed_pseudo_ellipse=fit['ellipse'],mapping_outside_empirical_box=outside,measurement_valid=False,prediction_used=False),dict(reason='provisional_pseudo_mapped_fallback',search_source=source,pseudo_reason=detail['reason'])


class OuterFirstTracker:
    def __init__(self,local_refiner,full_search,pseudo_fallback=None,outer_recovery=None,outer_policy='baseline',yolo_fallback=False):
        if outer_policy not in OUTER_POLICIES:raise ValueError('Invalid outer scheduling policy')
        self.outer_policy=outer_policy;self.yolo_fallback=yolo_fallback
        self.local=local_refiner;self.full=full_search;self.pseudo=pseudo_fallback;self.recovery=outer_recovery;self.last_t=None;self.was_pseudo=False

    def step(self,gray,t,coarse,reference,coverage_provider=None):
        if not np.isfinite(t) or self.last_t is not None and t<=self.last_t:raise ValueError('Strictly increasing frame times required')
        self.last_t=t;start=time.perf_counter();times=dict(local_ms=0.,full_ms=0.,recovery_ms=0.,pseudo_ms=0.);attempts={}
        def packet(fit,source):
            times['step_ms']=(time.perf_counter()-start)*1000
            quality=('coarse_yolo' if source=='YOLO_CENTER' else 'mapped_extrapolated' if fit and fit.get('mapping_outside_empirical_box') else 'mapped' if source=='PSEUDO_MAPPED' else 'outer' if source.startswith('OUTER_') else 'none')
            return dict(fit=fit,source=source,center=fit['center'] if fit else None,attempts=attempts,times_ms=times,outer_policy=self.outer_policy,observation_quality=quality,measurement_valid=False,angle_valid=False,prediction_used=False)
        def coarse_packet():
            if coarse is None:return packet(None,'NO_OBSERVATION')
            if not self.yolo_fallback:return packet(None,'COARSE_ONLY')
            # Only the selected current-frame detector box is eligible. No
            # historical center, pseudo mapping or scale reference is used.
            try:box=np.asarray(coarse.get('box'),dtype=float)
            except (ValueError,TypeError):box=np.empty(0)
            if box.shape!=(4,) or not np.all(np.isfinite(box)) or np.any(box[2:]<=box[:2]):
                attempts['yolo']=dict(reason='invalid_current_detector_box');return packet(None,'COARSE_ONLY')
            center=(box[:2]+box[2:])/2
            if np.any(center<0) or np.any(center>=np.asarray(gray.shape[1::-1])):
                attempts['yolo']=dict(reason='detector_center_outside_image');return packet(None,'COARSE_ONLY')
            attempts['yolo']=dict(reason='current_associated_box_center',confidence=coarse.get('confidence'))
            return packet(dict(center=center.tolist(),ellipse=None,geometry_family='detector_box_center',detector_box_xyxy=box.tolist(),center_source='current_associated_yolo_box',measurement_valid=False,prediction_used=False),'YOLO_CENTER')
        def pseudo_attempt(mode='auto'):
            now=time.perf_counter();candidate,info=(self.pseudo(gray,t,coarse,reference) if mode=='auto' else self.pseudo(gray,t,coarse,reference,mode=mode));times['pseudo_ms']+=(time.perf_counter()-now)*1000;attempts['pseudo_local' if mode=='local' else 'pseudo']=info
            return candidate
        if coarse is None or not reference.get('valid',False):return coarse_packet()
        if self.outer_policy=='pseudo-only':
            fit=None;attempts['routing']=dict(reason='all_outer_search_disabled')
        else:
            now=time.perf_counter();fit,detail=self.local.recover(gray,t,coarse,reference,coverage_provider);times['local_ms']=(time.perf_counter()-now)*1000;attempts['local']=detail
        if fit is not None:
            if self.was_pseudo and self.pseudo:self.pseudo.reset()
            self.was_pseudo=False;return packet(fit,'OUTER_LOCAL')
        pseudo_first=self.outer_policy in ('pseudo-first','pseudo-first-trusted')
        pseudo_local_first=self.outer_policy=='pseudo-local-first'
        if (pseudo_first or pseudo_local_first) and self.pseudo is not None:
            fit=pseudo_attempt('local' if pseudo_local_first else 'auto')
            rejected=fit is not None and self.outer_policy=='pseudo-first-trusted' and fit.get('mapping_outside_empirical_box',False)
            if rejected:attempts['pseudo']['rejected_for_output']='mapping_outside_empirical_box'
            if fit is not None and not rejected:self.was_pseudo=True;return packet(fit,'PSEUDO_MAPPED')
        # Opt-in bypass permits bootstrap only until a direct anchor exists.
        # Expired anchors stay expired; pseudo observations cannot renew them.
        run_full=self.outer_policy=='baseline' or pseudo_first or pseudo_local_first or self.outer_policy=='local-pseudo' and self.local.previous is None
        if run_full:
            now=time.perf_counter();fit,detail=self.full(gray,coarse,reference);times['full_ms']=(time.perf_counter()-now)*1000;attempts['full']=detail
            if fit is not None:
                self.local.remember(t,fit,coarse,reference)
                if self.was_pseudo and self.pseudo:self.pseudo.reset()
                self.was_pseudo=False;return packet(fit,'OUTER_LIMITED' if detail.get('search_scope')=='limited' else 'OUTER_FULL')
            ambiguous='ambigu' in detail['reason'] or 'multiple_supported' in detail['reason']
            if (self.outer_policy=='baseline' or pseudo_first or pseudo_local_first) and self.recovery is not None and not ambiguous:
                now=time.perf_counter();fit,detail=self.recovery(gray,t,coarse,reference,self.local.previous);times['recovery_ms']=(time.perf_counter()-now)*1000;attempts['recovery']=detail
                if fit is not None:
                    if self.was_pseudo and self.pseudo:self.pseudo.reset()
                    self.was_pseudo=False;return packet(fit,'OUTER_RECOVERY')
        elif self.outer_policy=='local-pseudo':attempts['routing']=dict(reason='full_and_recovery_skipped_after_bootstrap')
        if self.pseudo is not None and not pseudo_first:
            fit=pseudo_attempt('full' if pseudo_local_first else 'auto')
            if fit is not None:self.was_pseudo=True;return packet(fit,'PSEUDO_MAPPED')
        return coarse_packet()
