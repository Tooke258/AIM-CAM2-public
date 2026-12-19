"""Provisional scale-guided current-image search, not qualified metrology.

The reference is derived exclusively from reviewed calibration-video edge points.
Do not enable physical validity flags from this experimental image-scale model.
"""
import time
import cv2
import numpy as np
from refine_support_ellipse import refine_support_ellipse
from refine_support_circle import refine_support_circle
from trough_width_reference import local_trough_width


def make_provisional_model(manual_fits):
    rows=manual_fits['calibration_candidates']
    if len(rows)<3 or any(r['role']!='calibration_review' for r in rows):raise ValueError('Need calibration-only manual scale candidates')
    values=np.array([r['diameter_to_width_ratios'] for r in rows])
    # Empirical sensitivity allowance only: diameter changes by twice an edge
    # displacement. The manual residual is NOT a calibrated uncertainty or CI.
    allowance=np.array([2*r['point_residual_p95_px']/r['local_trough_width_px'] for r in rows])
    return dict(format_version=1,kind='provisional_reviewed_scale_envelope',calibration_ids=[r['id'] for r in rows],
        normalized_diameter_intervals=np.column_stack(((values-allowance[:,None]).min(axis=0),(values+allowance[:,None]).max(axis=0))).tolist(),
        normalized_diameter_median=np.median(values,axis=0).tolist(),
        center_x_coverage=[min(r['ellipse']['center'][0] for r in rows),max(r['ellipse']['center'][0] for r in rows)],
        allowance_rule='global envelope of manual diameters/width +/- 2*manual point residual P95/width; sensitivity allowance, not confidence interval',
        real_scale_reference_qualified=False,measurement_valid=False,
        minimum_reference_count=len(rows),no_evaluation_samples_used=True)


def scale_compatible(ellipse,trough_frame,model,coverage_reference=None,width_provider=None):
    width=local_trough_width(trough_frame,ellipse['center']) if width_provider is None else width_provider(ellipse['center'])
    if width is None:return dict(consistent=False,reason='trough_width_unavailable')
    coverage=None
    if coverage_reference is not None:
        coverage=coverage_reference.evaluate(trough_frame,ellipse['center'])
        if not coverage['consistent']:return dict(consistent=False,reason=coverage['reason'],position_coverage=coverage)
    elif not model['center_x_coverage'][0]<=ellipse['center'][0]<=model['center_x_coverage'][1]:
        return dict(consistent=False,reason='outside_reviewed_scale_coverage')
    value=np.sort(np.asarray(ellipse['diameters']))/width;bounds=np.asarray(model['normalized_diameter_intervals'])
    accepted=bool(np.all(value>=bounds[:,0]) and np.all(value<=bounds[:,1]))
    result=dict(consistent=accepted,reason='provisional_scale_consistent' if accepted else 'scale_mismatch',
                local_width_px=width,normalized_diameters=value.tolist(),measurement_valid=False)
    if coverage is not None:result['position_coverage']=coverage
    return result


def reference_radius_range(width,model):
    bounds=np.asarray(model['normalized_diameter_intervals'],float)
    low=max(4,int(np.floor(width*bounds[:,0].min()/2))-3)
    high=max(low+1,int(np.ceil(width*bounds[:,1].max()/2))+3)
    return low,high


def refine_scale_guided(gray,coarse_center,trough_frame,model,adaptive_radius=False,circle_gradient='absolute',seed_policy='coarse',circle_refiner=None,coverage_reference=None,search_offsets=None,allow_ellipse=True,minimum_proposals=1):
    if circle_gradient not in ('absolute','outward'):raise ValueError('Unknown circle gradient policy')
    if seed_policy not in ('coarse','image_lattice'):raise ValueError('Unknown seed policy')
    started=time.perf_counter();width=local_trough_width(trough_frame,coarse_center);attempts=[]
    if width is None:return None,dict(reason='trough_width_unavailable',attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    center=np.asarray(coarse_center,float)
    anchor=center if seed_policy=='coarse' else np.floor(center/4+.5)*4
    if seed_policy=='image_lattice':
        # A fixed full-frame lattice decouples small detector changes from the
        # sampling grid and radius hint. Current fitted pixels and the original
        # detector-to-fine association gate still decide whether to accept.
        width=local_trough_width(trough_frame,anchor)
        if width is None:return None,dict(reason='trough_width_unavailable',attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    diameter=width*float(np.sqrt(np.prod(model['normalized_diameter_median'])))
    radius_range=reference_radius_range(width,model) if adaptive_radius else (32,62)
    if not radius_range[0]<=diameter/2<=radius_range[1]:
        return None,dict(reason='unsupported_scale_for_refiner',attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    proposals=[]
    offsets=sorted([(x,y) for x in [-8,-4,0,4,8] for y in [-8,-4,0,4,8]],key=lambda p:p[0]**2+p[1]**2)
    if search_offsets is not None:
        offsets=[tuple(map(float,p)) for p in search_offsets]
        if not offsets or len(set(offsets))!=len(offsets) or not np.isfinite(offsets).all() or np.max(np.abs(offsets))>8:raise ValueError('Invalid explicit search offsets')
    if not isinstance(minimum_proposals,int) or minimum_proposals<1:raise ValueError('Invalid proposal quorum')
    for family in (['circle','ellipse'] if allow_ellipse else ['circle']):
        batched=None
        if family=='circle' and hasattr(circle_refiner,'batch'):
            batched=circle_refiner.batch(gray,[anchor+offset for offset in offsets],radius_range=radius_range,support_ring_radius=diameter/2,angular_policy='balanced',gradient_policy=circle_gradient)
        if family=='ellipse' and getattr(circle_refiner,'parallel_ellipses',False):
            batched=circle_refiner.ellipse_batch(gray,[anchor+offset for offset in offsets],radius_range=radius_range,diameter=diameter)
        for seed_index,offset in enumerate(offsets):
            seed=anchor+offset;diagnostic={}
            if family=='circle':
                fit,reason=(batched[seed_index] if batched is not None else
                    (refine_support_circle if circle_refiner is None else circle_refiner)(gray,seed,radius_range,support_ring_radius=diameter/2,angular_policy='balanced',diagnostics=diagnostic,gradient_policy=circle_gradient))
                if fit and fit['center']:
                    radius=fit['candidates'][0]['support_ring_radius'];cx,cy=fit['center'];theta=np.arange(128,dtype=np.float32)*(2*np.pi/128)
                    inner=cv2.remap(gray,(cx+(radius-4)*np.cos(theta))[:,None],(cy+(radius-4)*np.sin(theta))[:,None],cv2.INTER_LINEAR).ravel().astype(float)
                    outer=cv2.remap(gray,(cx+(radius+4)*np.cos(theta))[:,None],(cy+(radius+4)*np.sin(theta))[:,None],cv2.INTER_LINEAR).ravel().astype(float)
                    contrast=outer-inner
                    if np.median(contrast)<8 or np.mean(contrast>=8)<.6:fit=None;reason='weak_outward_circle_contrast'
                    else:fit=dict(fit,ellipse=dict(center=fit['center'],diameters=[2*radius]*2,angle_deg=0.))
            else:
                initial=dict(center=seed.tolist(),diameters=[diameter,diameter],angle_deg=0.)
                fit,reason=(batched[seed_index] if batched is not None else refine_support_ellipse(gray,seed,radius_range,initial_ellipse=initial,continuation_only=True,diagnostics=diagnostic))
            entry=dict(offset=list(offset),family=family,reason=reason)
            if fit and fit['center']:
                check=(scale_compatible(fit['ellipse'],trough_frame,model) if coverage_reference is None else
                       scale_compatible(fit['ellipse'],trough_frame,model,coverage_reference));entry['scale_check']=check
                if check['consistent'] and np.linalg.norm(np.asarray(fit['center'])-center)<=12:
                    proposals.append(dict(fit,geometry_family=family))
            attempts.append(entry)
        # Prefer fewer geometric degrees of freedom when a current-image circle
        # has passed both independent scale and image-support checks.
        if proposals:break
    if not proposals:return None,dict(reason='no_scale_supported_current_boundary',attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    if len(proposals)<minimum_proposals:return None,dict(reason='insufficient_supported_seed_consensus',supported_seeds=len(proposals),attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    proposals.sort(key=lambda f:-f['candidates'][0]['score']);best=proposals[0];score=best['candidates'][0]['score']
    competing=[f for f in proposals if f['candidates'][0]['score']>=score-.04]
    if len(competing)<minimum_proposals:return None,dict(reason='insufficient_competing_seed_consensus',supported_seeds=len(proposals),competing_seeds=len(competing),attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    spread=max(np.linalg.norm(np.asarray(f['center'])-best['center']) for f in competing)
    if spread>2:return None,dict(reason='ambiguous_scale_supported_boundaries',center_spread=float(spread),attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    return dict(best,center_source='provisional_scale_guided_'+best['geometry_family'],measurement_valid=False),dict(reason='provisional_current_boundary',supported_seeds=len(proposals),attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
