"""Current-side-pair coarse gating and registered fine association, opt-in only."""
import numpy as np
from observation_association import associate_candidates
from scale_guided_boundary import refine_scale_guided
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage


def filter_to_current_strip(candidates,reference):
    kept=[];rejected=[];unknown=[]
    for candidate in candidates:
        point=np.asarray(candidate['center'],float)
        if point.shape!=(2,) or not np.isfinite(point).all():raise ValueError('Finite coarse center required')
        x,y=point
        supported=reference.get('valid',False) and reference['x_coverage'][0]<=x<=reference['x_coverage'][1]
        if supported and 'x_support_intervals' in reference:
            supported=any(lo<=x<=hi for lo,hi in reference['x_support_intervals'])
        if not supported:
            kept.append(candidate);unknown.append(candidate);continue
        top=float(np.polyval(reference['top']['coefficients'],x));bottom=float(np.polyval(reference['bottom']['coefficients'],x))
        if not np.isfinite([top,bottom]).all() or bottom<=top:
            kept.append(candidate);unknown.append(candidate);continue
        if top<=y<=bottom:kept.append(candidate)
        else:rejected.append(dict(candidate=candidate,reason='outside_current_supported_side_pair',top=top,bottom=bottom))
    return kept,dict(input_candidates=len(candidates),kept_candidates=len(kept),rejected=rejected,
        geometry_unknown_candidates=len(unknown),method='current_independent_side_pair_no_centerline_margin')


def associate_scene_candidates(gray,candidates,reference,scale_model,coverage_model,refiner=refine_scale_guided):
    kept,gate=filter_to_current_strip(candidates,reference);cache={};registered_attempts=[]
    def refine_current(gray,seed,strip,model,adaptive_radius=False):
        fit,detail=refiner(gray,seed,strip,model,adaptive_radius=adaptive_radius)
        outside=any(a.get('scale_check',{}).get('reason')=='outside_reviewed_scale_coverage' for a in detail.get('attempts',[]))
        if fit is None and detail['reason']=='no_scale_supported_current_boundary' and outside:
            if 'ends' not in cache:cache['ends']=detect_trough_ends(gray,strip)
            if cache['ends']['valid']:
                fit,detail=refiner(gray,seed,strip,model,adaptive_radius=adaptive_radius,
                    coverage_reference=ImageChartFrameCoverage(coverage_model,cache['ends']))
                registered_attempts.append(dict(seed=list(seed),reason=detail['reason']))
        return fit,detail
    fit,detail=associate_candidates(gray,kept,reference,scale_model,refiner=refine_current)
    return fit,dict(detail,scene_gate=gate,registered_attempts=registered_attempts)
