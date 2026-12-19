"""Explicit optional post-refinement; failures retain the upstream observation."""
from copy import deepcopy
import time
import numpy as np
from edge_profile_polish import polish
from image_chart_coverage import ImageChartFrameCoverage
from scale_guided_boundary import scale_compatible
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends,image_strip_coordinate


def guarded_profile_polish(gray,base,coarse_center,scale_model,coverage_model,regressor,profile_scope=None):
    started=time.perf_counter();original=deepcopy(base)
    def keep(reason,**detail):return original,dict(applied=False,reason=reason,**detail,milliseconds=(time.perf_counter()-started)*1000)
    if base.get('center') is None:return keep('no_upstream_observation')
    if base.get('prediction_used',False):raise ValueError('Prediction cannot initialize a current-image polish')
    if base.get('reason')!='provisional_current_boundary':return keep('unsupported_upstream_preserved')
    if base.get('geometry_family')!='circle':return keep('noncircular_upstream_preserved')
    if coarse_center is None:return keep('current_coarse_unavailable')
    reference=None;ends=None
    if profile_scope is not None:
        bounds=np.asarray(profile_scope['q_image_coverage'],float)
        if profile_scope.get('kind')!='provisional_development_profile_scope' or profile_scope.get('extrapolation_allowed') is not False or bounds.shape!=(2,) or not np.isfinite(bounds).all() or not 0<=bounds[0]<bounds[1]<=1:
            raise ValueError('Invalid profile application scope')
        reference=detect_trough_strip(gray);ends=detect_trough_ends(gray,reference)
        coordinate=image_strip_coordinate(reference,ends,base['center'])
        if not coordinate['valid']:return keep('profile_scope_reference_unavailable')
        if not bounds[0]<=coordinate['q_image']<=bounds[1]:return keep('outside_development_profile_scope')
    fit,detail=polish(gray,base['ellipse'],regressor)
    if fit is None:return keep(detail['reason'],refinement=detail)
    if reference is None:reference=detect_trough_strip(gray)
    coverage=None
    if base.get('tracking_source')=='experimental_current_image_chart_recovery':
        if ends is None:ends=detect_trough_ends(gray,reference)
        coverage=ImageChartFrameCoverage(coverage_model,ends)
    check=scale_compatible(fit['ellipse'],reference,scale_model,coverage)
    if not check['consistent']:return keep(check['reason'],scale_check=check)
    if np.linalg.norm(np.asarray(fit['center'])-coarse_center)>12:return keep('profile_coarse_association')
    output=deepcopy(base);output.update(center=fit['center'],ellipse=fit['ellipse'],geometry_family=fit['geometry_family'],
        tracking_source='experimental_current_edge_profile_polish',measurement_valid=False)
    return output,dict(applied=True,reason='provisional_current_edge_profile_polish',scale_check=check,
        center_shift_px=float(np.linalg.norm(np.asarray(fit['center'])-base['center'])),milliseconds=(time.perf_counter()-started)*1000)
