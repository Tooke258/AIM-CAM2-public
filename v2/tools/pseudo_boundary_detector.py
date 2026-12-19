"""Explicit internal-reflection ellipse sensor, separate from sphere outer edge.

Only development manual pseudo ellipses set the shape envelope. Existing signed
current-image ellipse refinement supplies candidates; no manual center is a seed.
"""
import time
import numpy as np
from refine_support_ellipse import refine_support_ellipse
from trough_strip_reference import detect_trough_strip
from trough_width_reference import local_trough_width


def build_pseudo_envelope(calibration_pairs,gray_images):
    if not calibration_pairs or any(r['role']!='calibration_review' or not r['pair_available'] for r in calibration_pairs):raise ValueError('Development-only reviewed pairs required')
    if {r['pseudo_kind'] for r in calibration_pairs}!={'internal_reflection'}:raise ValueError('Single internal-reflection identity required')
    values=[];allowances=[]
    for r in calibration_pairs:
        ref=detect_trough_strip(gray_images[r['id']]);width=local_trough_width(ref,r['pseudo_ellipse']['center'])
        if width is None:raise ValueError('Independent development width missing')
        values.append(np.sort(r['pseudo_ellipse']['diameters'])/width)
        allowances.append(2*r['pseudo_detail']['point_residual_p95_px']/width)
    values=np.asarray(values);allowances=np.asarray(allowances)
    return dict(kind='reviewed_internal_reflection_scale',calibration_ids=[r['id'] for r in calibration_pairs],
        normalized_diameter_intervals=np.c_[(values-allowances[:,None]).min(axis=0),(values+allowances[:,None]).max(axis=0)].tolist(),
        normalized_diameter_median=np.median(values,axis=0).tolist(),
        radius_range_px=[32,62],radius_range_origin='unchanged prior full-contour diagnostic, fixed before new pseudo review',
        allowance_rule='diameter +/-2*manual radial P95 / current independent width; sensitivity not confidence interval',
        measurement_valid=False,applied_by_default=False)


def detect_pseudo_boundary(gray,coarse,reference,envelope):
    started=time.perf_counter();attempts=[]
    def result(fit,reason):return fit,dict(reason=reason,attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    fit,reason=refine_support_ellipse(gray,coarse['center'],tuple(envelope['radius_range_px']))
    if fit is None:return result(None,reason)
    accepted=[]
    # The existing fitter may report raw multi-boundary ambiguity. Explicit
    # internal-reflection scale can discriminate classes, but unresolved
    # same-class center alternatives still veto the result.
    for c in fit['candidates']:
        e=c['ellipse'];width=local_trough_width(reference,e['center'])
        if width is None:attempts.append(dict(reason='independent_width_unavailable'));continue
        value=np.sort(e['diameters'])/width;bounds=np.asarray(envelope['normalized_diameter_intervals'])
        matches=bool(np.all(value>=bounds[:,0]) and np.all(value<=bounds[:,1]))
        attempts.append(dict(center=e['center'],normalized_diameters=value.tolist(),scale_matches=matches))
        if matches and np.linalg.norm(np.asarray(e['center'])-coarse['center'])<=12:accepted.append(c)
    if not accepted:return result(None,'no_current_pseudo_scale_candidate')
    accepted.sort(key=lambda c:-c['score']);best=accepted[0];competitive=[c for c in accepted if c['score']>=best['score']-.04]
    if max(np.linalg.norm(np.asarray(c['center'])-best['center']) for c in competitive)>2:return result(None,'ambiguous_internal_reflection_candidates')
    return result(dict(center=best['center'],ellipse=best['ellipse'],geometry_family='internal_reflection',candidates=accepted,measurement_valid=False,prediction_used=False),'current_internal_reflection_candidate')
