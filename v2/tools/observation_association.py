"""Resolve coarse proposals only through unique current-image fine consensus.

No highest-confidence-box shortcut or temporal fill. Independent scale gates stay
inside the refiner. An unresolved fine ambiguity vetoes object association.
"""
import time
import numpy as np
from scale_guided_boundary import refine_scale_guided


def associate_candidates(gray,candidates,trough_frame,model,adaptive_radius=False,refiner=refine_scale_guided):
    started=time.perf_counter()
    if not candidates:return None,dict(reason='no_coarse_candidate',attempts=[],milliseconds=0.)
    accepted=[];attempts=[];unresolved=False
    for c in candidates:
        fit,diagnostic=refiner(gray,c['center'],trough_frame,model,adaptive_radius=adaptive_radius)
        attempts.append(dict(coarse_center=c['center'],coarse_confidence=c.get('confidence'),reason=diagnostic['reason'],
                             fine_center=fit['center'] if fit else None))
        if diagnostic['reason']=='ambiguous_scale_supported_boundaries':unresolved=True
        if fit:accepted.append(fit)
    elapsed=(time.perf_counter()-started)*1000
    if len(candidates)==1:
        return (accepted[0] if accepted else None),dict(diagnostic,coarse_attempts=attempts,milliseconds=elapsed)
    if unresolved:return None,dict(reason='unresolved_coarse_association',coarse_attempts=attempts,milliseconds=elapsed)
    if not accepted:return None,dict(reason='no_supported_coarse_association',coarse_attempts=attempts,milliseconds=elapsed)
    # Use complete pairwise diameter, not transitive single-link clustering.
    span=max(float(np.linalg.norm(np.asarray(a['center'])-b['center'])) for a in accepted for b in accepted)
    if span>2:return None,dict(reason='multiple_supported_objects',center_span_px=span,coarse_attempts=attempts,milliseconds=elapsed)
    best=max(accepted,key=lambda f:f['candidates'][0]['score'])
    return best,dict(reason='provisional_current_boundary',association='unique_fine_consensus',supported_coarse=len(accepted),
                     center_span_px=span,coarse_attempts=attempts,milliseconds=elapsed)
