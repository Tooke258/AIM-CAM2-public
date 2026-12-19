"""Short-lived shape initialization; every returned point uses current pixels.

This recovery path cannot overrule an ambiguous baseline or replace a supported
baseline center. No previous fit is emitted without new signed edge evidence.
"""
import time
import cv2
import numpy as np
from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse
from scale_guided_boundary import scale_compatible, reference_radius_range
from trough_width_reference import local_trough_width


class BoundaryContinuation:
    def __init__(self, max_age_s=.2,circle_refiner=None,numerics=None):
        self.max_age_s=max_age_s
        self.previous=None
        self.circle=refine_support_circle if circle_refiner is None else circle_refiner
        self.numerics=numerics

    def remember(self,t,fit,coarse,reference):
        width=local_trough_width(reference,fit['center'])
        if width is not None:
            self.previous=dict(t=t,ellipse=fit['ellipse'],coarse=coarse['center'],width=width)

    def recover(self,gray,t,coarse,reference,model,coverage_reference=None):
        started=time.perf_counter();previous=self.previous;attempts=[]
        def result(fit,reason):return fit,dict(reason=reason,attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
        if previous is None or not 0<t-previous['t']<=self.max_age_s:return result(None,'no_recent_supported_shape')
        width=local_trough_width(reference,coarse['center'])
        if width is None:return result(None,'trough_width_unavailable')
        ratio=width/previous['width']
        if not .9<=ratio<=1.1:return result(None,'shape_scale_change_too_large')
        delta=np.asarray(coarse['center'])-previous['coarse']
        diameters=np.asarray(previous['ellipse']['diameters'])*ratio
        if np.linalg.norm(delta)>2*max(diameters):return result(None,'shape_displacement_too_large')
        center=np.asarray(previous['ellipse']['center'])+delta
        initial=dict(center=center.tolist(),diameters=diameters.tolist(),angle_deg=previous['ellipse']['angle_deg'])
        bounds=reference_radius_range(width,model);accepted=[]
        for dx,dy in [(0,0),(-2,0),(2,0),(0,-2),(0,2)]:
            seed=center+[dx,dy]
            for family in ['circle','ellipse']:
                if family=='circle':
                    # A previous non-circular shape must not be silently made circular.
                    if max(diameters)-min(diameters)>2:continue
                    fit,reason=self.circle(gray,seed,bounds,support_ring_radius=float(np.mean(diameters)/2),
                        angular_policy='balanced',gradient_policy='outward')
                    if fit and fit['center']:
                        radius=fit['candidates'][0]['support_ring_radius']
                        fit['ellipse']=dict(center=fit['center'],diameters=[2*radius]*2,angle_deg=0.)
                else:
                    fit,reason=refine_support_ellipse(gray,seed,bounds,initial_ellipse=dict(initial,center=seed.tolist()),continuation_only=True,numerics=self.numerics)
                row=dict(offset=[dx,dy],family=family,reason=reason)
                if fit and fit['center']:
                    check=scale_compatible(fit['ellipse'],reference,model,coverage_reference)
                    row.update(center=fit['center'],scale_check=check)
                    if check['consistent'] and np.linalg.norm(np.asarray(fit['center'])-coarse['center'])<=12:
                        e=fit['ellipse'];theta=np.arange(128,dtype=np.float32)*(2*np.pi/128)
                        u,v=np.cos(theta),np.sin(theta);angle=np.deg2rad(e['angle_deg']);co,si=np.cos(angle),np.sin(angle)
                        a,b=np.asarray(e['diameters'])/2;cx,cy=e['center']
                        bx=cx+a*u*co-b*v*si;by=cy+a*u*si+b*v*co
                        nx=u/a*co-v/b*si;ny=u/a*si+v/b*co;norm=np.hypot(nx,ny);nx/=norm;ny/=norm
                        inner=cv2.remap(gray,(bx-4*nx).astype(np.float32)[:,None],(by-4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
                        outer=cv2.remap(gray,(bx+4*nx).astype(np.float32)[:,None],(by+4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
                        contrast=outer-inner
                        if np.median(contrast)>=8 and np.mean(contrast>=8)>=.6:
                            c=fit['candidates'][0];score=c['coverage']-.08*c['radial_residual_p95']+.001*min(float(np.median(contrast)),160)
                            accepted.append(dict(fit,geometry_family=family,recovery_score=score))
                        else:row['reason']='weak_outward_contrast'
                attempts.append(row)
        if not accepted:return result(None,'no_current_continuation_support')
        accepted.sort(key=lambda f:-f['recovery_score']);best=accepted[0]
        competing=[f for f in accepted if f['recovery_score']>=best['recovery_score']-.04]
        spread=max(float(np.linalg.norm(np.asarray(f['center'])-best['center'])) for f in competing)
        if spread>2:return result(None,'ambiguous_current_continuation')
        return result(dict(best,center_source='current_edge_shape_continuation',measurement_valid=False,prediction_used=False),'provisional_current_continuation')
