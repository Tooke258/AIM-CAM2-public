"""Experimental current-image boundary bank; detector dimensions are not a ruler.

The global image lattice and independent radius envelope generate hypotheses.
Signed current gradients, existing geometry gates and independent scale still
decide acceptance. No history, manual center or prediction enters this module.
"""
import time
import cv2
import numpy as np
from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse
from scale_guided_boundary import scale_compatible, reference_radius_range
from trough_width_reference import local_trough_width


def bank_seeds(gray, center, width, model):
    center = np.asarray(center, float)
    lo, hi = np.asarray(model['normalized_diameter_intervals'], float).T * width / 2
    # Circle seeds span the area-equivalent radius interval; final ellipses are
    # checked against both original axis intervals, with no widened envelope.
    radii = np.linspace(float(np.sqrt(np.prod(lo))), float(np.sqrt(np.prod(hi))), 7)
    xs = np.arange(np.ceil((center[0]-14)/2)*2, center[0]+14.01, 2)
    ys = np.arange(np.ceil((center[1]-14)/2)*2, center[1]+14.01, 2)
    xx, yy, rr = np.meshgrid(xs, ys, radii, indexing='ij')
    states = np.column_stack((xx.ravel(), yy.ravel(), rr.ravel()))
    half = int(np.ceil(radii.max()+20))
    ox, oy = np.maximum(0, np.floor(center).astype(int)-half)
    ex, ey = np.minimum(gray.shape[1::-1], np.ceil(center).astype(int)+half+1)
    patch = cv2.GaussianBlur(gray[oy:ey, ox:ex], (3,3), .8)
    gx = cv2.Sobel(patch, cv2.CV_32F, 1,0)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0,1)
    theta = np.arange(128, dtype=np.float32)*(2*np.pi/128)
    ux, uy = np.cos(theta), np.sin(theta)
    mx = (states[:,0,None]-ox+states[:,2,None]*ux).astype(np.float32)
    my = (states[:,1,None]-oy+states[:,2,None]*uy).astype(np.float32)
    a = cv2.remap(gx,mx,my,cv2.INTER_LINEAR)
    b = cv2.remap(gy,mx,my,cv2.INTER_LINEAR)
    strength = a*ux+b*uy
    alignment = strength / np.maximum(np.hypot(a,b), 1)
    support = (strength >= 28) & (alignment >= .8)
    inside = cv2.remap(patch, mx-4*ux, my-4*uy, cv2.INTER_LINEAR).astype(float)
    outside = cv2.remap(patch, mx+4*ux, my+4*uy, cv2.INTER_LINEAR).astype(float)
    contrast = outside-inside
    # Proposal ranking only. A strong internal reflection cannot bypass the
    # downstream scale/geometry/ambiguity checks.
    score = support.mean(axis=1) + .001*np.minimum(np.median(contrast,axis=1),160)
    order = np.argsort(-score, kind='stable')
    chosen = []
    for index in order:
        state = states[index]
        if any(np.linalg.norm(state[:2]-old[:2])<2 and abs(state[2]-old[2])<1 for old in chosen): continue
        chosen.append(state)
        if len(chosen)==24: break
    return chosen, dict(proposal_count=len(states), best_rank_score=float(score[order[0]]))


def refine_radial_bank(gray, coarse_center, trough_frame, model,
                       adaptive_radius=True, coverage_reference=None):
    started=time.perf_counter(); center=np.asarray(coarse_center,float)
    width=local_trough_width(trough_frame, center)
    if width is None:return None,dict(reason='trough_width_unavailable',attempts=[],milliseconds=0.)
    seeds, bank=bank_seeds(gray,center,width,model)
    bounds=reference_radius_range(width,model); attempts=[]; accepted=[]
    for sx,sy,r in seeds:
        for family in ['circle','ellipse']:
            diag={}
            if family=='circle':
                fit,reason=refine_support_circle(gray,[sx,sy],bounds,support_ring_radius=r,
                    angular_policy='balanced',gradient_policy='outward',diagnostics=diag)
                if fit and fit['center']:
                    c=fit['candidates'][0];radius=c['support_ring_radius']
                    fit['ellipse']=dict(center=fit['center'],diameters=[2*radius]*2,angle_deg=0.)
            else:
                fit,reason=refine_support_ellipse(gray,[sx,sy],bounds,continuation_only=True,
                    initial_ellipse=dict(center=[sx,sy],diameters=[2*r]*2,angle_deg=0.), diagnostics=diag)
            row=dict(seed=[float(sx),float(sy),float(r)],family=family,reason=reason)
            if fit and fit['center']:
                e=fit['ellipse'];check=scale_compatible(e,trough_frame,model,coverage_reference)
                row.update(scale_check=check,center=fit['center'])
                if check['consistent'] and np.linalg.norm(np.asarray(fit['center'])-center)<=12:
                    theta=np.arange(128,dtype=np.float32)*(2*np.pi/128)
                    u,v=np.cos(theta),np.sin(theta);angle=np.deg2rad(e['angle_deg']);co,si=np.cos(angle),np.sin(angle)
                    ra,rb=np.asarray(e['diameters'])/2;cx,cy=e['center']
                    bx=cx+ra*u*co-rb*v*si;by=cy+ra*u*si+rb*v*co
                    nx=u/ra*co-v/rb*si;ny=u/ra*si+v/rb*co;norm=np.hypot(nx,ny);nx/=norm;ny/=norm
                    inner=cv2.remap(gray,(bx-4*nx).astype(np.float32)[:,None],(by-4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
                    outer=cv2.remap(gray,(bx+4*nx).astype(np.float32)[:,None],(by+4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
                    contrast=outer-inner
                    if np.median(contrast)>=8 and np.mean(contrast>=8)>=.6:
                        c=fit['candidates'][0]
                        common_score=c['coverage']-.08*c['radial_residual_p95']+.001*min(float(np.median(contrast)),160)
                        accepted.append(dict(fit,geometry_family=family,bank_score=common_score))
                    else:row['reason']='weak_outward_contrast'
            attempts.append(row)
    detail=dict(attempts=attempts,bank=bank,milliseconds=(time.perf_counter()-started)*1000)
    if not accepted:return None,dict(detail,reason='no_scale_supported_current_boundary')
    accepted.sort(key=lambda f:-f['bank_score']);best=accepted[0]
    competitive=[f for f in accepted if f['bank_score']>=best['bank_score']-.04]
    spread=max(float(np.linalg.norm(np.asarray(f['center'])-best['center'])) for f in competitive)
    detail.update(accepted_proposals=len(accepted),center_spread=spread)
    if spread>2:return None,dict(detail,reason='ambiguous_scale_supported_boundaries')
    return dict(best,center_source='experimental_current_radial_bank',measurement_valid=False),dict(detail,reason='provisional_current_boundary')
