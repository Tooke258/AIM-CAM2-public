"""Opt-in weak-edge recovery with threshold and seed stability, no temporal fill.

Only current signed circles are considered. Independent size, contrast, gap,
conditioning and ambiguity gates remain inside the established fine search.
"""
from functools import partial
import time
import cv2
import numpy as np
from refine_support_circle import refine_support_circle
from scale_guided_boundary import refine_scale_guided


def refine_weak_boundary(gray,coarse_center,reference,scale_model,coverage_reference=None):
    started=time.perf_counter();attempts=[]
    def result(fit,reason):return fit,dict(reason=reason,attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    def fit_at(center,minimum):
        fit,detail=refine_scale_guided(gray,center,reference,scale_model,adaptive_radius=True,circle_gradient='outward',
            circle_refiner=partial(refine_support_circle,minimum_strength=minimum),coverage_reference=coverage_reference)
        attempts.append(dict(seed=np.asarray(center).tolist(),minimum_strength=minimum,reason=detail['reason'],
            center=fit['center'] if fit else None,geometry_family=fit['geometry_family'] if fit else None))
        return fit
    high=fit_at(coarse_center,20.)
    if high is None or high['geometry_family']!='circle':return result(None,'no_stable_weak_circle')
    low=fit_at(coarse_center,16.)
    if low is None or low['geometry_family']!='circle':return result(None,'no_stable_weak_circle')
    hc=high['candidates'][0];lc=low['candidates'][0]
    if np.linalg.norm(np.asarray(high['center'])-low['center'])>1 or abs(hc['support_ring_radius']-lc['support_ring_radius'])>1:
        return result(None,'weak_threshold_branch_switch')
    if min(hc['coverage'],lc['coverage'])<.65:return result(None,'insufficient_weak_coverage')
    variants=[high,low]
    for offset in [(-2,0),(2,0),(0,-2),(0,2)]:
        fit=fit_at(np.asarray(coarse_center)+offset,20.)
        if fit is None or fit['geometry_family']!='circle':return result(None,'weak_seed_acceptance_flip')
        variants.append(fit)
    span=max(float(np.linalg.norm(np.asarray(a['center'])-b['center'])) for a in variants for b in variants)
    if span>1.5:return result(None,'weak_seed_center_instability')
    # Retain a substantial strong-ridge anchor at the high-threshold result;
    # weak support alone must not create a geometric observation.
    cx,cy=high['center'];r=hc['support_ring_radius'];half=int(np.ceil(r+6))
    ox,oy=np.maximum(0,np.floor([cx,cy]).astype(int)-half);ex,ey=np.minimum(gray.shape[1::-1],np.ceil([cx,cy]).astype(int)+half+1)
    patch=cv2.GaussianBlur(gray[oy:ey,ox:ex],(3,3),.8);gx=cv2.Sobel(patch,cv2.CV_32F,1,0);gy=cv2.Sobel(patch,cv2.CV_32F,0,1)
    theta=np.arange(128,dtype=np.float32)*np.float32(2*np.pi/128);ux,uy=np.cos(theta),np.sin(theta);offsets=np.arange(-1.25,1.26,.25,dtype=np.float32)
    mx=(cx-ox+ux[:,None]*(r+offsets)).astype(np.float32);my=(cy-oy+uy[:,None]*(r+offsets)).astype(np.float32)
    a=cv2.remap(gx,mx,my,cv2.INTER_LINEAR);b=cv2.remap(gy,mx,my,cv2.INTER_LINEAR);signed=a*ux[:,None]+b*uy[:,None]
    aligned=signed/np.maximum(np.hypot(a,b),1)>=.8
    strong=float(np.mean(np.any((signed>=28)&aligned,axis=1)))
    if strong<.35:return result(None,'insufficient_strong_edge_anchor')
    high=dict(high,center_source='experimental_weak_edge_stable_circle',measurement_valid=False,prediction_used=False,
        weak_edge_quality=dict(threshold_center_span_px=span,strong_angle_fraction=strong,seed_perturbation_px=2))
    return result(high,'provisional_stable_weak_boundary')
