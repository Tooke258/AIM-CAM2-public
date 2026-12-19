"""Closed polar edge paths propose ellipses; original fine gates decide acceptance.

Broad radial acquisition avoids requiring 55% of ridges in a +/-2.5 px ring
before fitting can start. DP output is never directly a measurement.
"""
import time
import cv2
import numpy as np
from refine_support_ellipse import refine_support_ellipse,ellipse_residual,model as ellipse_state
from scale_guided_boundary import reference_radius_range,scale_compatible
from trough_width_reference import local_trough_width


def closed_paths(reward, max_step=3, penalty=.035):
    """Optimal closed paths for each fixed starting radius, no greedy chaining."""
    angles,n=reward.shape
    dp=np.full((n,n),-1e6,np.float32);np.fill_diagonal(dp,reward[0])
    predecessor=np.empty((angles,n,n),np.int16)
    for a in range(1,angles):
        best=np.full_like(dp,-1e6);arg=np.zeros_like(dp,dtype=np.int16)
        for delta in range(-max_step,max_step+1):
            dest=np.arange(max(0,delta),min(n,n+delta));src=dest-delta
            score=dp[:,src]-penalty*delta*delta
            better=score>best[:,dest]
            best[:,dest]=np.where(better,score,best[:,dest])
            arg[:,dest]=np.where(better,src[None,:],arg[:,dest])
        dp=best+reward[a][None,:];predecessor[a]=arg
    outputs=[]
    for start in range(n):
        ends=np.arange(max(0,start-max_step),min(n,start+max_step+1))
        scores=dp[start,ends]-penalty*(ends-start)**2
        end=int(ends[np.argmax(scores)]);path=np.empty(angles,np.int16);path[-1]=end
        for a in range(angles-1,0,-1):path[a-1]=predecessor[a,start,path[a]]
        outputs.append((float(scores.max()/angles),path))
    return sorted(outputs,key=lambda p:-p[0])


def propose_ellipses(gray,coarse_center,width,scale_model):
    center=np.asarray(coarse_center,float)
    intervals=np.asarray(scale_model['normalized_diameter_intervals'])*width/2
    low=max(6.,float(intervals[:,0].min())-12);high=float(intervals[:,1].max())+12
    radii=np.arange(np.floor(low*2)/2,np.ceil(high*2)/2+.01,.5,dtype=np.float32)
    theta=np.arange(128,dtype=np.float32)*np.float32(2*np.pi/128);ux,uy=np.cos(theta),np.sin(theta)
    half=int(np.ceil(high+5));origin=np.maximum(0,np.floor(center).astype(int)-half)
    end=np.minimum(gray.shape[1::-1],np.ceil(center).astype(int)+half+1)
    patch=cv2.GaussianBlur(gray[origin[1]:end[1],origin[0]:end[0]],(3,3),.8)
    gx=cv2.Sobel(patch,cv2.CV_32F,1,0);gy=cv2.Sobel(patch,cv2.CV_32F,0,1)
    mx=(center[0]-origin[0]+ux[:,None]*radii).astype(np.float32);my=(center[1]-origin[1]+uy[:,None]*radii).astype(np.float32)
    a=cv2.remap(gx,mx,my,cv2.INTER_LINEAR);b=cv2.remap(gy,mx,my,cv2.INTER_LINEAR)
    signed=a*ux[:,None]+b*uy[:,None];alignment=signed/np.maximum(np.hypot(a,b),1)
    reward=np.clip(signed/100,-.2,1)*np.where(alignment>=.6,1.,.1)
    proposals=[]
    for score,path in closed_paths(reward.astype(np.float32)):
        r=radii[path];points=np.column_stack((center[0]+ux*r,center[1]+uy*r)).astype(np.float32)
        try:rect=cv2.fitEllipseAMS(points.reshape(-1,1,2));state=ellipse_state(rect)
        except cv2.error:continue
        if not np.isfinite(state).all() or np.min(state[2:4])<=0:continue
        residual=float(np.quantile(ellipse_residual(points,state),.9))
        # Same 3 px proposal residual limit used by contour acquisition in the
        # existing ellipse refiner. Final 1.25 px inliers remain unchanged.
        if residual>3 or np.linalg.norm(state[:2]-center)>12:continue
        e=dict(center=state[:2].tolist(),diameters=(2*state[2:4]).tolist(),angle_deg=float(np.degrees(state[4])))
        if any(np.linalg.norm(state[:2]-q['ellipse']['center'])<.75 and np.max(np.abs(np.sort(2*state[2:4])-np.sort(q['ellipse']['diameters'])))<1 for q in proposals):continue
        proposals.append(dict(ellipse=e,path_score=score,path_residual_p90_px=residual))
        if len(proposals)==16:break
    return proposals


def refine_polar_boundary(gray,coarse_center,reference,scale_model,coverage_reference=None):
    started=time.perf_counter();attempts=[]
    def result(fit,reason):return fit,dict(reason=reason,attempts=attempts,milliseconds=(time.perf_counter()-started)*1000)
    width=local_trough_width(reference,coarse_center)
    if width is None:return result(None,'trough_width_unavailable')
    proposals=propose_ellipses(gray,coarse_center,width,scale_model);accepted=[]
    for p in proposals:
        e=p['ellipse'];initial_check=scale_compatible(e,reference,scale_model,coverage_reference)
        # Initial subpixel fitting is allowed inside the existing refiner's
        # envelope; only final scale is decisive, so no extra seed-size gate.
        diag={};fit,reason=refine_support_ellipse(gray,coarse_center,reference_radius_range(width,scale_model),
            initial_ellipse=e,continuation_only=True,diagnostics=diag)
        row=dict(proposal=p,initial_scale_check=initial_check,reason=reason,diagnostic=diag)
        if fit and fit['center']:
            check=scale_compatible(fit['ellipse'],reference,scale_model,coverage_reference)
            row.update(final_scale_check=check,center=fit['center'])
            if check['consistent'] and np.linalg.norm(np.asarray(fit['center'])-coarse_center)<=12:
                accepted.append(dict(fit,geometry_family='ellipse',center_source='current_polar_proposal_ellipse',measurement_valid=False,prediction_used=False))
        attempts.append(row)
    if not accepted:return result(None,'no_polar_supported_current_boundary')
    accepted.sort(key=lambda f:-f['candidates'][0]['score']);best=accepted[0]
    competitive=[f for f in accepted if f['candidates'][0]['score']>=best['candidates'][0]['score']-.04]
    if max(np.linalg.norm(np.asarray(f['center'])-best['center']) for f in competitive)>2:return result(None,'ambiguous_polar_boundaries')
    return result(best,'provisional_current_polar_boundary')
