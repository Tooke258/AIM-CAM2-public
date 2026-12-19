"""Short-age current-image profile registration, an unqualified recovery path.

Stored edge profiles initialize boundary identity, not positions to be held.
Current normalized profile matches and independently gated geometry are needed
for every output; recovered fits never extend the trusted template lifetime.
"""
import time
import cv2
import numpy as np
from scale_guided_boundary import scale_compatible
from trough_width_reference import local_trough_width

THETA=np.arange(128,dtype=np.float32)*np.float32(2*np.pi/128)
OFFSETS=np.arange(-8,8.01,.5,dtype=np.float32)
SHIFTS=np.arange(-5,5.01,.25,dtype=np.float32)


def boundary(e):
    a,b=np.asarray(e['diameters'])/2;angle=np.deg2rad(e['angle_deg']);co,si=np.cos(angle),np.sin(angle)
    u,v=np.cos(THETA),np.sin(THETA);cx,cy=e['center']
    bx=cx+a*u*co-b*v*si;by=cy+a*u*si+b*v*co
    nx=u/a*co-v/b*si;ny=u/a*si+v/b*co;norm=np.hypot(nx,ny)
    return bx,by,nx/norm,ny/norm


def sample(gray,e,offsets):
    bx,by,nx,ny=boundary(e)
    # Tangential averaging suppresses isolated compression/noise artifacts.
    values=[]
    for tangent in [-1.,0.,1.]:
        mx=(bx[:,None]+nx[:,None]*offsets-ny[:,None]*tangent).astype(np.float32)
        my=(by[:,None]+ny[:,None]*offsets+nx[:,None]*tangent).astype(np.float32)
        values.append(cv2.remap(gray,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101).astype(np.float32))
    return np.mean(values,axis=0)


class ProfileBoundaryContinuation:
    def __init__(self,max_age_s=.2):self.max_age_s=max_age_s;self.previous=None

    def remember(self,t,gray,fit,coarse,reference):
        width=local_trough_width(reference,fit['center'])
        if width is None:return
        e=fit['ellipse'];profiles=sample(gray,e,OFFSETS)
        self.previous=dict(t=t,ellipse=e,coarse=coarse['center'],width=width,profiles=profiles)

    def recover(self,t,gray,coarse,reference,scale_model,coverage_reference=None):
        started=time.perf_counter();p=self.previous;diagnostic={}
        def result(fit,reason):return fit,dict(diagnostic,reason=reason,milliseconds=(time.perf_counter()-started)*1000)
        if p is None or not 0<t-p['t']<=self.max_age_s:return result(None,'no_recent_profile_template')
        width=local_trough_width(reference,coarse['center'])
        if width is None:return result(None,'trough_width_unavailable')
        ratio=width/p['width']
        if not .9<=ratio<=1.1:return result(None,'profile_scale_change_too_large')
        delta=np.asarray(coarse['center'])-p['coarse'];diameters=np.asarray(p['ellipse']['diameters'])*ratio
        if np.linalg.norm(delta)>2*max(diameters):return result(None,'profile_displacement_too_large')
        e=dict(center=(np.asarray(p['ellipse']['center'])+delta).tolist(),diameters=diameters.tolist(),angle_deg=p['ellipse']['angle_deg'])
        offsets=(SHIFTS[:,None]+OFFSETS[None,:]*ratio).ravel()
        current=sample(gray,e,offsets).reshape(128,len(SHIFTS),len(OFFSETS))
        template=p['profiles'];tn=template-template.mean(axis=1,keepdims=True)
        cn=current-current.mean(axis=2,keepdims=True)
        tnorm=np.linalg.norm(tn,axis=1);cnorm=np.linalg.norm(cn,axis=2)
        corr=np.sum(cn*tn[:,None,:],axis=2)/np.maximum(cnorm*tnorm[:,None],1e-6)
        index=corr.argmax(axis=1);angle_ids=np.arange(128);best=corr[angle_ids,index]
        keep=(best>=.9)&(template.std(axis=1)>=4)&(current[angle_ids,index].std(axis=1)>=4)&(index>0)&(index<len(SHIFTS)-1)
        # A competing shift at least 2 px away must be observably worse.
        alternative=np.where(np.abs(SHIFTS[None,:]-SHIFTS[index,None])>=2,corr,-1)
        separation=best-alternative.max(axis=1);keep&=separation>=.01
        before=corr[angle_ids,np.maximum(index-1,0)];after=corr[angle_ids,np.minimum(index+1,len(SHIFTS)-1)]
        denom=before-2*best+after;shift=np.zeros(128,np.float32)
        np.divide(.5*(before-after),denom,out=shift,where=np.abs(denom)>1e-6)
        displacement=SHIFTS[index]+np.clip(shift,-.5,.5)*.25
        diagnostic.update(profile_age_s=t-p['t'],matched_angle_fraction=float(keep.mean()),median_best_correlation=float(np.median(best)),template_frame_time_s=p['t'])
        if keep.mean()<.65:return result(None,'insufficient_unique_profile_matches')
        bx,by,nx,ny=boundary(e);normals=np.column_stack((nx,ny)).astype(float)
        mean_radius=float(np.sqrt(np.prod(diameters))/2)
        radial=(nx*(bx-e['center'][0])+ny*(by-e['center'][1]))/mean_radius
        design=np.column_stack((normals,radial));state=np.zeros(3)
        for _ in range(4):
            residual=displacement-design@state
            weights=np.maximum(0,1-(residual/1.5)**2)**2*keep
            normal=design.T@(weights[:,None]*design)
            if np.linalg.cond(normal)>10:return result(None,'profile_information_imbalance')
            state=np.linalg.solve(normal,design.T@(weights*displacement))
        residual=np.abs(displacement-design@state);inliers=keep&(residual<=1.25)
        coverage=float(inliers.mean());ids=np.flatnonzero(inliers)
        diagnostic.update(inlier_angle_fraction=coverage,center_correction_px=state[:2].tolist(),radius_correction_px=float(state[2]))
        if coverage<.65:return result(None,'insufficient_geometric_profile_support')
        gap=float(np.degrees(np.diff(np.r_[THETA[ids],THETA[ids[0]]+2*np.pi]).max()))
        if gap>90:return result(None,'profile_angular_gap')
        if np.linalg.norm(state[:2])>4 or abs(state[2])>3:return result(None,'profile_fit_drift_limit')
        fitted=dict(e,center=(np.asarray(e['center'])+state[:2]).tolist(),diameters=(diameters*(1+state[2]/mean_radius)).tolist())
        if np.linalg.norm(np.asarray(fitted['center'])-coarse['center'])>12:return result(None,'profile_coarse_association_gate')
        check=scale_compatible(fitted,reference,scale_model,coverage_reference);diagnostic['scale_check']=check
        if not check['consistent']:return result(None,check['reason'])
        profiles=sample(gray,fitted,np.asarray([-4.,4.],np.float32));contrast=profiles[:,1]-profiles[:,0]
        diagnostic.update(median_outward_contrast=float(np.median(contrast)),maximum_angular_gap_deg=gap)
        if np.median(contrast)<8 or np.mean(contrast>=8)<.6:return result(None,'weak_current_profile_contrast')
        p95=float(np.quantile(residual[inliers],.95));score=coverage-.08*p95
        fit=dict(center=fitted['center'],ellipse=fitted,geometry_family='registered_shape',center_source='current_image_edge_profile_registration',
            candidates=[dict(score=score,coverage=coverage,radial_residual_p95=p95)],measurement_valid=False,prediction_used=False)
        return result(fit,'provisional_current_profile_registration')
