"""Local Hough proposals and robust subpixel gradient-ridge circle fitting.

The fitted radius belongs to an image edge ring, not necessarily the sphere silhouette.
Use independent pixel-radius bounds; detector box dimensions are intentionally unused.
"""
import time

import cv2
import numpy as np


def refine_support_circle(gray, seed_xy, radius_range=(40,62), search_px=12., angles=128, support_ring_radius=None, diagnostics=None, angular_policy='sectors', gradient_policy='absolute', minimum_strength=28.):
    started=time.perf_counter()
    if diagnostics is not None:
        diagnostics.update(proposals=[],proposal_source='hough' if support_ring_radius is None else 'continuation')
    sx,sy=map(float,seed_xy)
    if angular_policy not in ('sectors','balanced'):raise ValueError('Unknown angular support policy')
    if gradient_policy not in ('absolute','outward'):raise ValueError('Unknown circle gradient policy')
    if not np.isfinite(minimum_strength) or minimum_strength<=0:raise ValueError('Positive finite minimum strength required')
    low,high=map(int,radius_range)
    if not np.isfinite([sx,sy,search_px]).all() or not 4<=low<high or search_px<=0:
        raise ValueError('Invalid search bounds')
    half=int(np.ceil(high+search_px+5))
    x0,y0=max(0,round(sx)-half),max(0,round(sy)-half)
    patch=gray[y0:min(gray.shape[0],round(sy)+half+1),x0:min(gray.shape[1],round(sx)+half+1)]
    if patch.ndim!=2 or min(patch.shape,default=0)<12:
        return None,'CLIPPED'
    smooth=cv2.GaussianBlur(patch,(3,3),.8)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)
    if support_ring_radius is None:
        proposals=cv2.HoughCircles(smooth,cv2.HOUGH_GRADIENT,dp=1,minDist=16,
                                  param1=100,param2=20,minRadius=low,maxRadius=high)
    else:
        if not np.isfinite(support_ring_radius) or not low<=support_ring_radius<=high:
            raise ValueError('Invalid continuation support radius')
        proposals=np.array([[[sx-x0,sy-y0,support_ring_radius]]],np.float32)
    if proposals is None:
        if diagnostics is not None:diagnostics['result']='no_hough'
        return None,'NO HOUGH SUPPORT'
    theta=np.arange(angles,dtype=np.float32)*np.float32(2*np.pi/angles)
    ux,uy=np.cos(theta),np.sin(theta)
    offsets=np.arange(-2.5,2.51,.25,dtype=np.float32)
    candidates=[]

    def ridge_points(cx,cy,r):
        rr=r+offsets[None,:]
        xx=(cx+ux[:,None]*rr).astype(np.float32)
        yy=(cy+uy[:,None]*rr).astype(np.float32)
        a=cv2.remap(gx,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        b=cv2.remap(gy,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        strength=a*ux[:,None]+b*uy[:,None]
        if gradient_policy=='absolute':strength=np.abs(strength)
        alignment=strength/np.maximum(np.sqrt(a*a+b*b),1.)
        local=(strength[:,1:-1]>=strength[:,:-2])&(strength[:,1:-1]>strength[:,2:])
        local&=(strength[:,1:-1]>=minimum_strength)&(alignment[:,1:-1]>=.8)
        # Rejected signed samples may equal -1; keep their unused tie-break
        # finite. Valid ridges are >=28, so their costs stay unchanged.
        cost=np.where(local,np.abs(offsets[None,1:-1])+.001/np.maximum(strength[:,1:-1]+1,1),1e6)
        index=cost.argmin(axis=1)+1
        rows=np.arange(angles)
        keep=cost.min(axis=1)<1e5
        before,at,after=strength[rows,index-1],strength[rows,index],strength[rows,index+1]
        denominator=before-2*at+after
        shift=np.zeros(angles,np.float32)
        np.divide(.5*(before-after),denominator,out=shift,where=np.abs(denominator)>1e-6)
        shift=np.clip(shift,-.5,.5)
        radius=r+offsets[index]+shift*.25
        return np.column_stack((cx+ux[keep]*radius[keep],cy+uy[keep]*radius[keep])).astype(np.float64),rows[keep]

    for px,py,initial_r in proposals[0][:8]:
        diagnostic=dict(initial=[float(px+x0),float(py+y0),float(initial_r)],stage='proposed')
        if diagnostics is not None:diagnostics['proposals'].append(diagnostic)
        if abs(px+x0-sx)>search_px or abs(py+y0-sy)>search_px:
            diagnostic['stage']='outside_seed_search'
            continue
        start=np.array([px,py,initial_r],np.float64)
        state=start.copy()
        condition=float('inf')
        valid=True
        for _ in range(6):
            points,ids=ridge_points(*state)
            diagnostic['ridge_points']=len(points)
            if len(points)<angles*.55:
                diagnostic['stage']='insufficient_ridges_55pct'
                valid=False
                break
            vectors=state[:2]-points
            distance=np.linalg.norm(vectors,axis=1)
            residual=distance-state[2]
            weight=np.maximum(0.,1-(residual/1.5)**2)**2
            design=np.column_stack((vectors/np.maximum(distance[:,None],1.),-np.ones(len(points))))
            normal=design.T@(weight[:,None]*design)
            condition=float(np.linalg.cond(normal))
            diagnostic['condition']=condition if np.isfinite(condition) else None
            if condition>80:
                diagnostic['stage']='ill_conditioned'
                valid=False
                break
            change=np.linalg.solve(normal,-design.T@(weight*residual))
            state+=change
            diagnostic.update(center_shift=float(np.linalg.norm(state[:2]-start[:2])),radius_shift=float(abs(state[2]-start[2])))
            if np.linalg.norm(state[:2]-start[:2])>4 or abs(state[2]-start[2])>3:
                diagnostic['stage']='fit_drift_limit'
                valid=False
                break
            if np.linalg.norm(change)<.01:
                break
        if not valid:
            continue
        if not low<=state[2]<=high:
            diagnostic['stage']='fitted_radius_outside_bounds'
            continue
        points,ids=ridge_points(*state)
        residual=np.abs(np.linalg.norm(points-state[:2],axis=1)-state[2])
        inliers=residual<=1.25
        coverage=np.count_nonzero(inliers)/angles
        sector_counts=np.bincount(ids[inliers]//(angles//8),minlength=8)
        sectors=int(np.count_nonzero(sector_counts>=angles/16))
        diagnostic.update(coverage=float(coverage),sectors=sectors)
        if coverage<.60:
            diagnostic['stage']='insufficient_final_coverage'
            continue
        normal_angles=np.sort(np.mod(np.arctan2(points[inliers,1]-state[1],points[inliers,0]-state[0]),2*np.pi))
        maximum_gap=float(np.degrees(np.diff(np.r_[normal_angles,normal_angles[0]+2*np.pi]).max()))
        vectors=points[inliers]-state[:2];normals=vectors/np.maximum(np.linalg.norm(vectors,axis=1)[:,None],1.)
        information=np.column_stack((normals,-np.ones(len(normals))))
        final_condition=float(np.linalg.cond(information.T@information))
        diagnostic.update(maximum_angular_gap_deg=maximum_gap,final_condition=final_condition)
        if angular_policy=='sectors' and sectors<6:
            diagnostic['stage']='insufficient_sectors';continue
        if angular_policy=='balanced' and (maximum_gap>90 or final_condition>10):
            diagnostic['stage']='angular_gap_or_information_balance';continue
        diagnostic['stage']='accepted'
        p95=float(np.quantile(residual[inliers],.95))
        candidates.append(dict(center=[float(state[0]+x0),float(state[1]+y0)],
            support_ring_radius=float(state[2]),coverage=float(coverage),sectors=sectors,
            radial_residual_p95=p95,condition=condition,score=float(coverage-.08*p95),
            maximum_angular_gap_deg=maximum_gap,final_condition=final_condition))
    if not candidates:
        if diagnostics is not None:diagnostics['result']='weak_geometry'
        return None,'WEAK RIDGE GEOMETRY'
    candidates.sort(key=lambda r:-r['score'])
    best=candidates[0]
    competing=[r for r in candidates if r['score']>=best['score']-.05]
    spread=max(np.linalg.norm(np.array(r['center'])-best['center']) for r in competing)
    if diagnostics is not None:diagnostics['result']='accepted' if spread<=2 else 'ambiguous_centers'
    return dict(center=best['center'] if spread<=2 else None,candidates=candidates,
                competing_center_spread=float(spread),radius_status='unresolved',
                milliseconds=(time.perf_counter()-started)*1000),('CENTER PROPOSAL' if spread<=2 else 'AMBIGUOUS CENTER')
