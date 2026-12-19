"""White-trough experimental refinement: signed dark-to-light elliptical edge support.

The support ellipse is an image boundary, not a verified sphere silhouette or size.
Every acquisition uses the current image; no detector width or temporal smoothing is used.
"""
import math
import time

import cv2
import numpy as np


def model(rect):
    (x,y),(w,h),degrees=rect
    return np.array([x,y,w/2,h/2,math.radians(degrees)],float)


def rectangle(state, offset=(0.,0.)):
    x,y,a,b,angle=map(float,state)
    return dict(center=[x+offset[0],y+offset[1]],diameters=[2*a,2*b],angle_deg=math.degrees(angle))


def ellipse_residual(points,state):
    x,y,a,b,angle=state;c,s=math.cos(angle),math.sin(angle)
    q=points-[x,y];px=q[:,0]*c+q[:,1]*s;py=-q[:,0]*s+q[:,1]*c
    t=np.arctan2(py/b,px/a)
    for _ in range(4):
        co,si=np.cos(t),np.sin(t);ex,ey=a*co,b*si;dx,dy=-a*si,b*co
        numerator=(ex-px)*dx+(ey-py)*dy
        denominator=dx*dx+dy*dy-(ex-px)*ex-(ey-py)*ey
        shift=np.zeros_like(t);np.divide(numerator,denominator,out=shift,where=np.abs(denominator)>1e-9)
        t-=np.clip(shift,-.3,.3)
    return np.hypot(a*np.cos(t)-px,b*np.sin(t)-py)


def ridge_selection_cost(strength,valid,offsets):
    # Signed gradients can be -1 on rejected samples. Compute the tiny strength
    # tie-break only for valid positive ridges, rather than eagerly dividing in
    # np.where's discarded branch. Accepted-sample costs remain identical.
    tie=np.zeros_like(strength)
    np.divide(np.float32(.001),strength+1,out=tie,where=valid)
    return np.where(valid,np.abs(offsets[None,:])+tie,1e6)


def refine_support_ellipse(gray, seed_xy, radius_range=(32,62), search_px=12., angles=128, diagnostics=None,
                           initial_ellipse=None, continuation_only=False,numerics=None):
    started=time.perf_counter();sx,sy=map(float,seed_xy);low,high=map(int,radius_range)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or angles!=128 or not np.isfinite([sx,sy,search_px]).all() or not 4<=low<high or search_px<=0:
        raise ValueError('Invalid ellipse refinement input')
    half=math.ceil(high+search_px+7);x0,y0=max(0,round(sx)-half),max(0,round(sy)-half)
    patch=gray[y0:min(gray.shape[0],round(sy)+half+1),x0:min(gray.shape[1],round(sx)+half+1)]
    detail=dict(proposals=[],proposal_sources=['canny','dark_region_otsu'])
    if diagnostics is not None:diagnostics.update(detail)
    if min(patch.shape,default=0)<16:return None,'CLIPPED'
    smooth=cv2.GaussianBlur(patch,(3,3),.8)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
    contours=[];levels=[]
    # With a supplied initial shape, only current-image gradient refinement is
    # consumed below. Avoid proposing contours that would be thrown away.
    if continuation_only:
        detail['proposal_sources']=['provided_shape_current_pixels']
    else:
        canny=cv2.Canny(smooth,40,100)
        otsu,dark=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
        masks=[('canny',canny,cv2.RETR_LIST)]
        levels=sorted({int(np.clip(v,10,240)) for v in [otsu*.75,otsu*.9,otsu,otsu*1.1,
                        np.quantile(smooth,.15),np.quantile(smooth,.25)]})
        for level in levels:
            dark=np.where(smooth<level,255,0).astype(np.uint8)
            dark=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            masks.append(('dark_level_'+str(level),dark,cv2.RETR_EXTERNAL))
        detail['proposal_sources']=['canny','multi_level_dark_regions']
        for name,mask,mode in masks:
            found,_=cv2.findContours(mask,mode,cv2.CHAIN_APPROX_NONE)
            contours.extend((name,c) for c in found if len(c)>=60)
    if diagnostics is not None:diagnostics['proposal_sources']=detail['proposal_sources']
    initial=[]
    distance=ellipse_residual if numerics is None else numerics.residual

    def plausible(state):
        x,y,a,b,_=state
        if not np.isfinite(state).all() or min(a,b)<=0:return False
        return (low<=math.sqrt(a*b)<=high and max(a,b)/min(a,b)<=1.5
                and min(a,b)>=low*.8 and max(a,b)<=high*1.2
                and math.hypot(x+x0-sx,y+y0-sy)<=search_px)

    if initial_ellipse is not None:
        e=initial_ellipse
        state=model((tuple(np.asarray(e['center'])-[x0,y0]),tuple(e['diameters']),e['angle_deg']))
        if plausible(state):initial.append(('previous_shape_current_pixels',state))
    if continuation_only and initial_ellipse is None:raise ValueError('Continuation requires an initial ellipse')
    for name,contour in ([] if continuation_only else sorted(contours,key=lambda p:-len(p[1]))[:80]):
        points=contour[:,0,:].astype(np.float64)
        if np.any(points[:,0]<=1) or np.any(points[:,1]<=1) or np.any(points[:,0]>=patch.shape[1]-2) or np.any(points[:,1]>=patch.shape[0]-2):
            continue
        try:state=model(cv2.fitEllipseAMS(points.astype(np.float32).reshape(-1,1,2)))
        except cv2.error:continue
        if not plausible(state) or np.quantile(distance(points,state),.90)>3:continue
        # Double Canny traces often propose the same ellipse.
        if any(np.linalg.norm(state[:2]-old[1][:2])<1 and np.max(np.abs(np.sort(state[2:4])-np.sort(old[1][2:4])))<1 for old in initial):continue
        initial.append((name,state))
    if diagnostics is not None:diagnostics.update(raw_contours=len(contours),eligible_initial_ellipses=len(initial),dark_levels=levels)
    theta=np.arange(angles,dtype=np.float32)*np.float32(2*np.pi/angles)
    ct,st=np.cos(theta),np.sin(theta);offsets=np.arange(-2.5,2.51,.25,dtype=np.float32)

    def boundary(state):
        x,y,a,b,angle=state;c,s=math.cos(angle),math.sin(angle)
        bx=x+a*ct*c-b*st*s;by=y+a*ct*s+b*st*c
        nx=ct/a*c-st/b*s;ny=ct/a*s+st/b*c
        scale=np.hypot(nx,ny);return bx,by,nx/scale,ny/scale

    def ridge(state):
        if numerics is not None:return numerics.ridge(gx,gy,state,ct,st)
        bx,by,nx,ny=boundary(state)
        xx=(bx[:,None]+nx[:,None]*offsets).astype(np.float32);yy=(by[:,None]+ny[:,None]*offsets).astype(np.float32)
        a=cv2.remap(gx,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        b=cv2.remap(gy,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        strength=a*nx[:,None]+b*ny[:,None]
        alignment=strength/np.maximum(np.hypot(a,b),1.)
        valid=(strength[:,1:-1]>=strength[:,:-2])&(strength[:,1:-1]>strength[:,2:])
        valid&=(strength[:,1:-1]>=28)&(alignment[:,1:-1]>=.8)
        cost=ridge_selection_cost(strength[:,1:-1],valid,offsets[1:-1])
        ids=np.arange(angles);index=cost.argmin(axis=1)+1;keep=cost.min(axis=1)<1e5
        before,at,after=strength[ids,index-1],strength[ids,index],strength[ids,index+1]
        denom=before-2*at+after;shift=np.zeros(angles,np.float32)
        np.divide(.5*(before-after),denom,out=shift,where=np.abs(denom)>1e-6)
        offset=offsets[index]+np.clip(shift,-.5,.5)*.25
        return np.column_stack((bx[keep]+nx[keep]*offset[keep],by[keep]+ny[keep]*offset[keep])).astype(np.float64),ids[keep]

    candidates=[]
    for source,start in initial[:16]:
        state=start.copy();entry=dict(source=source,initial=rectangle(start,(x0,y0)),stage='proposed');detail['proposals'].append(entry)
        good=True
        for _ in range(4):
            points,ids=ridge(state);entry['ridge_points']=len(points)
            if len(points)<angles*.55:entry['stage']='insufficient_signed_ridges';good=False;break
            try:
                fitted=model(cv2.fitEllipseAMS(points.astype(np.float32).reshape(-1,1,2)))
                inliers=distance(points,fitted)<=1.5
                if np.count_nonzero(inliers)<angles*.55:entry['stage']='insufficient_geometric_inliers';good=False;break
                fitted=model(cv2.fitEllipseAMS(points[inliers].astype(np.float32).reshape(-1,1,2)))
            except cv2.error:entry['stage']='fit_error';good=False;break
            if not plausible(fitted):entry['stage']='ellipse_shape_or_seed_gate';good=False;break
            if np.linalg.norm(fitted[:2]-start[:2])>4 or np.max(np.abs(np.sort(fitted[2:4])-np.sort(start[2:4])))>3:
                entry['stage']='fit_drift_limit';good=False;break
            change=np.linalg.norm(fitted[:2]-state[:2])+np.linalg.norm(np.sort(fitted[2:4])-np.sort(state[2:4]));state=fitted
            if change<.02:break
        if not good:continue
        points,ids=ridge(state);residual=distance(points,state);inliers=residual<=1.25
        coverage=np.count_nonzero(inliers)/angles
        sectors=int(np.count_nonzero(np.bincount(ids[inliers]//16,minlength=8)>=8))
        entry.update(coverage=float(coverage),sectors=sectors)
        if coverage<.65:entry['stage']='insufficient_final_coverage';continue
        point_angles=np.sort(np.mod(np.arctan2(points[inliers,1]-state[1],points[inliers,0]-state[0]),2*np.pi))
        maximum_gap=float(np.degrees(np.diff(np.r_[point_angles,point_angles[0]+2*np.pi]).max()))
        _,_,nx,ny=boundary(state)
        normals=np.column_stack((nx[ids[inliers]],ny[ids[inliers]]))
        normal_condition=float(np.linalg.cond(normals.T@normals))
        # Marginalize axis lengths and orientation before assessing center geometry.
        # Rotation is unidentifiable for a perfect circle; pseudoinversion removes
        # that nuisance null direction instead of rejecting a well-supported center.
        cs,ss=math.cos(state[4]),math.sin(state[4]);ii=ids[inliers]
        normal_x,normal_y=normals[:,0],normals[:,1];a,b=state[2:4]
        nuisance=np.column_stack((-ct[ii]*(normal_x*cs+normal_y*ss),
            -st[ii]*(-normal_x*ss+normal_y*cs),
            -(normal_x*(-a*ct[ii]*ss-b*st[ii]*cs)+normal_y*(a*ct[ii]*cs-b*st[ii]*ss))/math.sqrt(a*b)))
        center_design=-normals
        projected=center_design-nuisance@np.linalg.pinv(nuisance,rcond=1e-6)@center_design
        eigen=np.linalg.eigvalsh(projected.T@projected)
        center_condition=float(eigen[-1]/eigen[0]) if eigen[0]>1e-8 else float('inf')
        unit_noise_scale=float(1/math.sqrt(eigen[0])) if eigen[0]>1e-8 else float('inf')
        entry.update(maximum_angular_gap_deg=maximum_gap,normal_balance_condition=normal_condition,
            center_information_condition=center_condition if np.isfinite(center_condition) else None,
            unit_edge_noise_center_scale_px=unit_noise_scale if np.isfinite(unit_noise_scale) else None)
        # A geometry diagnostic, not calibrated uncertainty or an accuracy promise.
        if maximum_gap>120 or center_condition>10 or unit_noise_scale>.5:
            entry['stage']='angular_gap_or_center_information';continue
        bx,by,nx,ny=boundary(state)
        inside=cv2.remap(smooth,(bx-4*nx).astype(np.float32)[:,None],(by-4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
        outside=cv2.remap(smooth,(bx+4*nx).astype(np.float32)[:,None],(by+4*ny).astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
        contrast=float(np.median(outside-inside));entry['median_outward_contrast']=contrast
        if contrast<8:entry['stage']='weak_dark_to_light_contrast';continue
        p95=float(np.quantile(residual[inliers],.95));score=coverage-.08*p95+.001*min(contrast,160)
        entry['stage']='accepted'
        center=[float(state[0]+x0),float(state[1]+y0)]
        candidates.append(dict(center=center,support_ring_radius=math.sqrt(float(state[2]*state[3])),
            coverage=float(coverage),sectors=sectors,radial_residual_p95=p95,median_outward_contrast=contrast,
            maximum_angular_gap_deg=maximum_gap,normal_balance_condition=normal_condition,
            center_information_condition=center_condition,unit_edge_noise_center_scale_px=unit_noise_scale,
            score=float(score),ellipse=rectangle(state,(x0,y0)),proposal_source=source))
    if not candidates:
        if diagnostics is not None:diagnostics['result']='no_valid_ellipse'
        return None,'NO SUPPORTED ELLIPSE'
    candidates.sort(key=lambda c:-c['score']);best=candidates[0]
    competing=[c for c in candidates if c['score']>=best['score']-.04]
    spread=float(max(np.linalg.norm(np.array(c['center'])-best['center']) for c in competing))
    accepted=spread<=2
    if diagnostics is not None:diagnostics['result']='accepted' if accepted else 'ambiguous_boundaries'
    return dict(center=best['center'] if accepted else None,candidates=candidates,
        ellipse=best['ellipse'],competing_center_spread=spread,radius_status='unresolved',
        boundary_status='unverified_dark_to_light_support',milliseconds=(time.perf_counter()-started)*1000),('ELLIPSE PROPOSAL' if accepted else 'AMBIGUOUS ELLIPSE CENTERS')
