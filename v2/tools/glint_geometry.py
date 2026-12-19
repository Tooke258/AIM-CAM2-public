"""Exact near-field point-light/sphere model in rectified OpenCV camera coordinates.

Python reference implementation: no outline, texture, or truth-derived constraints.
Finite emitters, lens/pupil effects and centroid bias require separate calibration.
"""
import math
import numpy as np


def reflection_point(center,radius,light):
    c=np.asarray(center,dtype=float);light=np.asarray(light,dtype=float)
    a=-c;b=light-c;da=np.linalg.norm(a);db=np.linalg.norm(b)
    if radius<=0 or min(da,db)<=radius:raise ValueError('Camera/light must lie outside sphere')
    u=a/da;w=b/db;cosine=float(np.clip(u@w,-1,1));phi=math.acos(cosine)
    if phi<1e-12:return c+radius*u
    tangent=w-cosine*u;length=np.linalg.norm(tangent)
    if length<1e-12:raise ValueError('No visible illuminated specular point')
    v=tangent/length;lo=max(0.,phi-math.acos(radius/db));hi=min(phi,math.acos(radius/da))
    if hi<=lo:raise ValueError('No jointly visible illuminated surface')
    theta=(lo+hi)/2
    for _ in range(30):
        sn,co=math.sin(theta),math.cos(theta);n=co*u+sn*v;t=-sn*u+co*v;p=c+radius*n
        gradient=curvature=0.
        for q in [np.zeros(3),light]:
            d=p-q;distance=np.linalg.norm(d);dt=float(d@t)
            gradient+=radius*dt/distance
            curvature+=(radius*radius-radius*float(d@n))/distance-radius*radius*dt*dt/distance**3
        if abs(gradient)<1e-15:break
        if gradient>0:hi=theta
        else:lo=theta
        proposed=theta-gradient/curvature if curvature>0 else (lo+hi)/2
        theta=proposed if lo<proposed<hi else (lo+hi)/2
    return c+radius*(math.cos(theta)*u+math.sin(theta)*v)


def project(point,k):
    point=np.asarray(point);q=np.asarray(k)@point
    if q[2]<=0:raise ValueError('Point behind camera')
    return q[:2]/q[2]


def forward(center,radius,lights,k):
    return np.array([project(reflection_point(center,radius,light),k) for light in lights])


def projection_jacobian(center,radius,lights,k):
    step=max(1e-7,float(np.linalg.norm(center))*1e-5);columns=[]
    for i in range(3):
        d=np.zeros(3);d[i]=step
        columns.append(((forward(center+d,radius,lights,k)-forward(center-d,radius,lights,k))/(2*step)).ravel())
    return np.array(columns).T


def initial_center(points,radius,lights,k):
    points=np.asarray(points);gap=np.linalg.norm(points[0]-points[1]);baseline=np.linalg.norm(lights[0]-lights[1])
    if gap<.3 or baseline<1e-6:raise ValueError('Unresolved glints or zero light baseline')
    # First-order baseline (paraxial), retaining finite radius:
    # d ~ f R B / (2 Z (Z-R)). Full near-field fitting follows below.
    depth=(radius+math.sqrt(radius*radius+2*math.sqrt(k[0,0]*k[1,1])*radius*baseline/gap))/2
    ray=np.linalg.solve(k,np.r_[np.mean(points,axis=0),1.]);return ray*(depth/ray[2])


def solve(points,radius,lights,k,initial=None,pixel_sigma=.1,max_rms=.8):
    points=np.asarray(points,dtype=float);lights=np.asarray(lights,dtype=float);k=np.asarray(k,dtype=float)
    if points.shape!=(2,2) or lights.shape!=(2,3) or not np.all(np.isfinite(points)):raise ValueError('Two finite labeled glints and light positions required')
    if pixel_sigma<=0:raise ValueError('Positive localization uncertainty required')
    c=initial_center(points,radius,lights,k) if initial is None else np.asarray(initial,dtype=float).copy()
    damping=1e-5
    for iteration in range(30):
        if c[2]<=radius:raise ValueError('Invalid initial depth')
        residual=(forward(c,radius,lights,k)-points).ravel();j=projection_jacobian(c,radius,lights,k)
        h=j.T@j;g=j.T@residual;diagonal=np.maximum(np.diag(h),1.)
        cost=float(residual@residual);improved=False
        if np.linalg.norm(g)<1e-9:break
        for _ in range(10):
            step=np.linalg.solve(h+damping*np.diag(diagonal),-g);candidate=c+step
            try:new=(forward(candidate,radius,lights,k)-points).ravel();valid=candidate[2]>radius and float(new@new)<cost
            except ValueError:valid=False
            if valid:
                c=candidate;damping=max(1e-12,damping/3);improved=True;break
            damping*=10
        if not improved or np.linalg.norm(step)<1e-10:break
    residual=(forward(c,radius,lights,k)-points).ravel();j=projection_jacobian(c,radius,lights,k);h=j.T@j
    eigen=np.linalg.eigvalsh(h);condition=float(eigen[-1]/max(eigen[0],1e-30));rms=float(np.sqrt(np.mean(residual**2)))
    accepted=bool(eigen[0]>1e-9 and condition<1e8 and rms<=max_rms and c[2]>radius)
    return dict(center=c,accepted=accepted,rms_px=rms,data_condition=condition,
        covariance=pixel_sigma**2*np.linalg.pinv(h),iterations=iteration+1,residual_px=residual)


def solve_unlabeled(points,radius,lights,k,initial=None,**kwargs):
    candidates=[]
    for permutation in [(0,1),(1,0)]:
        try:
            value=solve(np.asarray(points)[list(permutation)],radius,lights,k,initial,**kwargs)
            value['permutation']=permutation;candidates.append(value)
        except (ValueError,np.linalg.LinAlgError):pass
    if not candidates:raise ValueError('No physical glint-pair solution')
    return min(candidates,key=lambda value:(not value['accepted'],value['rms_px']))
