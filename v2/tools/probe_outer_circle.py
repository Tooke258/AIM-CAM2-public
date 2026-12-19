"""Experimental seeded circle probe from angularly balanced, disconnected edges.

Not connected to tracking. A proposal does not establish a valid center, target identity,
or metric accuracy; current real trough cases remain sensitive to seed and boundary choice.
"""
import math
import time

import cv2
import numpy as np


def fit_ball_circle(gray, seed, attempts=192, minimum_coverage=.60):
    begin=time.perf_counter()
    sx,sy,sr=map(float,seed)
    if not np.isfinite([sx,sy,sr]).all() or sr<4:
        return None,'INVALID SEED'
    half=math.ceil(sr*1.45+5)
    x0,y0=max(0,round(sx)-half),max(0,round(sy)-half)
    patch=gray[y0:min(gray.shape[0],round(sy)+half+1),x0:min(gray.shape[1],round(sx)+half+1)]
    if min(patch.shape,default=0)<12:
        return None,'CLIPPED'
    smooth=cv2.GaussianBlur(patch,(3,3),.65)
    edges=cv2.Canny(smooth,22,54)
    ys,xs=np.nonzero(edges)
    points=np.column_stack((xs+x0-sx,ys+y0-sy)).astype(np.float64)
    distance=np.hypot(points[:,0],points[:,1])
    points=points[(distance>=.78*sr)&(distance<=1.16*sr)]
    # Multiple concentric reflection edges can otherwise win a circle-support vote.
    # Keep the outer edge per ray; robust fitting can then reject shadow outliers.
    distance=np.hypot(points[:,0],points[:,1])
    angles=np.mod(np.arctan2(points[:,1],points[:,0]),2*np.pi)
    rays=np.minimum(143,(angles*144/(2*np.pi)).astype(int))
    selected=[]
    for ray in np.unique(rays):
        options=np.flatnonzero(rays==ray)
        selected.append(options[np.argmax(distance[options])])
    points=points[np.asarray(selected,dtype=int)]
    if len(points)<48:
        return None,'FEW EDGES'
    bins=72
    tolerance=max(1.1,.025*sr)
    rng=np.random.default_rng(258)
    best=None

    def evaluate(cx,cy,r):
        if not .82*sr<=r<=1.18*sr or math.hypot(cx,cy)>.28*sr:
            return None
        vectors=points-[cx,cy]
        residual=np.abs(np.hypot(vectors[:,0],vectors[:,1])-r)
        ids=np.flatnonzero(residual<=tolerance)
        if len(ids)<48:
            return None
        angles=np.mod(np.arctan2(vectors[ids,1],vectors[ids,0]),2*np.pi)
        groups=np.minimum(bins-1,(angles*bins/(2*np.pi)).astype(int))
        chosen=[]
        for group in np.unique(groups):
            options=ids[groups==group]
            chosen.append(options[np.argmin(residual[options])])
        coverage=len(chosen)/bins
        if coverage<minimum_coverage:
            return None
        chosen=np.asarray(chosen)
        # Score angular support before residual; limit weak radius/center preferences.
        score=len(chosen)-.15*abs(r-sr)-.05*math.hypot(cx,cy)-.1*np.mean(residual[chosen])
        return score,chosen,coverage,residual[chosen]

    for _ in range(attempts):
        a,b,c=points[rng.choice(len(points),3,replace=False)]
        det=2*(a[0]*(b[1]-c[1])+b[0]*(c[1]-a[1])+c[0]*(a[1]-b[1]))
        if abs(det)<sr*sr*.15:
            continue
        aa,bb,cc=a@a,b@b,c@c
        cx=(aa*(b[1]-c[1])+bb*(c[1]-a[1])+cc*(a[1]-b[1]))/det
        cy=(aa*(c[0]-b[0])+bb*(a[0]-c[0])+cc*(b[0]-a[0]))/det
        r=math.hypot(a[0]-cx,a[1]-cy)
        result=evaluate(cx,cy,r)
        if result is not None and (best is None or result[0]>best[0]):
            best=(*result,cx,cy,r)
    if best is None:
        return None,'WEAK ANGULAR SUPPORT'
    score,chosen,coverage,residual,cx,cy,r=best
    for _ in range(3):
        q=points[chosen]
        center_x,center_y,k=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),(q*q).sum(1),rcond=None)[0]
        radius=math.sqrt(max(0.,float(k+center_x*center_x+center_y*center_y)))
        result=evaluate(center_x,center_y,radius)
        if result is None:
            break
        cx,cy,r=center_x,center_y,radius
        score,chosen,coverage,residual=result
    return dict(center=[sx+float(cx),sy+float(cy)],radius=float(r),coverage=coverage,
                supporting_angle_bins=len(chosen),radial_residual_p95=float(np.quantile(residual,.95)),
                milliseconds=(time.perf_counter()-begin)*1000),'PROPOSAL'
