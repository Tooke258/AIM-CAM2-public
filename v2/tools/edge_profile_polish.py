"""Experimental local-profile radius correction; never acquires or holds a ball.

Only normalized grayscale radial profiles enter the regressor: no coordinates,
angle, frame ID, manual center or temporal state. All outputs stay unqualified.
"""
import math
import json
from pathlib import Path
import cv2
import numpy as np
from refine_support_ellipse import model,rectangle,ellipse_residual


OFFSETS=np.arange(-8.,8.01,.5,dtype=np.float32)
THETA=np.arange(128,dtype=np.float32)*np.float32(2*np.pi/128)
UNIT=np.c_[np.cos(THETA),np.sin(THETA)]


def profiles(gray,ellipse):
    center=np.asarray(ellipse['center'],float);diameters=np.asarray(ellipse['diameters'],float)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or center.shape!=(2,) or diameters.shape!=(2,) or not np.isfinite(np.r_[center,diameters]).all() or min(diameters)<=0:
        raise ValueError('Finite circular geometry and raw uint8 grayscale required')
    if not np.allclose(diameters[0],diameters[1],atol=1e-6):raise ValueError('Circle initializer required')
    points=center+(diameters[0]/2+OFFSETS[:,None,None])*UNIT[None,:,:]
    tangent=np.c_[-UNIT[:,1],UNIT[:,0]]
    values=[]
    for shift in [-1.,0.,1.]:
        xy=points+shift*tangent
        values.append(cv2.remap(gray,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),cv2.INTER_LINEAR).T.astype(np.float32))
    values=np.mean(values,axis=0)
    background=np.median(values[:,-6:],axis=1)
    foreground=np.quantile(values[:,:10],.25,axis=1)
    scale=np.maximum(background-foreground,20.)
    features=np.clip((values-background[:,None])/scale[:,None],-2,2).astype(np.float32)
    return features


def manual_offsets(initial,manual):
    c=np.asarray(initial['center'],float);r=initial['diameters'][0]/2
    state=model((tuple(manual['center']),tuple(manual['diameters']),manual['angle_deg']))
    co,si=math.cos(state[4]),math.sin(state[4]);rotation=np.array([[co,si],[-si,co]])
    q=(rotation@(c-state[:2]))/state[2:4]
    u=(UNIT@rotation.T)/state[2:4]
    aa=np.sum(u*u,axis=1);bb=2*(u@q);cc=float(q@q-1)
    discriminant=bb*bb-4*aa*cc
    if np.any(discriminant<=0):raise ValueError('Manual reference does not enclose initializer')
    radius=(-bb+np.sqrt(discriminant))/(2*aa)
    return (radius-r).astype(np.float32)


class ProfileRidge:
    def __init__(self,weights,intercept):
        self.weights=np.asarray(weights,float);self.intercept=float(intercept)
        if self.weights.shape!=(len(OFFSETS),) or not np.isfinite(self.weights).all() or not np.isfinite(self.intercept):
            raise ValueError('Invalid radial profile model')

    def predict(self,features):
        return None,np.asarray(features,float)@self.weights+self.intercept

    def save(self,path):
        Path(path).write_text(json.dumps(dict(kind='experimental_radial_profile_ridge',weights=self.weights.tolist(),
            intercept=self.intercept,regularization=10.,offsets_px=OFFSETS.tolist(),measurement_valid=False),indent=2)+'\n',encoding='utf-8')

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('kind')!='experimental_radial_profile_ridge' or data['offsets_px']!=OFFSETS.tolist():
            raise ValueError('Unexpected radial profile model')
        return cls(data['weights'],data['intercept'])


def train(features,targets):
    x=np.asarray(features,float);y=np.asarray(targets,float)
    if x.ndim!=2 or x.shape[1]!=len(OFFSETS) or y.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid radial profile training data')
    mean=x.mean(axis=0);centered=x-mean;average=float(y.mean())
    weights=np.linalg.solve(centered.T@centered+10.*np.eye(x.shape[1]),centered.T@(y-average))
    return ProfileRidge(weights,average-mean@weights)


def polish(gray,ellipse,regressor,verify_support=True):
    feature=profiles(gray,ellipse);_,predicted=regressor.predict(feature);delta=predicted.ravel()
    if not np.isfinite(delta).all() or np.any(np.abs(delta)>8):return None,dict(reason='profile_offset_out_of_range')
    center=np.asarray(ellipse['center'],float);radius=ellipse['diameters'][0]/2
    points=center+(radius+delta[:,None])*UNIT
    try:
        state=model(cv2.fitEllipseAMS(points.astype(np.float32).reshape(-1,1,2)))
        inliers=ellipse_residual(points,state)<=1.25
        if inliers.sum()<128*.65:return None,dict(reason='profile_point_geometry')
        state=model(cv2.fitEllipseAMS(points[inliers].astype(np.float32).reshape(-1,1,2)))
    except cv2.error:return None,dict(reason='profile_ellipse_fit_failed')
    if np.linalg.norm(state[:2]-center)>4 or np.max(np.abs(np.sort(state[2:4])-radius))>3 or max(state[2:4])/min(state[2:4])>1.5:
        return None,dict(reason='profile_fit_drift')
    e=rectangle(state)
    if verify_support:
        x0,y0=np.maximum(0,np.floor(center-85).astype(int));x1,y1=np.minimum(gray.shape[1::-1],np.ceil(center+86).astype(int));origin=np.array([x0,y0])
        smooth=cv2.GaussianBlur(gray[y0:y1,x0:x1],(3,3),.8);gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
        co,si=math.cos(state[4]),math.sin(state[4]);ct,st=UNIT[:,0],UNIT[:,1];a,b=state[2:4]
        boundary=np.c_[state[0]+a*ct*co-b*st*si,state[1]+a*ct*si+b*st*co]
        normals=np.c_[ct/a*co-st/b*si,ct/a*si+st/b*co];normals/=np.linalg.norm(normals,axis=1)[:,None]
        offsets=np.arange(-1.25,1.251,.25)
        xy=boundary[:,None,:]+offsets[None,:,None]*normals[:,None,:]-origin
        xx,yy=xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32)
        dx=cv2.remap(gx,xx,yy,cv2.INTER_LINEAR);dy=cv2.remap(gy,xx,yy,cv2.INTER_LINEAR)
        strength=dx*normals[:,0,None]+dy*normals[:,1,None]
        valid=(strength>=28)&(strength/np.maximum(np.hypot(dx,dy),1.)>=.8)
        support=np.any(valid,axis=1);coverage=float(support.mean())
        angles=np.flatnonzero(support)*2*np.pi/128
        gap=float(np.degrees(np.diff(np.r_[angles,angles[0]+2*np.pi]).max())) if len(angles) else 360.
        design=np.c_[normals[support],-np.ones(support.sum())]
        condition=float(np.linalg.cond(design.T@design)) if support.sum()>=3 else float('inf')
        if coverage<.65 or gap>90 or condition>10:return None,dict(reason='profile_no_current_edge_support',coverage=coverage,gap_deg=gap)
        def sample(distance):
            xy=boundary+distance*normals-origin
            return cv2.remap(smooth,xy[:,0].astype(np.float32)[:,None],xy[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
        contrast=sample(4)-sample(-4)
        if np.median(contrast)<8 or np.mean(contrast>=8)<.6:return None,dict(reason='profile_no_outward_contrast')
    return dict(center=e['center'],ellipse=e,geometry_family='profile_ellipse',measurement_valid=False),dict(reason='provisional_profile_polish')
