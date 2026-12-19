"""Experimental current-image sphere-cone polish with candidate lens intrinsics.

Tangent unit rays satisfy dot(ray, direction)=cos(angular_radius). This constrains
shape without metric ball size/distance. Apparent contour center and projected
sphere direction are distinct, both unqualified. No main tracker calls this tool.
"""
import math
import cv2
import numpy as np
from refine_support_ellipse import rectangle,model,ellipse_residual


class SphereConePolisher:
    def __init__(self,camera_config):
        c=camera_config['camera']
        if c['distortion_model']!='brown_conrady':raise ValueError('Brown lens model required')
        self.k=np.asarray(c['matrix'],float);self.d=np.asarray(c['distortion'],float)
        self.size=list(c['image_size']);self.focal=math.sqrt(self.k[0,0]*self.k[1,1])

    def rays(self,points):
        undistort=getattr(cv2,'undistortPointsIter',cv2.undistortPoints)
        xy=undistort(np.asarray(points,float).reshape(-1,1,2),self.k,self.d,R=None,P=None,
            criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS,50,1e-12)).reshape(-1,2)
        rays=np.c_[xy,np.ones(len(xy))]
        return rays/np.linalg.norm(rays,axis=1)[:,None]

    def project(self,rays):
        points,_=cv2.projectPoints(np.asarray(rays,float),np.zeros(3),np.zeros(3),self.k,self.d)
        return points.reshape(-1,2)

    def contour(self,direction,rho):
        a=np.cross([0.,1.,0.],direction);a/=np.linalg.norm(a);b=np.cross(direction,a)
        theta=np.arange(128)*2*np.pi/128
        rays=np.cos(rho)*direction+np.sin(rho)*(np.cos(theta)[:,None]*a+np.sin(theta)[:,None]*b)
        points=self.project(rays)
        tangent=np.roll(points,-1,axis=0)-np.roll(points,1,axis=0)
        normal=np.c_[tangent[:,1],-tangent[:,0]];normal/=np.linalg.norm(normal,axis=1)[:,None]
        ellipse=rectangle(model(cv2.fitEllipseAMS(points.astype(np.float32).reshape(-1,1,2))))
        return points,normal,ellipse

    def plane_fit(self,rays,direction,rho):
        for _ in range(3):
            residual=(np.arccos(np.clip(rays@direction,-1,1))-rho)*self.focal
            weight=np.maximum(0.,1-(residual/1.5)**2)**2
            if weight.sum()<40:return None
            mean=np.average(rays,axis=0,weights=weight);centered=rays-mean
            _,vectors=np.linalg.eigh(centered.T@(weight[:,None]*centered))
            direction=vectors[:,0]
            if direction[2]<0:direction=-direction
            h=float(np.average(rays@direction,weights=weight))
            if not 0<h<1:return None
            rho=math.acos(h)
        return direction,rho

    def polish(self,gray,initial_ellipse):
        if gray.dtype!=np.uint8 or gray.ndim!=2 or list(gray.shape[1::-1])!=self.size:
            raise ValueError('Expected raw uint8 grayscale matching lens mode')
        e=initial_ellipse;state=model((tuple(e['center']),tuple(e['diameters']),e['angle_deg']))
        theta=np.arange(128)*2*np.pi/128;c,s=math.cos(state[4]),math.sin(state[4])
        initial=np.c_[state[0]+state[2]*np.cos(theta)*c-state[3]*np.sin(theta)*s,
                      state[1]+state[2]*np.cos(theta)*s+state[3]*np.sin(theta)*c]
        rays=self.rays(initial);direction=self.rays([e['center']])[0]
        rho=float(np.median(np.arccos(np.clip(rays@direction,-1,1))))
        plane=self.plane_fit(rays,direction,rho)
        if plane is None:return None,dict(reason='initial_cone_unavailable')
        direction,rho=plane;start_center=np.asarray(e['center']);start_diameters=np.sort(e['diameters'])
        x0,y0=np.maximum(0,np.floor(start_center-85).astype(int));x1,y1=np.minimum(self.size,np.ceil(start_center+86).astype(int))
        patch=gray[y0:y1,x0:x1];offset=np.array([x0,y0])
        smooth=cv2.GaussianBlur(patch,(3,3),.8);gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
        steps=np.arange(-2.5,2.51,.25,dtype=np.float32)
        def ridges(points,normal):
            samples=points[:,None,:]+steps[None,:,None]*normal[:,None,:]-offset
            xx=samples[:,:,0].astype(np.float32);yy=samples[:,:,1].astype(np.float32)
            a=cv2.remap(gx,xx,yy,cv2.INTER_LINEAR);b=cv2.remap(gy,xx,yy,cv2.INTER_LINEAR)
            strength=a*normal[:,0,None]+b*normal[:,1,None]
            alignment=strength/np.maximum(np.hypot(a,b),1.)
            valid=(strength[:,1:-1]>=strength[:,:-2])&(strength[:,1:-1]>strength[:,2:])&(strength[:,1:-1]>=28)&(alignment[:,1:-1]>=.8)
            cost=np.where(valid,np.abs(steps[None,1:-1])+.001/np.maximum(strength[:,1:-1]+1,1),1e6)
            ids=np.arange(128);index=cost.argmin(axis=1)+1;keep=cost.min(axis=1)<1e5
            left,at,right=strength[ids,index-1],strength[ids,index],strength[ids,index+1]
            denominator=left-2*at+right;shift=np.zeros(128);np.divide(.5*(left-right),denominator,out=shift,where=np.abs(denominator)>1e-6)
            delta=steps[index]+np.clip(shift,-.5,.5)*.25
            return points[keep]+normal[keep]*delta[keep,None],ids[keep],delta[keep]
        for iteration in range(6):
            points,normal,shape=self.contour(direction,rho)
            observed,ids,delta=ridges(points,normal)
            if len(observed)<128*.6:return None,dict(reason='insufficient_cone_ridges',count=len(observed))
            fitted=self.plane_fit(self.rays(observed),direction,rho)
            if fitted is None:return None,dict(reason='cone_plane_fit_failed')
            d,r=fitted;_,_,shape=self.contour(d,r)
            if np.linalg.norm(np.asarray(shape['center'])-start_center)>4 or np.max(np.abs(np.sort(shape['diameters'])-start_diameters))>6:
                return None,dict(reason='cone_drift_limit')
            change=math.acos(float(np.clip(d@direction,-1,1)))*self.focal+abs(r-rho)*self.focal
            direction,rho=d,r
            if change<.01:break
        points,normal,shape=self.contour(direction,rho);observed,ids,delta=ridges(points,normal)
        keep=np.abs(delta)<=1.25;coverage=float(keep.sum()/128)
        angles=np.sort(ids[keep]*2*np.pi/128)
        gap=float(np.degrees(np.diff(np.r_[angles,angles[0]+2*np.pi]).max())) if len(angles) else 360.
        design=np.c_[normal[ids[keep]],-np.ones(keep.sum())]
        condition=float(np.linalg.cond(design.T@design)) if keep.sum()>=3 else float('inf')
        if coverage<.6 or gap>90 or condition>10:return None,dict(reason='cone_support_geometry',coverage=coverage,gap_deg=gap)
        def sample(distance):
            p=points+distance*normal-offset
            return cv2.remap(smooth,p[:,0].astype(np.float32)[:,None],p[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(float)
        contrast=sample(4)-sample(-4)
        if np.median(contrast)<8 or np.mean(contrast>=8)<.6:return None,dict(reason='cone_outward_contrast')
        p95=float(np.quantile(np.abs(delta[keep]),.95))
        return dict(center=shape['center'],ellipse=shape,geometry_family='sphere_cone',
            sphere_direction_camera=direction.tolist(),sphere_direction_projection_px=self.project([direction])[0].tolist(),
            angular_radius_rad=rho,coverage=coverage,maximum_gap_deg=gap,condition=condition,residual_p95_px=p95,
            score=coverage-.08*p95,measurement_valid=False),dict(reason='provisional_sphere_cone_polish',iterations=iteration+1)
