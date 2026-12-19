"""Small glint-ray to manual image-center maps, fixed mount research only."""
import numpy as np

KINDS=('identity','translation','radial_gain','linear_x')

def design(kind,xy):
    xy=np.asarray(xy,float).reshape(-1,2);n=len(xy)
    if kind=='radial_gain':
        a=np.zeros((n*2,3));a[::2,0]=1;a[1::2,1]=1;a[:,2]=xy.ravel();return a
    return np.ones((n,1)) if kind=='translation' else np.c_[np.ones(n),xy[:,0]]

def fit(kind,xy,targets):
    if kind not in KINDS:raise ValueError('Invalid mapping kind')
    xy=np.asarray(xy,float);targets=np.asarray(targets,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or xy.shape!=targets.shape or len(xy)<3 or not np.isfinite(xy).all() or not np.isfinite(targets).all():raise ValueError('Insufficient finite paired rays')
    if kind=='identity':return dict(kind=kind,coefficients=[],condition_number=1.)
    a=design(kind,xy);b=(targets-xy).ravel() if kind=='radial_gain' else targets-xy
    c,_,rank,_=np.linalg.lstsq(a,b,rcond=None);condition=float(np.linalg.cond(a))
    if rank<a.shape[1] or condition>1e6:raise ValueError('Unidentifiable mapping')
    return dict(kind=kind,coefficients=c.tolist(),condition_number=condition)

def predict(model,point):
    p=np.asarray(point,float)
    if p.shape!=(2,) or not np.isfinite(p).all():raise ValueError('Finite observed ray required')
    kind=model['kind'];c=np.asarray(model['coefficients'])
    if kind=='identity':return p.copy()
    if kind=='radial_gain':return p+c[:2]+c[2]*p
    return p+(design(kind,[p])@c)[0]
