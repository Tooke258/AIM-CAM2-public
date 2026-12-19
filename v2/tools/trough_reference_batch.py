"""Equivalent batched RANSAC proposals; original final polynomial fits retained.

Sampling order, span/slope limits, <=2px support and first-best tie selection
are unchanged. Threshold-near proposals are recomputed with the baseline fitter
to prevent small interpolation rounding changes from changing support masks.
"""
import numpy as np
from functools import lru_cache
from trough_width_reference import robust_edge as baseline_edge


@lru_cache(maxsize=64)
def _proposal_indices(count):
    # Same seed and draw order; only depends on point count, never image values.
    rng=np.random.default_rng(193)
    indices=np.array([rng.choice(count,3,replace=False) for _ in range(100)])
    indices.flags.writeable=False
    return indices


def robust_edge_batch(points,proposal_engine=None):
    if len(points)<20:return None
    points=np.asarray(points,float);x=points[:,0];y=points[:,1]
    if len(np.unique(x))!=len(x) or not np.isfinite(points).all():return baseline_edge(points)
    span=np.ptp(x)
    if span<=0:return baseline_edge(points)
    indices=_proposal_indices(len(points))
    origin=float(np.mean(x));u=(x-origin)/span
    if proposal_engine is None:
        valid=np.ptp(x[indices],axis=1)>=.4*span
        xx=u[indices];yy=y[indices]
        d01=(yy[:,1]-yy[:,0])/(xx[:,1]-xx[:,0]);d12=(yy[:,2]-yy[:,1])/(xx[:,2]-xx[:,1])
        aa=(d12-d01)/(xx[:,2]-xx[:,0]);bb=d01-aa*(xx[:,1]+xx[:,0]);cc=yy[:,0]-aa*xx[:,0]**2-bb*xx[:,0]
        end_u=(np.array([points[0,0],points[-1,0]])-origin)/span
        slopes=(2*aa[:,None]*end_u+bb[:,None])/span
        valid&=np.max(np.abs(slopes),axis=1)<=.3
        residual=np.abs(y[None,:]-(aa[:,None]*u[None,:]**2+bb[:,None]*u[None,:]+cc[:,None]))
        masks=residual<=2
        uncertain=(np.min(np.abs(residual-2),axis=1)<1e-7)|(np.min(np.abs(np.abs(slopes)-.3),axis=1)<1e-10)
    else:valid,uncertain,masks=proposal_engine(points,u,indices,span)
    # Span-rejected trials never ran polyfit in the baseline.
    for i in np.flatnonzero(uncertain & (np.ptp(x[indices],axis=1)>=.4*span)):
        sample=points[indices[i]];fit=np.polyfit(sample[:,0],sample[:,1],2)
        valid[i]=bool(np.max(np.abs(np.polyval(np.polyder(fit),[points[0,0],points[-1,0]])))<=.3)
        masks[i]=np.abs(y-np.polyval(fit,x))<=2
    counts=np.where(valid,masks.sum(axis=1),-1)
    if counts.max()<0:return None
    selected=int(np.argmax(counts));sample=points[indices[selected]]
    fit=np.polyfit(sample[:,0],sample[:,1],2);best=np.abs(y-np.polyval(fit,x))<=2
    if best.mean()<.65:return None
    fit=np.polyfit(points[best,0],points[best,1],2)
    residual=np.abs(y-np.polyval(fit,x));keep=residual<=2
    if keep.mean()<.65 or np.ptp(points[keep,0])<.7*span:return None
    return dict(coefficients=fit.tolist(),support_fraction=float(keep.mean()),residual_p95_px=float(np.quantile(residual[keep],.95)))
