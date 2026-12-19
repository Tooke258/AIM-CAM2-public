"""Current-image white endcap proposals, independent of ball centers/radii.

The side-curve support interval only bounds a search. Signed endcap evidence
must span the strip width; a support interval boundary is never an endpoint.
Coordinates remain distorted image-strip fractions, not metric rail positions.
"""
import cv2
import numpy as np
from trough_width_reference import local_trough_width


def _endcap(gray,strip,side,margin=96):
    fractions=np.linspace(.15,.85,15,dtype=np.float32)
    anchor=strip['x_coverage'][0 if side=='left' else 1]
    lo=int(np.floor(anchor-(margin if side=='left' else 48)))
    hi=int(np.ceil(anchor+(48 if side=='left' else margin)))
    if lo<8 or hi>=gray.shape[1]-8:return dict(valid=False,reason='end_search_clipped')
    xx=np.arange(lo,hi+1,dtype=np.float32)
    top=np.polyval(strip['top']['coefficients'],xx);bottom=np.polyval(strip['bottom']['coefficients'],xx)
    yy=(1-fractions[:,None])*top[None,:]+fractions[:,None]*bottom[None,:]
    if np.any(yy<4) or np.any(yy>=gray.shape[0]-4):return dict(valid=False,reason='end_search_clipped')
    samples=cv2.remap(gray,np.tile(xx,(len(fractions),1)),yy.astype(np.float32),cv2.INTER_LINEAR).astype(np.float32)
    smooth=cv2.GaussianBlur(samples,(0,1),1.2)
    gradient=(smooth[:,2:]-smooth[:,:-2])/2
    if side=='right':gradient=-gradient
    # Up to three well-separated signed peaks per cross-strip probe. Negative
    # peaks (e.g. the inner rim) cannot substitute for the outer endcap edge.
    candidates=np.full((len(fractions),3),np.nan)
    for row,g in enumerate(gradient):
        peaks=np.flatnonzero((g[1:-1]>=g[:-2])&(g[1:-1]>g[2:])&(g[1:-1]>=12))+1
        kept=[]
        for k in sorted(peaks,key=lambda k:-g[k]):
            if any(abs(k-v)<7 for v in kept):continue
            kept.append(int(k))
            if len(kept)==3:break
        for n,k in enumerate(kept):
            denominator=float(g[k-1]-2*g[k]+g[k+1])
            delta=0. if abs(denominator)<1e-8 else float(np.clip(.5*(g[k-1]-g[k+1])/denominator,-.5,.5))
            candidates[row,n]=xx[k+1]+delta
    rr,cc=np.where(np.isfinite(candidates));values=candidates[rr,cc];ff=fractions[rr]
    if len(values)<12:return dict(valid=False,reason='insufficient_signed_end_edges')
    ia,ib=np.triu_indices(len(values),1);far=np.abs(ff[ia]-ff[ib])>=.4
    ia,ib=ia[far],ib[far]
    if not len(ia):return dict(valid=False,reason='insufficient_cross_strip_span')
    slopes=(values[ib]-values[ia])/(ff[ib]-ff[ia]);intercepts=values[ia]-slopes*ff[ia]
    mid=(lo+hi)/2;width=float(np.polyval(strip['bottom']['coefficients'],mid)-np.polyval(strip['top']['coefficients'],mid))
    allowed=np.abs(slopes)<=.4*width;slopes,intercepts=slopes[allowed],intercepts[allowed]
    if not len(slopes):return dict(valid=False,reason='end_edge_shear_unsupported')
    residual=np.abs(candidates[:,:,None]-(fractions[:,None,None]*slopes[None,None,:]+intercepts[None,None,:]))
    distance=np.min(np.where(np.isfinite(residual),residual,np.inf),axis=1);supported=distance<=2.5
    eligible=np.flatnonzero((supported.sum(axis=0)>=12)&supported[:2].any(axis=0)&supported[-2:].any(axis=0))
    hypotheses=[]
    for idx in eligible:
        keep=supported[:,idx];chosen=np.nanargmin(np.where(np.isfinite(residual[:,:,idx]),residual[:,:,idx],np.inf),axis=1)
        observed=candidates[np.arange(len(fractions)),chosen]
        fit=np.polyfit(fractions[keep],observed[keep],1)
        error=np.abs(observed-np.polyval(fit,fractions));keep=np.isfinite(observed)&(error<=2.5)
        if keep.sum()<12 or not keep[:2].any() or not keep[-2:].any():continue
        center=float(np.polyval(fit,.5))
        if any(abs(center-h['center_x'])<=2 for h in hypotheses):continue
        xs=np.polyval(fit,fractions).astype(np.float32)
        def sample_shift(shift,probe_fractions=fractions):
            xmap=np.polyval(fit,probe_fractions).astype(np.float32)+shift
            ymap=(1-probe_fractions)*np.polyval(strip['top']['coefficients'],xmap)+probe_fractions*np.polyval(strip['bottom']['coefficients'],xmap)
            return cv2.remap(gray,xmap[:,None],ymap[:,None].astype(np.float32),cv2.INTER_LINEAR).ravel().astype(float)
        contrast=(sample_shift(6)-sample_shift(-6))*(1 if side=='left' else -1)
        if np.mean(contrast>=25)<.8 or np.median(contrast)<25:continue
        # A tool/shadow inside the trough can span all middle probes. The
        # endpoint must also join both outer rims in this same frame.
        corners=np.asarray([.025,.975],np.float32)
        rim_contrast=(sample_shift(6,corners)-sample_shift(-6,corners))*(1 if side=='left' else -1)
        if np.any(rim_contrast<25):continue
        hypotheses.append(dict(center_x=center,x_by_strip_fraction=fit.tolist(),support_count=int(keep.sum()),
            total_probes=len(fractions),median_contrast=float(np.median(contrast)),rim_connection_contrast=rim_contrast.tolist(),
            residual_p95_px=float(np.quantile(error[keep],.95))))
    if not hypotheses:return dict(valid=False,reason='no_supported_endcap')
    span=max(h['center_x'] for h in hypotheses)-min(h['center_x'] for h in hypotheses)
    if span>4:return dict(valid=False,reason='ambiguous_endcap_edges',hypotheses=hypotheses)
    best=max(hypotheses,key=lambda h:(h['support_count'],-h['residual_p95_px']))
    # Detect a crop boundary even if it happens to create a bright step.
    extremes=np.polyval(best['x_by_strip_fraction'],[0.,1.])
    if np.any(extremes<=8) or np.any(extremes>=gray.shape[1]-8):return dict(valid=False,reason='endcap_at_image_border')
    return dict(valid=True,reason='provisional_signed_endcap',**best)


def detect_trough_ends(gray,strip):
    if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('Expected uint8 grayscale image')
    out=dict(valid=False,endpoint_identity_qualified=False,measurement_valid=False,
             coordinate_system='distorted_image_strip_fraction',physical_positive_direction_known=False)
    if not strip.get('valid'):return out|dict(reason='side_reference_unavailable')
    left=_endcap(gray,strip,'left');right=_endcap(gray,strip,'right')
    out.update(left=left,right=right)
    if not left['valid'] or not right['valid']:return out|dict(reason='endcap_pair_unavailable')
    corners=[]
    for end in [left,right]:
        xs=np.polyval(end['x_by_strip_fraction'],[0.,1.])
        corners.append([[float(xs[0]),float(np.polyval(strip['top']['coefficients'],xs[0]))],
                        [float(xs[1]),float(np.polyval(strip['bottom']['coefficients'],xs[1]))]])
    spans=np.asarray(corners[1])[:,0]-np.asarray(corners[0])[:,0]
    if np.any(spans<=.65*(strip['roi'][2] if 'roi' in strip else gray.shape[1])):
        return out|dict(reason='endcap_pair_span_unsupported')
    return out|dict(valid=True,reason='provisional_current_endcap_pair',corners=corners)


def image_strip_coordinate(strip,ends,point):
    """Screen-left-origin chart only; not perspective rectification or metres."""
    out=dict(valid=False,metric_valid=False,coordinate_system='distorted_image_strip_fraction')
    if not strip.get('valid') or not ends.get('valid'):return out|dict(reason='reference_unavailable')
    p=np.asarray(point,float)
    if p.shape!=(2,) or not np.isfinite(p).all():return out|dict(reason='invalid_point')
    if local_trough_width(strip,p) is None:return out|dict(reason='local_side_support_unavailable')
    x,y=p;top=float(np.polyval(strip['top']['coefficients'],x));bottom=float(np.polyval(strip['bottom']['coefficients'],x))
    if bottom<=top:return out|dict(reason='invalid_side_geometry')
    fraction=(y-top)/(bottom-top)
    if not 0<=fraction<=1:return out|dict(reason='outside_side_pair')
    left=float(np.polyval(ends['left']['x_by_strip_fraction'],fraction))
    right=float(np.polyval(ends['right']['x_by_strip_fraction'],fraction))
    if right<=left:return out|dict(reason='invalid_end_pair')
    q=(x-left)/(right-left)
    if not 0<=q<=1:return out|dict(reason='outside_end_pair')
    return out|dict(valid=True,reason='provisional_image_strip_coordinate',q_image=float(q),cross_strip_fraction=float(fraction))
