"""Offline tilt-free range from a YOLO seed and the projected steel-ball outline."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from train_yolo_steel3mm import center, error, stress


def sphere_xz(u,diameter,k,radius):
    """Exact pinhole inverse on the calibrated plane Y=0; u is a pixel-edge coordinate."""
    fy=k[1][1]
    q=2*radius*fy/diameter
    z=np.hypot(q,radius)
    x=((u-.5-k[0][2])/k[0][0])*(q*q/z)
    return np.array([x,z])


def refine(im,u,diameter,k,background=None):
    # Only evaluate the expected outline on the calibrated horizontal motion
    # line. Mirror reflections may reverse contrast around the real boundary.
    uc=u-.5
    cy=k[1][2]
    x0,x1=max(0,int(uc)-15),min(im.shape[1],int(uc)+16)
    y0,y1=max(0,int(cy)-15),min(im.shape[0],int(cy)+16)
    src=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32)
    src=cv2.GaussianBlur(src,(3,3),.55)
    gx=cv2.Sobel(src,-1,1,0,ksize=3,scale=.125)
    gy=cv2.Sobel(src,-1,0,1,ksize=3,scale=.125)
    t=np.linspace(0,2*np.pi,32,endpoint=False)
    tx,ty=np.cos(t),np.sin(t)
    radii=np.arange(max(2.5,diameter/2-2.),min(8.,diameter/2+2.)+.001,.10)
    if not len(radii):
        return None
    xx,rr=np.meshgrid(uc+np.arange(-3,3.01,.125),radii)
    c=xx.ravel()[:,None]
    r=rr.ravel()[:,None]
    # Exact horizontal/vertical axis ratio for a perspective sphere on Y=0.
    fx,fy=k[0][0],k[1][1]
    m=(c-k[0][2])/fx
    aspect=(fx/fy)*np.sqrt(1+m*m/(1+(r/fy)**2))
    nx,ny=tx/aspect,ty
    nn=np.hypot(nx,ny)
    nx,ny=nx/nn,ny/nn
    if background is not None:
        # Diagnostic with a matched empty-slot reference, not an assumed
        # input for the deployed detector. Limit the influence of hot spots.
        patch=im[y0:y1,x0:x1].astype(np.float32)
        delta=np.max(np.abs(patch-background[y0:y1,x0:x1]),axis=2)
        weight=np.clip((delta-5)/16,0,1)
        py,px=np.mgrid[y0:y1,x0:x1]
        d=np.hypot((px.ravel()-c)/aspect,py.ravel()-cy)
        mask=np.clip(.5+r-d,0,1)
        score=(2*(mask@weight.ravel()))/(mask.sum(1)+weight.sum()+1e-6)
        best=int(np.argmax(score))
        return float(c[best,0]+.5),float(r[best,0]*2)
    sx=np.ascontiguousarray(c+r*aspect*tx-x0,dtype=np.float32)
    sy=np.ascontiguousarray(c*0+r*ty+cy-y0,dtype=np.float32)
    sample=lambda a:cv2.remap(a,sx,sy,cv2.INTER_LINEAR)
    edges=np.abs(sample(gx)*nx+sample(gy)*ny)
    quarters=edges.reshape(-1,4,8).mean(2)
    scores=.7*quarters.mean(1)+.3*quarters.min(1)
    best=int(np.argmax(scores))
    return float(c[best,0]+.5),float(r[best,0]*2)


def profile_refine(im,u,diameter,k):
    """Score the outer transition across opposite sectors of the ellipse."""
    uc,cy=u-.5,k[1][2]
    x0,y0=int(uc)-16,int(cy)-16
    if x0<0 or y0<0 or x0+33>im.shape[1] or y0+33>im.shape[0]:
        return None
    src=im[y0:y0+33,x0:x0+33].astype(np.float32)
    src=cv2.GaussianBlur(src,(3,3),.45)
    tx,ty=np.cos(np.arange(32)*np.pi/16),np.sin(np.arange(32)*np.pi/16)
    rad=np.arange(max(2.5,diameter/2-1.5),min(8.,diameter/2+1.5)+.001,.125)
    if not len(rad):
        return None
    xx,rr=np.meshgrid(uc+np.arange(-2.5,2.501,.25),rad)
    c=xx.ravel()[:,None]
    r=rr.ravel()[:,None]
    fx,fy=k[0][0],k[1][1]
    aspect=(fx/fy)*np.sqrt(1+((c-k[0][2])/fx)**2/(1+(r/fy)**2))

    def sample(offset):
        x=(c+(r+offset)*aspect*tx-x0).astype(np.float32)
        y=(c*0+(r+offset)*ty+cy-y0).astype(np.float32)
        return cv2.remap(src,x,y,cv2.INTER_LINEAR)

    a,b=.5*(sample(-1.)+sample(-.5)),sample(.6)
    c_out,d_out=sample(1.45),sample(2.5)
    # The outer strip must be more consistent than the inside-to-outside
    # transition. Contrast polarity can differ on either side of a mirror ball.
    jump=np.max(np.abs(a-.5*(b+c_out)),axis=2)
    outer=np.maximum(np.max(np.abs(b-c_out),axis=2),np.max(np.abs(c_out-d_out),axis=2))
    evidence=np.clip((jump-outer-2.)/(outer+4.),0,3)
    sectors=evidence.reshape(-1,8,4).mean(2)
    pairs=np.minimum(sectors[:,:4],sectors[:,4:])
    prior=.12*(r[:,0]-diameter/2)**2
    scores=.6*pairs.mean(1)+.4*sectors.mean(1)-prior
    best=int(np.argmax(scores))
    fit=(float(c[best,0]+.5),float(r[best,0]*2))
    accepted=(np.count_nonzero(pairs[best]>=.25)>=2 and scores[best]>=.28
              and 0<best//xx.shape[1]<len(rad)-1)
    return fit, bool(accepted)


def truth_xz(r):
    # Encoder pose is used only to construct ground truth for this replay.
    s,t,h=r['s_m'],r['theta_rad'],r['normal_offset_m']
    c=np.cos(t)
    n=np.sin(t)
    x,z=np.asarray(r['pivot_m'])-np.asarray(r['camera_m'])
    return np.array([x+s*c-h*n,-(z+s*n+h*c)])


def stats(values):
    a=np.asarray(values)
    return dict(count=len(a),abs_x_median_mm=float(np.median(a[:,0])),
        abs_x_p95_mm=float(np.quantile(a[:,0],.95)),abs_z_median_mm=float(np.median(a[:,1])),
        abs_z_p95_mm=float(np.quantile(a[:,1],.95)),within_5mm_depth=int(np.sum(a[:,1]<=5)),
        within_10mm_depth=int(np.sum(a[:,1]<=10)))


def pixel_stats(values):
    a=np.asarray(values)
    return dict(count=len(a),median_px=float(np.median(a)),p95_px=float(np.quantile(a,.95)),
                within_1px=int(np.sum(a<=1)),within_2px=int(np.sum(a<=2)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('render','detections','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--threshold',type=float,default=.2)
    a=p.parse_args()
    manifest=json.loads((a.render/'manifest.json').read_text())
    k,radius=manifest['k'],manifest['radius_m']
    trace=json.loads(a.detections.read_text())
    methods=('ideal_outline','yolo_box','pixel_refine','pixel_refine_oracle_seed','matched_empty_diagnostic',
             'outer_profile','outer_profile_accepted')
    result={m:[] for m in methods}
    horizontal={m:[] for m in (*methods,'yolo_on_profile_accepted')}
    raw_box_2d=[]
    frame_results=[]
    negative_profile=dict(candidates=0,accepted=0)
    backgrounds={}
    for scene in {r['scene'] for r in trace}:
        refs=[cv2.imread(str(a.render/r['path'])) for r in trace
              if r['scene']==scene and r['negative_type']=='empty']
        if refs and all(im is not None for im in refs):
            backgrounds[scene]=np.median(refs,axis=0).astype(np.float32)
    for i,r in enumerate(trace):
        if not r['candidates']:
            continue
        det=r['candidates'][0]
        b,truth=det['box'],r['box']
        if det['confidence']<a.threshold or (truth is not None and error(b,truth)>8):
            continue
        im=cv2.imread(str(a.render/r['path']))
        if im is None:
            raise OSError(r['path'])
        im=stress(im,7200+i)
        bbox=center(b)[0],b[3]-b[1]
        profile=profile_refine(im,*bbox,k)
        if truth is None:
            negative_profile['candidates']+=1
            negative_profile['accepted']+=bool(profile and profile[1])
            continue
        ideal=center(truth)[0],truth[3]-truth[1]
        bg=backgrounds.get(r['scene'])
        measurement=(ideal,bbox,refine(im,*bbox,k),refine(im,*ideal,k),
                     refine(im,*bbox,k,bg) if bg is not None else None,
                     profile[0] if profile else None, profile[0] if profile and profile[1] else None)
        target=truth_xz(r)
        # Ground truth is the projection of the physical center, not the
        # midpoint of the apparent silhouette. Keep this error independent
        # of the metric range error above.
        tu=k[0][0]*target[0]/target[1]+k[0][2]+.5
        tv=k[1][2]+.5
        raw_box_2d.append(float(np.hypot(bbox[0]-tu,center(b)[1]-tv)))
        row=dict(path=r['path'],scene=r['scene'],truth_xz_m=target.tolist(),true_center_px=[tu,tv])
        for method,fit in zip(methods,measurement):
            if fit is None:
                continue
            estimate=sphere_xz(*fit,k,radius)
            mm=(1000*np.abs(estimate-target)).tolist()
            if method=='yolo_box':
                u=fit[0]
                if profile and profile[1]:
                    horizontal['yolo_on_profile_accepted'].append(abs(u-tu))
            else:
                u=k[0][0]*estimate[0]/estimate[1]+k[0][2]+.5
            horizontal[method].append(abs(u-tu))
            result[method].append(mm)
            row[method]=dict(diameter_px=fit[1],error_mm=mm,center_x_px=u,abs_center_x_error_px=abs(u-tu))
        frame_results.append(row)
    summary=dict(positive_frames=sum(r['box'] is not None for r in trace),
        valid_yolo_seeds=len(frame_results),threshold=a.threshold,
        negative_profile=negative_profile,metrics={m:stats(r) for m,r in result.items() if r},
        horizontal_center={m:pixel_stats(r) for m,r in horizontal.items() if r},
        raw_yolo_center_2d=pixel_stats(raw_box_2d) if raw_box_2d else None,frames=frame_results)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='frames'},indent=2))


if __name__=='__main__':
    main()
