"""Controlled size/phase/noise/clipping/competition audit of frozen glint code.

Analytic encoded 8-bit images, not optical rendering, new real ground truth,
camera noise characterization or sphere-center accuracy. Radius is the ideal
continuous min-RGB=240 contour before noise, not the LED's physical radius.
"""
import argparse,hashlib,json,shutil
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from white_glint import GlintConfig,detect_white_glint

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(v):return dict(n=len(v),min=float(np.min(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if len(v) else None
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--real-observations',type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(exist_ok=False);config=GlintConfig(**read(a.model)['detector_config'])
    repo=Path(__file__).resolve().parents[2];frozen=dict(scope=__doc__,model_sha256=sha(a.model),detector_sha256=sha(repo/'v2/tools/white_glint.py'),script_sha256=sha(Path(__file__)),
        config=read(a.model)['detector_config'],real_observations_sha256=sha(a.real_observations),seed=20261121,no_detector_changes=True,new_real_labels=0)
    (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2)+'\n');shutil.copy2(repo/'v2/tools/white_glint.py',a.output/'white_glint.frozen.py')
    yy,xx=np.mgrid[:120,:120];coarse=dict(box=[20,20,100,100]);bg=70.;peak=255.;q=(config.threshold-bg)/(peak-bg)
    def field(center,r,power=2):return bg+(peak-bg)*np.exp(np.log(q)*(np.hypot(xx-center[0],yy-center[1])/r)**power)
    def encode(values,seed=None,sigma=0):
        image=np.repeat(values[:,:,None],3,axis=2)
        if sigma:image+=np.random.default_rng(seed).normal(0,sigma,image.shape)
        return np.clip(np.rint(image),0,255).astype(np.uint8)
    radii=[.35,.5,.75,1.,1.25,1.5,2.,3.,4.,5.,6.,8.,10.,12.,14.,16.,18.,20.,24.,28.]
    phases=[.1,.3,.6,.9];rows=[]
    for shape,power in [('gaussian',2),('flat_core',4)]:
        for sigma in [0.,2.55]:
            for radius in radii:
                for px in phases:
                    for py in phases:
                        truth=np.array([60+px,60+py]);values=field(truth,radius,power)
                        for rep in range(1 if sigma==0 else 4):
                            seed=20261121+len(rows);im=encode(values,seed,sigma);result=detect_white_glint(im,coarse,config)
                            rows.append(dict(shape=shape,sigma=sigma,radius_240_px=radius,truth=truth.tolist(),seed=seed,repeat=rep,detected=result['center'] is not None,
                                center=result['center'],error_px=float(np.linalg.norm(np.asarray(result['center'])-truth)) if result['center'] is not None else None,
                                area_px=result.get('selected',{}).get('area_px'),reason=result['reason']))
    grouped=[]
    for shape in ['gaussian','flat_core']:
        for sigma in [0.,2.55]:
            for r in radii:
                rr=[v for v in rows if (v['shape'],v['sigma'],v['radius_240_px'])==(shape,sigma,r)]
                grouped.append(dict(shape=shape,sigma=sigma,radius_240_px=r,trials=len(rr),detected=sum(v['detected'] for v in rr),error_px=stats([v['error_px'] for v in rr if v['error_px'] is not None]),area_px=stats([v['area_px'] for v in rr if v['area_px'] is not None]),reasons=dict(Counter(v['reason'] for v in rr))))
    # Fixed intended feature, move it toward the relative ellipse boundary.
    clipping=[]
    for r in [4.,8.,12.]:
        for dx in [0.,10.,18.,22.,26.,30.,33.,36.]:
            truth=np.array([60.3+dx,60.6]);result=detect_white_glint(encode(field(truth,r)),coarse,config)
            clipping.append(dict(radius_240_px=r,offset_x_px=dx,truth=truth.tolist(),center=result['center'],error_px=float(np.linalg.norm(np.asarray(result['center'])-truth)) if result['center'] is not None else None,reason=result['reason'],area_px=result.get('selected',{}).get('area_px')))
    # The intended spot identity stays A. Only B's area changes, at same peak.
    competition=[];ca=np.array([47.3,57.6]);cb=np.array([73.3,57.6])
    for rb in [2.,3.,3.5,3.8,4.,4.2,4.5,5.,6.,8.]:
        result=detect_white_glint(encode(np.maximum(field(ca,4.,4),field(cb,rb,4))),coarse,config)
        selected=None if result['center'] is None else 'A' if np.linalg.norm(np.asarray(result['center'])-ca)<np.linalg.norm(np.asarray(result['center'])-cb) else 'B'
        competition.append(dict(radius_A=4.,radius_B=rb,intended_identity='A',selected_identity=selected,reason=result['reason'],center=result['center'],candidates=result['candidates']))
    actual=read(a.real_observations);valid=[r for r in actual if r['raw_glint_center'] is not None]
    area=np.array([r['glint']['selected']['area_px'] for r in valid]);fraction=np.array([r['glint']['selected']['area_px']/((r['chosen_coarse']['box'][2]-r['chosen_coarse']['box'][0])*(r['chosen_coarse']['box'][3]-r['chosen_coarse']['box'][1])) for r in valid])
    real=dict(n=len(valid),area_px=stats(area),equivalent_diameter_px=stats(2*np.sqrt(area/np.pi)),area_fraction_of_box=stats(fraction),qualified_accuracy=False)
    report=dict(**frozen,real=real,size_groups=grouped,clipping=clipping,competition=competition,synthetic_trials=len(rows),runtime_benchmarked=False)
    for name,value in [('summary.json',report),('synthetic-trials.json',rows)]: (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    # Standard static figure: availability and conditional synthetic centroid error.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for shape,style in [('gaussian','-'),('flat_core','--')]:
        for sigma,col in [(0.,'#4077b5'),(2.55,'#d99231')]:
            rr=[r for r in grouped if r['shape']==shape and r['sigma']==sigma];x=[2*r['radius_240_px'] for r in rr];label=f'{shape}, noise {sigma:g}'
            axes[0].plot(x,[r['detected']/r['trials'] for r in rr],style,color=col,label=label)
            axes[1].plot(x,[r['error_px']['p95'] if r['error_px'] else np.nan for r in rr],style,color=col,label=label)
    for r in [4.,8.,12.]:
        rr=[v for v in clipping if v['radius_240_px']==r];axes[2].plot([v['offset_x_px'] for v in rr],[v['error_px'] if v['error_px'] is not None else np.nan for v in rr],'-o',label=f'core radius {r:g}px')
    for ax in axes:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set(xlabel='Ideal 240-contour diameter / px',ylabel='Detection fraction',title='Centered 80x80 ROI: synthetic only',ylim=(-.03,1.03));axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Ideal 240-contour diameter / px',ylabel='Conditional centroid error P95 / px',title='Only detected cases; not ball-center error')
    axes[2].set(xlabel='Offset from ROI center / px',ylabel='Centroid error / px',title='Support clipping can retain biased output');axes[2].legend(fontsize=8)
    fig.savefig(a.output/'size-sensitivity.png',dpi=160);plt.close(fig)
    # Human-readable synthetic panel with measured centers and fixed support.
    panels=[]
    examples=[('small',np.array([60.3,60.6]),.75),('normal',np.array([60.3,60.6]),5.),('large',np.array([60.3,60.6]),18.),('clipped',np.array([90.3,60.6]),8.)]
    for label,truth,r in examples:
        im=encode(field(truth,r));result=detect_white_glint(im,coarse,config);view=cv2.resize(im,(360,360),interpolation=cv2.INTER_NEAREST)
        cv2.ellipse(view,(180,180),(round(33.6*3),round(33.6*3)),0,0,360,(90,180,90),1)
        cv2.drawMarker(view,tuple(np.rint(truth*3).astype(int)),(255,210,40),cv2.MARKER_CROSS,18,2)
        if result['center'] is not None:cv2.drawMarker(view,tuple(np.rint(np.asarray(result['center'])*3).astype(int)),(40,180,255),cv2.MARKER_CROSS,14,1)
        cv2.putText(view,label+' r='+str(r),(8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        cv2.putText(view,result['reason'],(8,348),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1);panels.append(view)
    cv2.imwrite(str(a.output/'synthetic-contact.jpg'),np.hstack(panels))
    assert sha(repo/'v2/tools/white_glint.py')==frozen['detector_sha256'];print(json.dumps(dict(real=real,synthetic_trials=len(rows),clipping=clipping,competition=[{k:v for k,v in r.items() if k!='candidates'} for r in competition])),flush=True)

if __name__=='__main__':main()
