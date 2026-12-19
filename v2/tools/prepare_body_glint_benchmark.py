"""Stratified, hashed same-frame fixtures for conditional CAM2 timing."""
import argparse,hashlib,json,shutil
from pathlib import Path
import av,cv2,numpy as np
from target_lock import TargetLock

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def evenly(rows,n):
    if len(rows)<n:raise ValueError('Not enough samples')
    return [rows[i] for i in np.linspace(0,len(rows)-1,n).round().astype(int)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['previous','current','model','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--current-audit',default='strict');p.add_argument('--current-only',action='store_true');p.add_argument('--additional-frames',type=int,nargs='*',default=[])
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(exist_ok=False)
    repo=Path(__file__).resolve().parents[2];model=read(a.model);samples=[];sources=[]
    names=['benchmark_body_glint.py','white_glint.py','white_trough_region.py','target_lock.py','maixcam2_yolo_raw.py']
    for name in names:shutil.copy2(repo/'v2/tools'/name,a.output/name)
    jobs=[('previous',a.previous,a.previous/'macro-diagnostic/observations.json'),('current',a.current,a.current/a.current_audit/'observations.json')]
    if a.current_only:jobs=jobs[1:]
    for label,root,observations in jobs:
        rows=read(observations);tracker=TargetLock();states={}
        for row in rows:
            states[row['frame']]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in vars(tracker).items()}
            lock=tracker.step(row['time_s'],row['eligible_candidates'],geometry_known=row['scene_region']['valid'])
            assert lock==row['lock']
        if label=='previous':
            chosen=[(r,'previous_zoom_macro') for r in evenly([r for r in rows if r['coarse_source']=='diagnostic_macro_dark_roi'],8)]
            chosen += [(r,'previous_normal_yolo') for r in evenly([r for r in rows if r['coarse_source']=='yolo'],12)]
            chosen += [(r,'previous_missing') for r in evenly([r for r in rows if r['coarse_source']=='none'],4)]
        else:
            selected={r['frame']:r for r in evenly(rows,12)}
            for frame in a.additional_frames:selected[frame]=rows[frame]
            chosen=[(r,'current_normal_yolo' if r['coarse_source']=='yolo' else 'current_missing') for r in selected.values()]
        by={r['frame']:(r,stratum) for r,stratum in chosen};video=root/'source.mp4'
        assert sha(video)==read(root/'media.json')['sha256']
        sources.append(dict(label=label,video=str(video),video_sha256=sha(video),observations=str(observations),observations_sha256=sha(observations)))
        with av.open(str(video)) as c:
            for i,f in enumerate(c.decode(video=0)):
                if i not in by:continue
                row,stratum=by[i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(row['pts'],row['time_base'])
                image=f.to_ndarray(format='bgr24');stem=f'{label}-F{i:04d}';filename=stem+'.png';assert cv2.imwrite(str(a.output/filename),image)
                tiles=[]
                for setting,(x,y,w,h) in [('full',(0,0,1920,1080)),('band',(0,200,1920,880))]:
                    scale=320/max(w,h);rw,rh=round(w*scale),round(h*scale);px,py=(320-rw)//2,(320-rh)//2
                    tile=np.full((320,320,3),114,np.uint8);tile[py:py+rh,px:px+rw]=cv2.resize(image[y:y+h,x:x+w],(rw,rh))
                    name=stem+'-'+setting+'.png';assert cv2.imwrite(str(a.output/name),tile);tiles.append(name)
                selected=row['chosen_coarse'];patch=None;origin=None;local=None
                if selected:
                    box=np.asarray(selected['box'],float);x0,y0=np.maximum(0,np.floor(box[:2]).astype(int));x1,y1=np.minimum([1920,1080],np.ceil(box[2:]).astype(int))
                    origin=[int(x0),int(y0)];local=(box-np.tile(origin,2)).tolist();patch=stem+'-patch.png';assert cv2.imwrite(str(a.output/patch),image[y0:y1,x0:x1])
                files=[filename,*tiles]+([patch] if patch else [])
                samples.append(dict(id=stem,stratum=stratum,image=filename,image_shape=list(image.shape),tiles=tiles,patch=patch,origin=origin,box_local=local,
                    input_sha256={n:sha(a.output/n) for n in files},proposals=row['candidates'],lock_before=states[i],time_s=row['time_s'],macro_diagnostic=label=='previous',
                    expected_region=row['scene_region'],expected_source=row['coarse_source'],expected_glint=row['raw_glint_center'],pts=row['pts'],time_base=row['time_base']))
    fixture=dict(scope=__doc__,sampling='Previous: 8 zoomed + 12 normal + 4 missing, unless current-only. Current: 12 uniformly spaced frames plus explicitly listed stress frames. Stratified timings, not full-sequence latency distribution.',sources=sources,additional_frames=a.additional_frames,
        samples=samples,detector_config=model['detector_config'],detector_model_sha256=sha(a.model),npu_model_sha256='5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c',
        algorithm_sha256={n:sha(a.output/n) for n in names},decoded_input_bytes=sum(int(np.prod(s['image_shape'])) for s in samples))
    if a.current_only:
        manifest=read(a.current/a.current_audit/'audit-frozen.json')
        if manifest.get('fixed_region'):
            fixture['fixed_scene_region']=dict(valid=True,reason='fixed_scene_roi_setup_assumption',box=manifest['fixed_region']['box'],measurement_valid=False)
            fixture['fixed_region_setup']=manifest['fixed_region']
    (a.output/'fixture.json').write_text(json.dumps(fixture,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(samples=len(samples),decoded_input_bytes=fixture['decoded_input_bytes'],fixture_sha256=sha(a.output/'fixture.json'))),flush=True)

if __name__=='__main__':main()
