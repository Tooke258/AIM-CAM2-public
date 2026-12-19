"""New CAM2 body-light video: frozen desk-glint DETECTION, uncalibrated rays.

Desk-light mapping is kept as an explicitly invalid cross-light/zoom diagnostic.
No new manual truth or compensation fitting is invented. Coarse association
uses current predictions only; historical predictions never fill observations.
"""
import argparse,json,hashlib,time,shutil
from collections import Counter,defaultdict
from pathlib import Path
import av,cv2,numpy as np
from white_glint import GlintConfig,detect_white_glint
from white_glint_mapping import predict
from paired_boundary_calibration import PairGeometry
from target_lock import TargetLock
from analyze_direct_pseudo import stats,sha
from white_trough_region import detect_region,inside_region,macro_dark_roi
from glint_candidate_gate import disambiguate_glint
from moving_white_trough import detect_moving_white_region

def read(p):return json.loads(p.read_text())
def iou(a,b):
    x=np.maximum(a[:2],b[:2]);y=np.minimum(a[2:],b[2:]);area=float(np.maximum(y-x,0).prod());return area/max(1e-9,float((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1]))-area)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--scene-gate',action='store_true');p.add_argument('--macro-roi-diagnostic',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--desk-model',type=Path);p.add_argument('--app-zoom',choices=['present','absent','unknown'],default='present');p.add_argument('--fixed-region',type=Path);p.add_argument('--coarse-path',type=Path);p.add_argument('--settings',nargs='+');p.add_argument('--glint-association-gate',action='store_true');p.add_argument('--require-current-glint',action='store_true');p.add_argument('--scene-mode',choices=['horizontal','moving-white'],default='horizontal');p.add_argument('--minimum-candidate-y',type=float,default=200.);a=p.parse_args();root=a.root;repo=Path(__file__).resolve().parents[2];cv2.setNumThreads(1)
    if a.macro_roi_diagnostic and not a.scene_gate:raise ValueError('Macro diagnosis needs a current trough region')
    output=a.output or (root/'scene-gated' if a.scene_gate else root);output.mkdir(exist_ok=True)
    source=root/'source.mp4';coarse_path=a.coarse_path or root/'coarse/coarse.json';data=read(coarse_path)
    assert sha(source)==data['video_sha256']
    if (root/'media.json').exists():assert sha(source)==read(root/'media.json')['sha256']
    model_path=a.desk_model or root.parent/'cam2-white-glint-20261121/model.frozen-before-evaluation.json';model=read(model_path);config=GlintConfig(**model['detector_config'])
    geometry=PairGeometry(read(repo/'v2/configs/cam2-bearing-brown4-candidate-20261119.json'));assert geometry.fingerprint==model['camera_model_fingerprint']
    fixed=read(a.fixed_region) if a.fixed_region else None
    if fixed:
        if not a.scene_gate or a.app_zoom!='absent' or fixed['source_sha256']!=sha(source):raise ValueError('Fixed ROI needs matching no-zoom source and scene gate')
        fixed_box=np.asarray(fixed['box'],float)
        if fixed_box.shape!=(4,) or not np.isfinite(fixed_box).all() or np.any(fixed_box[2:]<=fixed_box[:2]):raise ValueError('Invalid fixed region')
    (output/'audit-sources').mkdir(exist_ok=False)
    names=['audit_onboard_glint.py','white_glint.py','white_glint_mapping.py','target_lock.py','paired_boundary_calibration.py','pixel_bearing.py','rail_spatial.py','white_trough_region.py','glint_candidate_gate.py','moving_white_trough.py']
    for n in names:shutil.copy2(repo/'v2/tools'/n,output/'audit-sources'/n)
    frozen={n:sha(output/'audit-sources'/n) for n in names};shutil.copy2(model_path,output/'desk-model.frozen.json')
    manifest=dict(scope=__doc__,source_sha256=sha(source),coarse_sha256=sha(coarse_path),desk_model_sha256=sha(model_path),algorithm_sha256=frozen,
        lighting='body light; desk lamp off',user_reports_focus_resolution_unchanged=True,user_reports_app_zoom={'present':True,'absent':False,'unknown':None}[a.app_zoom],
        old_intrinsics_valid_under_zoom=False if a.app_zoom=='present' else None,old_mapping_qualified=False,new_calibration_performed=False,new_manual_references=0,scene_gate=a.scene_gate,macro_roi_diagnostic=a.macro_roi_diagnostic,adopted=False)
    manifest['fixed_region']=fixed
    manifest['glint_association_gate']=a.glint_association_gate
    manifest.update(scene_mode=a.scene_mode,minimum_candidate_y=a.minimum_candidate_y)
    manifest['require_current_glint']=a.require_current_glint
    settings=a.settings or sorted(set(r['setting'] for r in data['frames']))
    if not settings or len(set(settings))!=len(settings) or not set(settings)<=set(r['setting'] for r in data['frames']):raise ValueError('Invalid detector settings')
    manifest['detector_settings']=settings
    if a.fixed_region:shutil.copy2(a.fixed_region,output/'fixed-region.frozen.json');manifest['fixed_region_sha256']=sha(a.fixed_region)
    (output/'audit-frozen.json').write_text(json.dumps(manifest,indent=2)+'\n');by=defaultdict(list)
    for r in data['frames']:
        if r['setting'] in settings:by[r['frame']].append(r)
    tracker=TargetLock();rows=[];last_pts=None
    with av.open(str(source)) as video:
        for i,f in enumerate(video.decode(video=0)):
            if sorted(r['setting'] for r in by[i])!=sorted(settings):raise ValueError('Missing/repeated same-frame detector setting')
            image=f.to_ndarray(format='bgr24');t=float(f.pts*f.time_base);assert last_pts is None or t>last_pts;last_pts=t
            if fixed and (np.any(fixed_box[:2]<0) or fixed_box[2]>image.shape[1] or fixed_box[3]>image.shape[0]):raise ValueError('Fixed region outside delivered image')
            scene_start=time.perf_counter_ns();region=dict(valid=True,reason='fixed_scene_roi_setup_assumption',box=fixed['box'],measurement_valid=False) if fixed else (detect_moving_white_region(image) if a.scene_mode=='moving-white' else detect_region(image)) if a.scene_gate else dict(valid=True,reason='scene_gate_disabled');scene_end=time.perf_counter_ns();candidates=[]
            for entry in by[i]:
                assert (entry['pts'],entry['time_base'])==(f.pts,[f.time_base.numerator,f.time_base.denominator])
                for c in entry['candidates']:
                    box=np.asarray(c['box'],float);center=(box[:2]+box[2:])/2
                    if c['confidence']>=.2 and np.isfinite(box).all() and np.all(box[2:]>box[:2]) and 0<=center[0]<image.shape[1] and a.minimum_candidate_y<=center[1]<image.shape[0]:candidates.append(dict(c,center=center.tolist(),setting=entry['setting']))
            kept=[]
            for c in sorted(candidates,key=lambda c:-c['confidence']):
                if all(iou(np.asarray(c['box']),np.asarray(k['box']))<.5 for k in kept):kept.append(c)
            rejected_scene=[c for c in kept if a.scene_gate and not inside_region(c['center'],region)]
            eligible=[c for c in kept if not a.scene_gate or inside_region(c['center'],region)]
            scene_eligible=eligible;gate_start=time.perf_counter_ns();probe_cache=[];gate_info=dict(applied=False,reason='disabled')
            if a.glint_association_gate or a.require_current_glint:eligible,gate_info,probe_cache=disambiguate_glint(image,eligible,config,require_current=a.require_current_glint)
            gate_end=time.perf_counter_ns()
            lock=tracker.step(t,eligible,geometry_known=not a.scene_gate or region.get('valid',False));chosen=None
            if lock['current_target_observed']:
                chosen=min(eligible,key=lambda c:float(np.linalg.norm(np.asarray(c['center'])-lock['coarse_center'])))
            if chosen is None and a.macro_roi_diagnostic:chosen=macro_dark_roi(image,region)
            start=time.perf_counter_ns();cached=next((g for c,g in probe_cache if c is chosen),None);glint=cached if cached is not None else detect_white_glint(image,chosen,config);end=time.perf_counter_ns();trial=None
            if glint['center'] is not None:
                ray=geometry.center(glint['center'])['normalized_xy'];mapped=predict(model,ray);trial=geometry.bearing.camera.project([*mapped,1.]).tolist();state='BODY_GLINT_RAW'
            else:state=('DIAGNOSTIC_ROI_CENTER' if chosen.get('setting')=='diagnostic_macro_dark_roi' else 'YOLO_CENTER') if chosen is not None else 'NO_OBSERVATION'
            box_diameter=float(np.mean(np.asarray(chosen['box'])[2:]-chosen['box'][:2])) if chosen else None
            rows.append(dict(frame=i,pts=f.pts,time_base=[f.time_base.numerator,f.time_base.denominator],time_s=t,source=state,
                raw_glint_center=glint['center'],coarse_center=chosen['center'] if chosen else None,chosen_coarse=chosen,coarse_diameter_px=box_diameter,
                glint=glint,lock=lock,candidates=kept,scene_region=region,rejected_scene=rejected_scene,eligible_candidates=eligible,coarse_source='diagnostic_macro_dark_roi' if chosen and chosen.get('setting')=='diagnostic_macro_dark_roi' else 'yolo' if chosen else 'none',old_desk_mapping_trial=trial,old_desk_mapping_valid=False,
                observation_quality='raw_glint_uncalibrated' if glint['center'] is not None else 'coarse_yolo' if chosen else 'none',
                detector_ms=(end-start)/1e6,scene_region_ms=(scene_end-scene_start)/1e6,measurement_valid=False,angle_valid=False,prediction_used=False))
            rows[-1].update(candidate_gate=gate_info,candidate_gate_ms=(gate_end-gate_start)/1e6,scene_eligible_candidates=scene_eligible)
            if i%250==0:print('BODY_LIGHT',i,dict(Counter(r['source'] for r in rows)),flush=True)
    assert set(by)==set(range(len(rows))) and len(rows)*len(settings)==sum(r['setting'] in settings for r in data['frames'])
    sizes=[r['coarse_diameter_px'] for r in rows if r['coarse_diameter_px'] is not None];times=np.asarray([r['time_s'] for r in rows])
    summary=dict(**manifest,frames=len(rows),duration_s=float(times[-1]-times[0]),pts_intervals_ms=stats((np.diff(times)*1000).tolist()),
        sources=dict(Counter(r['source'] for r in rows)),glint_candidates=sum(r['raw_glint_center'] is not None for r in rows),coarse_associated=sum(r['chosen_coarse'] is not None for r in rows),
        detection_reasons=dict(Counter(r['glint']['reason'] for r in rows)),association_reasons=dict(Counter(r['lock']['reason'] for r in rows)),
        coarse_diameter_px=stats(sizes),pc_detector_ms=stats([r['detector_ms'] for r in rows]),
        size_bins={name:dict(frames=len(rr),glint_candidates=sum(r['raw_glint_center'] is not None for r in rr)) for name,rr in [('diameter_gt200',[r for r in rows if r['coarse_diameter_px'] is not None and r['coarse_diameter_px']>200]),('diameter_le200',[r for r in rows if r['coarse_diameter_px'] is not None and r['coarse_diameter_px']<=200])]},
        new_position_error_available=False,scale_boundary_candidates=[i for i in range(1,len(rows)) if rows[i]['coarse_diameter_px'] and rows[i-1]['coarse_diameter_px'] and abs(np.log(rows[i]['coarse_diameter_px']/rows[i-1]['coarse_diameter_px']))>.25])
    for n,v in [('observations.json',rows),('summary.json',summary)]: (output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    assert sha(model_path)==manifest['desk_model_sha256'] and all(sha(repo/'v2/tools'/n)==v for n,v in frozen.items())
    print(json.dumps({k:summary[k] for k in ['frames','sources','detection_reasons','association_reasons','coarse_diameter_px','size_bins','scale_boundary_candidates']}),flush=True)

if __name__=='__main__':main()
