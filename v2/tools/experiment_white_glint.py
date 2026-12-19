"""Develop on clips 2/3, freeze, then replay a separate lamp-glint sensor.

Manual labels are scoring/calibration references only. They never seed or mask
glint extraction. No existing pseudo-circle or YOLO bias correction is reused.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
import av,cv2,numpy as np
from white_glint import CONFIGS,GlintConfig,detect_white_glint
from white_glint_mapping import KINDS,fit,predict
from paired_boundary_calibration import PairGeometry
from analyze_direct_pseudo import stats,sha

def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def mapped_pixel(geometry,model,point):
    ray=geometry.center(point)['normalized_xy'];corrected=predict(model,ray)
    return geometry.bearing.camera.project([*corrected,1.]).tolist(),ray

def develop(root,repo,geometry,camera_path):
    cases=read(root/'development-cases.json');assert len(cases)==18 and all(r['role']=='calibration_review' and r['clip'] in [2,3] for r in cases)
    images={r['id']:cv2.imread(str(root/'development-images'/f'{r["id"]}.png')) for r in cases};trials=[];detections={}
    for name,config in CONFIGS.items():
        detected={r['id']:detect_white_glint(images[r['id']],r['coarse'],config) for r in cases};detections[name]=detected
        available=[r for r in cases if detected[r['id']]['center'] is not None]
        for kind in KINDS:
            records=[];folds=[]
            try:
                for held in [2,3]:
                    train=[r for r in available if r['clip']!=held];check=[r for r in available if r['clip']==held]
                    xy=[geometry.center(detected[r['id']]['center'])['normalized_xy'] for r in train]
                    target=[geometry.center(r['center'])['normalized_xy'] for r in train];model=fit(kind,xy,target)
                    error=[]
                    for r in check:
                        point,_=mapped_pixel(geometry,model,detected[r['id']]['center']);value=float(np.linalg.norm(np.asarray(point)-r['center']));error.append(value);records.append(dict(id=r['id'],held_clip=held,error_px=value))
                    folds.append(dict(held_clip=held,fit_ids=[r['id'] for r in train],check_ids=[r['id'] for r in check],errors_px=stats(error)))
                trials.append(dict(config=name,kind=kind,missing=18-len(available),errors_px=stats([r['error_px'] for r in records]),folds=folds,records=records))
            except ValueError:continue
    valid=[r for r in trials if r['errors_px']['n']>=6]
    if not valid:raise ValueError('No identifiable development model')
    selected=min(valid,key=lambda r:(r['missing'],r['errors_px']['p95'],r['errors_px']['mean'],list(CONFIGS).index(r['config']),KINDS.index(r['kind'])))
    name=selected['config'];available=[r for r in cases if detections[name][r['id']]['center'] is not None]
    xy=np.asarray([geometry.center(detections[name][r['id']]['center'])['normalized_xy'] for r in available]);target=[geometry.center(r['center'])['normalized_xy'] for r in available]
    model=fit(selected['kind'],xy,target)
    model.update(detector_config=asdict(CONFIGS[name]),detector_name=name,calibration_ids=[r['id'] for r in available],
        calibration_clips=[2,3],camera_model_fingerprint=geometry.fingerprint,normalized_xy_bounds=np.c_[xy.min(axis=0),xy.max(axis=0)].tolist(),
        input_identity='upper_central_white_lamp_glint_intensity_excess_centroid',target='manual_image_outer_ellipse_center',
        applied_by_default=False,measurement_valid=False,angle_valid=False,physical_accuracy_qualified=False,metric_distance_m=None,distance_dependence_identified=False)
    write(root/'development.json',dict(selection='min missing, then clip-2/3 leave-one-video-out P95, mean, then simplicity',selected=selected,trials=trials,detections=detections))
    write(root/'model.frozen-before-evaluation.json',model)
    print('FROZEN',name,model['kind'],'development CV',selected['errors_px'],'missing',selected['missing'],flush=True)

def replay(root,repo,geometry,camera_path):
    base=root.parent;model_path=root/'model.frozen-before-evaluation.json';model=read(model_path);config=GlintConfig(**model['detector_config'])
    assert model['camera_model_fingerprint']==geometry.fingerprint
    model_hash=sha(model_path);labels=read(base/'cam2-quality-latency-20261120/manual-labels.json');by={(r['clip'],r['frame']):r for r in labels}
    board=root/'board-bundle';board.mkdir(exist_ok=False);(board/'patches').mkdir();(board/'tiles').mkdir();board_samples=[];summaries=[];all_manual=[]
    sources=['experiment_white_glint.py','white_glint.py','white_glint_mapping.py','paired_boundary_calibration.py','pixel_bearing.py','analyze_direct_pseudo.py'];(root/'sources').mkdir()
    for n in sources:shutil.copy2(repo/'v2/tools'/n,root/'sources'/n)
    frozen={n:sha(repo/'v2/tools'/n) for n in sources}
    write(root/'frozen-before-replay.json',dict(model_sha256=model_hash,camera_sha256=sha(camera_path),algorithm_sha256=frozen,calibration_clips=[2,3],evaluation_clips=[5],previously_seen_research_material=True,adopted=False))
    for c in [2,3,5]:
        upstream=base/f'cam2-pseudo-first-yolo-20261121/replay-baseline/clip{c}';control=read(upstream/'observations.json');video=base/f'cam2-motion-batch-20261118-2110/clip_{c}/source.mp4';video_hash=sha(video)
        assert video_hash==read(upstream/'summary.json')['source_sha256']
        chosen={i for cc,i in by if cc==c};remaining=[i for i in np.linspace(0,len(control)-1,80,dtype=int) if i not in chosen and control[i]['chosen_coarse'] is not None];chosen.update(remaining[np.floor(np.linspace(0,len(remaining)-1,20)).astype(int)[j]] for j in range(20))
        out=root/f'clip{c}';out.mkdir();rows=[]
        with av.open(str(video)) as source:
            for i,f in enumerate(source.decode(video=0)):
                b=control[i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(b['pts'],b['time_base'])
                image=f.to_ndarray(format='bgr24');coarse=b['chosen_coarse'];start=time.perf_counter_ns();glint=detect_white_glint(image,coarse,config);detected=time.perf_counter_ns();point=None;outside=False
                if glint['center'] is not None:
                    point,xy=mapped_pixel(geometry,model,glint['center']);bounds=np.asarray(model['normalized_xy_bounds']);outside=not bool(np.all(xy>=bounds[:,0]) and np.all(xy<=bounds[:,1]));source_name='WHITE_GLINT_MAPPED'
                elif coarse is not None:point=coarse['center'];source_name='YOLO_CENTER'
                else:source_name='NO_OBSERVATION'
                end=time.perf_counter_ns();row=dict(frame=i,pts=f.pts,time_base=[f.time_base.numerator,f.time_base.denominator],time_s=float(f.pts*f.time_base),source=source_name,center=point,raw_glint_center=glint['center'],glint=glint,chosen_coarse=coarse,
                    mapping_outside_empirical_box=outside,observation_quality='mapped_extrapolated' if outside else 'mapped_glint' if glint['center'] is not None else 'coarse_yolo' if coarse else 'none',
                    times_ms=dict(detection=(detected-start)/1e6,mapping=(end-detected)/1e6,total=(end-start)/1e6),measurement_valid=False,angle_valid=False,prediction_used=False)
                rows.append(row)
                if (c,i) in by:
                    l=by[c,i];all_manual.append(dict(**l,source=source_name,raw_error_px=float(np.linalg.norm(np.asarray(glint['center'])-l['center'])) if glint['center'] is not None else None,
                        mapped_error_px=float(np.linalg.norm(np.asarray(point)-l['center'])) if glint['center'] is not None else None,output_error_px=float(np.linalg.norm(np.asarray(point)-l['center'])) if point is not None else None,
                        baseline_source=b['source'],baseline_error_px=float(np.linalg.norm(np.asarray(b['center'])-l['center'])) if b['center'] is not None else None,mapping_outside_empirical_box=outside))
                if i in chosen and coarse is not None:
                    box=np.asarray(coarse['box']);x0,y0=np.maximum(0,np.floor(box[:2]).astype(int));x1,y1=np.minimum(image.shape[1::-1],np.ceil(box[2:]).astype(int));patch=image[y0:y1,x0:x1];name=f'C{c}-F{i:04d}';cv2.imwrite(str(board/'patches'/f'{name}.png'),patch)
                    tile=np.full((320,320,3),114,np.uint8);tile[70:250]=cv2.resize(image,(320,180));cv2.imwrite(str(board/'tiles'/f'{name}.png'),tile)
                    board_samples.append(dict(id=name,clip=c,frame=i,origin=[int(x0),int(y0)],box_local=(box-np.array([x0,y0,x0,y0])).tolist(),patch=f'patches/{name}.png',tile=f'tiles/{name}.png',expected_glint=glint['center'],expected_output=point,expected_source=source_name))
        assert len(rows)==len(control)
        summary=dict(clip=c,frames=len(rows),source_sha256=video_hash,upstream_sha256=sha(upstream/'observations.json'),sources=dict(Counter(r['source'] for r in rows)),
            glint_candidates=sum(r['raw_glint_center'] is not None for r in rows),mapped_extrapolated=sum(r['mapping_outside_empirical_box'] for r in rows),detection_reasons=dict(Counter(r['glint']['reason'] for r in rows)),
            pc_times_ms={k:stats([r['times_ms'][k] for r in rows]) for k in ['detection','mapping','total']},measurement_valid=False,adopted=False)
        write(out/'observations.json',rows);write(out/'summary.json',summary);summaries.append(summary);print('REPLAY',c,summary['sources'],flush=True)
    for n in ['white_glint.py','white_glint_mapping.py','paired_boundary_calibration.py','pixel_bearing.py','rail_spatial.py','refine_support_ellipse.py']:shutil.copy2(repo/'v2/tools'/n,board/n)
    shutil.copy2(camera_path,board/'camera.json');shutil.copy2(model_path,board/'model.json')
    assert len(board_samples)==90
    fixture=dict(scope='Stateless RGB-ROI white-glint + candidate-ray mapping. Current detector boxes frozen; NPU tile is same-frame full-image letterbox co-load, not fresh identity acceptance.',samples=board_samples,
        model_sha256=sha(board/'model.json'),camera_sha256=sha(board/'camera.json'),algorithm_sha256={p.name:sha(p) for p in board.glob('*.py')})
    for s in fixture['samples']:
        s['patch_sha256']=sha(board/s['patch']);s['tile_sha256']=sha(board/s['tile'])
    write(board/'fixture.json',fixture)
    assert model_hash==sha(model_path) and frozen=={n:sha(repo/'v2/tools'/n) for n in sources}
    result=dict(adopted=False,model_sha256=model_hash,clips=summaries,manual=all_manual,board_samples=90)
    for role in ['calibration_review','evaluation_review']:
        available=[r for r in all_manual if r['role']==role and r['mapped_error_px'] is not None]
        result[role]=dict(total=sum(r['role']==role for r in all_manual),available=len(available),raw_error_px=stats([r['raw_error_px'] for r in available]),mapped_error_px=stats([r['mapped_error_px'] for r in available]),
            mixed_output_error_px=stats([r['output_error_px'] for r in all_manual if r['role']==role and r['output_error_px'] is not None]),baseline_error_on_same_glint_labels_px=stats([r['baseline_error_px'] for r in available if r['baseline_error_px'] is not None]))
    write(root/'summary.json',result);print(json.dumps({k:result[k] for k in ['calibration_review','evaluation_review']}),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['develop','replay'],required=True);a=p.parse_args();cv2.setNumThreads(1)
    repo=Path(__file__).resolve().parents[2];camera=repo/'v2/configs/cam2-bearing-brown4-candidate-20261119.json';geometry=PairGeometry(read(camera))
    if a.phase=='develop':develop(a.root,repo,geometry,camera)
    else:replay(a.root,repo,geometry,camera)

if __name__=='__main__':main()
