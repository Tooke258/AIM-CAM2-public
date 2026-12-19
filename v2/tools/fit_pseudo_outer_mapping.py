"""Fit manual-pseudo to image-outer reference; keep YOLO as a separate sensor.

Development is clip 2/3 only, with whole-clip cross checks. Models remain
research-only; range, optical calibration and 3D sphere-center truth are absent.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import numpy as np
from fit_yolo_bearing_bias import fit_bias,predict_bias,stats
from paired_boundary_calibration import PairGeometry
from replay_bearing_output import sha

KINDS=['identity','constant','radial_gain','linear_x','quadratic_x','radial_r2']


def fit_mapping(kind,rows):
    if not rows or any(r['role']!='calibration_review' or not r['pair_available'] for r in rows):raise ValueError('Reviewed calibration pairs only')
    if len({r['pseudo_kind'] for r in rows})!=1:raise ValueError('Do not pool different pseudo boundary identities')
    if kind=='radial_gain':
        xy=np.array([r['pseudo_features']['normalized_xy'] for r in rows]);target=np.array([r['outer_features']['normalized_xy'] for r in rows])-xy
        design=np.zeros((2*len(rows),3));design[0::2,0]=1;design[1::2,1]=1;design[:,2]=xy.ravel()
        coefficients,_,rank,_=np.linalg.lstsq(design,target.ravel(),rcond=None)
        if rank<3:raise ValueError('Unidentifiable radial-gain design')
        return dict(kind=kind,coefficients=coefficients.tolist(),condition_number=float(np.linalg.cond(design)))
    # Reuse the numerical fitter only; its historical "yolo_features" key is
    # supplied from MANUAL PSEUDO features, never actual YOLO observations.
    adapted=[dict(role=r['role'],yolo_features=r['pseudo_features'],outer_features=r['outer_features']) for r in rows]
    return fit_bias(kind,adapted)


def predict_mapping(model,observed_normalized_xy):
    xy=np.asarray(observed_normalized_xy,float)
    if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('Finite observed pseudo ray coordinates required')
    if model['kind']=='radial_gain':
        c=np.asarray(model['coefficients']);return xy+c[:2]+c[2]*xy
    return predict_bias(model,xy)


def evaluate_mapping(geometry,model,row):
    observed=row['pseudo_features']['normalized_xy'];corrected=predict_mapping(model,observed);pixel=geometry.bearing.camera.project([*corrected,1.]);truth=np.asarray(row['outer_ellipse']['center'])
    return dict(corrected_normalized_xy=corrected.tolist(),corrected_pixel=pixel.tolist(),
        raw_pixel_difference_px=float(np.linalg.norm(np.asarray(row['pseudo_ellipse']['center'])-truth)),
        corrected_pixel_difference_px=float(np.linalg.norm(pixel-truth)),
        raw_abs_alpha_difference_deg=abs(math.degrees(row['pseudo_features']['alpha_x_rad']-row['outer_features']['alpha_x_rad'])),
        corrected_abs_alpha_difference_deg=abs(math.degrees(math.atan2(corrected[0],1.)-row['outer_features']['alpha_x_rad'])),
        corrected_alpha_x_rad=math.atan2(corrected[0],1.),corrected_beta_y_rad=math.atan2(corrected[1],1.),angle_valid=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['pairs','pack','camera-config','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    pairs=read(a.pairs);pack=read(a.pack);geometry=PairGeometry(read(a.camera_config));by={s['id']:s for s in pack['samples']}
    if pairs['pack_id']!=pack['pack_id'] or pairs['camera_model_fingerprint']!=geometry.fingerprint:raise ValueError('Pair/model mismatch')
    train=[r for r in pairs['records'] if r['pair_available'] and r['role']=='calibration_review'];groups=sorted({r['clip'] for r in train})
    if groups!=[2,3]:raise ValueError('Expected development source groups 2 and 3')
    source_names=['fit_pseudo_outer_mapping.py','paired_boundary_calibration.py','fit_yolo_bearing_bias.py']
    frozen={n:sha(Path(__file__).parent/n) for n in source_names};(a.output/'sources').mkdir()
    for n in source_names:shutil.copyfile(Path(__file__).parent/n,a.output/'sources'/n)
    folds=[];scores={}
    for kind in KINDS:
        errors=[]
        for held in groups:
            fit=[r for r in train if r['clip']!=held];check=[r for r in train if r['clip']==held];model=fit_mapping(kind,fit)
            measurements=[evaluate_mapping(geometry,model,r) for r in check];values=[m['corrected_pixel_difference_px'] for m in measurements];errors.extend(values)
            folds.append(dict(kind=kind,held_clip=held,fit_ids=[r['id'] for r in fit],check_ids=[r['id'] for r in check],pixel_difference=stats(values)))
        scores[kind]=stats(errors)
    chosen=min(KINDS,key=lambda k:(scores[k]['p95'],scores[k]['mean'],KINDS.index(k)));model=fit_mapping(chosen,train)
    xy=np.array([r['pseudo_features']['normalized_xy'] for r in train]);sizes=[r['pseudo_features']['angular_radius_proxy_rad'] for r in train]
    model.update(input_identity='manual_internal_reflection_ellipse_center',pseudo_kind=train[0]['pseudo_kind'],target='manual_image_outer_ellipse_center',
        camera_model_fingerprint=geometry.fingerprint,context_id=pack['context']['context_id'],calibration_ids=[r['id'] for r in train],
        normalized_xy_bounds=np.c_[xy.min(axis=0),xy.max(axis=0)].tolist(),angular_radius_proxy_bounds_rad=[min(sizes),max(sizes)],
        applied_by_default=False,angle_valid=False,distance_dependence_identified=False,optical_center_distance_m=None,
        not_valid_for_yolo_box_center=True,scope='reported fixed mount/focus; manual image references; no cross-distance qualification')
    (a.output/'model.frozen-before-evaluation.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    (a.output/'development.json').write_text(json.dumps(dict(scores=scores,folds=folds),indent=2,allow_nan=False)+'\n')
    evaluation=[r for r in pairs['records'] if r['pair_available'] and r['role']=='evaluation_review'];records=[]
    for r in evaluation:
        m=evaluate_mapping(geometry,model,r);xy=np.asarray(r['pseudo_features']['normalized_xy']);bounds=np.asarray(model['normalized_xy_bounds']);s=r['pseudo_features']['angular_radius_proxy_rad']
        inside=bool(np.all(xy>=bounds[:,0]) and np.all(xy<=bounds[:,1]) and min(sizes)<=s<=max(sizes))
        records.append(dict(id=r['id'],clip=r['clip'],within_empirical_input_box=inside,**m))
    metric=lambda rr:dict(raw_pixel_difference=stats([r['raw_pixel_difference_px'] for r in rr]),corrected_pixel_difference=stats([r['corrected_pixel_difference_px'] for r in rr]),raw_abs_alpha_difference_deg=stats([r['raw_abs_alpha_difference_deg'] for r in rr]),corrected_abs_alpha_difference_deg=stats([r['corrected_abs_alpha_difference_deg'] for r in rr]))
    comparison=[]
    for r in pairs['records']:
        if not r['pair_available']:continue
        sample=by[r['id']];yolo=sample.get('yolo')
        if yolo:
            c=np.asarray(yolo['center']);comparison.append(dict(id=r['id'],setting=yolo['setting'],yolo_to_pseudo_px=float(np.linalg.norm(c-r['pseudo_ellipse']['center'])),yolo_to_outer_px=float(np.linalg.norm(c-r['outer_ellipse']['center']))))
    summary=dict(selected=chosen,calibration_pairs=len(train),evaluation_pairs=len(evaluation),evaluation_in_empirical_box=sum(r['within_empirical_input_box'] for r in records),
        all_evaluation_reference_audit=metric(records),in_box_reference_audit=metric([r for r in records if r['within_empirical_input_box']]),
        yolo_identity_comparison=comparison,yolo_closer_to_pseudo=sum(r['yolo_to_pseudo_px']<r['yolo_to_outer_px'] for r in comparison),
        automatic_pseudo_detection_evaluated=False,physical_accuracy_qualified=False,adopted=False,distance_terms_fitted=False,previously_seen_research_material=True,
        input_sha256={str(q):sha(q) for q in [a.pairs,a.pack,a.camera_config]},algorithm_sha256=frozen,model_sha256=sha(a.output/'model.frozen-before-evaluation.json'))
    if frozen!={n:sha(Path(__file__).parent/n) for n in source_names}:raise ValueError('Code changed during fitting')
    for n,v in [('evaluation.json',records),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['yolo_identity_comparison','input_sha256','algorithm_sha256']}),flush=True)


if __name__=='__main__':main()
