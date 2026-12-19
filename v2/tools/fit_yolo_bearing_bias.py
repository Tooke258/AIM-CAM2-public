"""Existing-manual-label control, not a pseudo-circle or distance calibration.

Select a small correction model using clip-2/3 leave-one-clip-out checks only;
freeze it before evaluating clips 4/5. Predictors use detector coordinates,
never manual outer angles. Deployment remains disabled regardless of result.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import cv2
import numpy as np
from paired_boundary_calibration import PairGeometry
from replay_bearing_output import sha

KINDS=['identity','constant','linear_x','quadratic_x','radial_r2']


def fit_bias(kind,rows):
    if kind not in KINDS:raise ValueError('Unknown bias model')
    if not rows or any(r['role']!='calibration_review' for r in rows):raise ValueError('Calibration-only fitting required')
    xy=np.array([r['yolo_features']['normalized_xy'] for r in rows]);target=np.array([r['outer_features']['normalized_xy'] for r in rows])-xy
    if kind=='identity':return dict(kind=kind,coefficients=[],condition_number=1.)
    if kind=='radial_r2':
        r2=np.sum(xy*xy,axis=1);design=np.zeros((2*len(rows),3));design[0::2,0]=1;design[1::2,1]=1;design[:,2]=(xy*r2[:,None]).ravel();response=target.ravel()
    else:
        x=xy[:,0];design=np.ones((len(rows),1 if kind=='constant' else 2 if kind=='linear_x' else 3))
        if design.shape[1]>=2:design[:,1]=x
        if design.shape[1]>=3:design[:,2]=x*x
        response=target
    coefficients,_,rank,_=np.linalg.lstsq(design,response,rcond=None);condition=float(np.linalg.cond(design))
    if rank<design.shape[1] or not math.isfinite(condition) or condition>1e6:raise ValueError('Unidentifiable model design')
    return dict(kind=kind,coefficients=coefficients.tolist(),condition_number=condition)


def predict_bias(model,xy):
    xy=np.asarray(xy,float)
    if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('Finite observable normalized coordinates required')
    kind=model['kind'];c=np.asarray(model['coefficients']);x,y=xy
    if kind=='identity':return xy.copy()
    if kind=='radial_r2':return xy+c[:2]+c[2]*(x*x+y*y)*xy
    feature=np.array([1.] if kind=='constant' else [1.,x] if kind=='linear_x' else [1.,x,x*x])
    return xy+feature@c


def difference(geometry,xy,row):
    pixel=geometry.bearing.camera.project([*xy,1.]);outer=np.asarray(row['outer']['ellipse']['center'])
    alpha=math.atan2(float(xy[0]),1.);target_alpha=row['outer_features']['alpha_x_rad']
    return dict(pixel_center=pixel.tolist(),pixel_center_delta_px=float(np.linalg.norm(pixel-outer)),
        alpha_x_rad=alpha,alpha_x_delta_rad=alpha-target_alpha,abs_alpha_x_delta_deg=abs(math.degrees(alpha-target_alpha)))


def stats(values):
    return dict(n=len(values),mean=float(np.mean(values)),p95=float(np.quantile(values,.95)),max=float(np.max(values))) if values else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['controls','camera-config','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False);data=json.loads(a.controls.read_text());camera=json.loads(a.camera_config.read_text());geometry=PairGeometry(camera)
    if data['camera_model_fingerprint']!=geometry.fingerprint:raise ValueError('Camera fingerprint mismatch')
    # Crop/view affects detector bias: this control calibrates band320 only.
    usable=[r for r in data['records'] if r['yolo'] is not None and r['yolo']['setting']=='band320']
    train=[r for r in usable if r['role']=='calibration_review'];evaluation=[r for r in usable if r['role']=='evaluation_review'];groups=sorted({r['clip'] for r in train})
    if groups!=[2,3]:raise ValueError('Expected development clips 2 and 3')
    scores={};folds=[]
    for kind in KINDS:
        errors=[]
        for held in groups:
            fit=[r for r in train if r['clip']!=held];check=[r for r in train if r['clip']==held];m=fit_bias(kind,fit)
            predicted=[difference(geometry,predict_bias(m,r['yolo_features']['normalized_xy']),r)['pixel_center_delta_px'] for r in check]
            errors.extend(predicted);folds.append(dict(kind=kind,held_clip=held,fitted_ids=[r['id'] for r in fit],check_ids=[r['id'] for r in check],pixel_difference=stats(predicted)))
        scores[kind]=stats(errors)
    # Tail is prioritized; exact ties prefer the simpler earlier model.
    chosen=min(KINDS,key=lambda k:(scores[k]['p95'],scores[k]['mean'],KINDS.index(k)));model=fit_bias(chosen,train)
    xy=np.array([r['yolo_features']['normalized_xy'] for r in train]);sizes=np.array([(r['yolo']['box'][2]-r['yolo']['box'][0]+r['yolo']['box'][3]-r['yolo']['box'][1])/2 for r in train])
    model.update(kind=model['kind'],camera_model_fingerprint=geometry.fingerprint,context_id=data['context']['context_id'],
        detector_setting='band320',weights_sha256=train[0]['weights_sha256'],calibration_ids=[r['id'] for r in train],calibration_clips=groups,
        normalized_xy_bounds=np.c_[xy.min(axis=0),xy.max(axis=0)].tolist(),coarse_size_bounds_px=[float(sizes.min()),float(sizes.max())],
        applied_by_default=False,angle_valid=False,distance_dependence_identified=False,optical_center_distance_m=None,
        predictor_fields=['yolo normalized x','yolo normalized y for radial model only'],target='manual image outer-center normalized coordinates',
        scope='single reported mount/focus and narrow observed trajectory; not full-image 2D or variable-distance calibration')
    # Persist the selected model and development scores before accessing held-out labels.
    (a.output/'model.frozen-before-evaluation.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    (a.output/'development.json').write_text(json.dumps(dict(scores=scores,folds=folds,selection='clip-2/3 cross-check P95 then mean'),indent=2,allow_nan=False)+'\n')
    rows=[]
    for r in evaluation:
        observed=np.asarray(r['yolo_features']['normalized_xy']);corrected=predict_bias(model,observed);box=r['yolo']['box'];size=(box[2]-box[0]+box[3]-box[1])/2;bounds=np.asarray(model['normalized_xy_bounds'])
        within=bool(np.all(observed>=bounds[:,0]) and np.all(observed<=bounds[:,1]) and model['coarse_size_bounds_px'][0]<=size<=model['coarse_size_bounds_px'][1])
        rows.append(dict(id=r['id'],clip=r['clip'],within_empirical_domain=within,raw=difference(geometry,observed,r),trial=difference(geometry,corrected,r)))
    inside=[r for r in rows if r['within_empirical_domain']]
    metric=lambda rr:dict(raw_pixel_difference=stats([r['raw']['pixel_center_delta_px'] for r in rr]),trial_pixel_difference=stats([r['trial']['pixel_center_delta_px'] for r in rr]),raw_abs_alpha_difference_deg=stats([r['raw']['abs_alpha_x_delta_deg'] for r in rr]),trial_abs_alpha_difference_deg=stats([r['trial']['abs_alpha_x_delta_deg'] for r in rr]))
    summary=dict(selected=chosen,development_rows=len(train),evaluation_rows=len(rows),evaluation_in_domain=len(inside),all_evaluation_audit_only=metric(rows),in_domain_paired=metric(inside),
        source_manual_references=len(data['records']),detector_eligible_references=len(usable),excluded_detector_settings=dict(Counter(r['yolo']['setting'] if r['yolo'] else 'no_unique_candidate' for r in data['records'] if r not in usable)),
        adopted=False,physical_accuracy_qualified=False,new_pseudo_annotations_available=False,distance_terms_fitted=False,previously_seen_research_material=True,
        input_sha256={str(q):sha(q) for q in [a.controls,a.camera_config]},model_sha256=sha(a.output/'model.frozen-before-evaluation.json'),algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['fit_yolo_bearing_bias.py','paired_boundary_calibration.py']})
    for n,v in [('evaluation.json',rows),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
