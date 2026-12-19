"""Frozen intrinsics residual audit, with withheld-corner pose prediction.

No camera control, intrinsic refitting or automatic qualification. Reprojection
residuals cannot by themselves identify paper shape versus lens-model errors.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from checkerboard_observations import grid_topology
from checkerboard_support import checker_saddle_support
from calibration_inputs import reject_invalid_scene


def statistics(vectors):
    norms=np.linalg.norm(np.asarray(vectors).reshape(-1,2),axis=1)
    return dict(points=len(norms),rms_px=float(np.sqrt(np.mean(norms**2))),median_px=float(np.median(norms)),p95_px=float(np.quantile(norms,.95)),maximum_px=float(norms.max()))


def pose_residuals(objects,points,parity,matrix,distortion):
    objects=np.asarray(objects,np.float64).reshape(-1,3);points=np.asarray(points,np.float64).reshape(-1,2)
    parity=np.asarray(parity);k=np.asarray(matrix,float);d=np.asarray(distortion,float)
    if len(points)!=len(objects) or parity.shape!=(len(points),) or not np.isfinite(points).all():raise ValueError('Invalid corner observations')
    if set(parity.tolist())!={0,1}:raise ValueError('Two corner folds required')
    def fit_predict(fit,evaluate):
        if fit.sum()<6 or np.linalg.matrix_rank(objects[fit,:2]-objects[fit,:2].mean(axis=0))<2:raise ValueError('Insufficient pose geometry')
        ok,rotation,translation=cv2.solvePnP(objects[fit],points[fit],k,d)
        if not ok:raise ValueError('Pose fit failed')
        projected,_=cv2.projectPoints(objects[evaluate],rotation,translation,k,d)
        return points[evaluate]-projected.reshape(-1,2)
    all_points=np.ones(len(points),bool);all_vectors=fit_predict(all_points,all_points)
    predicted=np.full_like(points,np.nan)
    for fold in [0,1]:predicted[parity!=fold]=fit_predict(parity==fold,parity!=fold)
    if not np.isfinite(predicted).all():raise ValueError('Nonfinite pose predictions')
    return all_vectors,predicted


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['capture','model-report','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--independent',action='store_true',help='Evaluate a new session without refitting K/D or changing model data')
    a=p.parse_args();reject_invalid_scene(a.capture)
    if a.output.exists():p.error('Output must not already exist')
    model=json.loads(a.model_report.read_text(encoding='utf-8'));meta=json.loads((a.capture/'capture.json').read_text())
    observations=json.loads((a.capture/'corner-diagnostics.json').read_text())
    if not meta['completed'] or meta['delivered_size']!=model['image_size']:p.error('Incomplete or mismatched camera mode')
    if not a.independent:
        key=str(a.capture/'corner-diagnostics.json');digest=hashlib.sha256((a.capture/'corner-diagnostics.json').read_bytes()).hexdigest()
        if model['input_hashes'].get(key)!=digest:raise ValueError('Original model observations differ')
    k=np.asarray(model['camera_matrix']);d=np.asarray(model['distortion']);rows=[];skipped={};cv2.setNumThreads(1)
    for row in observations:
        name=row['file']
        if Path(name).name!=name:raise ValueError('Unsafe capture filename')
        if not a.independent and name not in model['training_views'] and name not in model['held_out_views']:continue
        raw=(a.capture/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['raw_sha256']:raise ValueError('Source hash mismatch')
        if not row['found']:skipped[name]='no_grid';continue
        grid=row['grid'];points=np.asarray(row['corners'],float)
        if not grid_topology(points,grid):skipped[name]='invalid_topology';continue
        if a.independent:
            w,h=meta['delivered_size']
            if meta['camera_format']=='nv21':gray=np.frombuffer(raw,np.uint8,count=w*h).reshape(h,w)
            else:gray=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
            support=checker_saddle_support(gray,points,grid)
        else:support=model['point_support'][name]
        mask=np.asarray(support['supported'],bool)
        if mask.sum()<20:skipped[name]='insufficient_supported_corners';continue
        cols,nrows=grid;objects=np.zeros((cols*nrows,3),np.float64);objects[:,:2]=np.mgrid[:cols,:nrows].T.reshape(-1,2)*model['square_mm']
        indices=np.arange(cols*nrows);parity=(indices//cols+indices%cols)%2
        all_vectors,predicted=pose_residuals(objects[mask],points[mask],parity[mask],k,d)
        role='new_session' if a.independent else ('held_out' if name in model['held_out_views'] else 'training')
        rows.append(dict(file=name,role=role,indices=indices[mask].tolist(),points=points[mask].tolist(),
            all_corner_pose_vectors_px=all_vectors.tolist(),withheld_corner_pose_vectors_px=predicted.tolist(),
            all_corner_pose=statistics(all_vectors),withheld_corner_pose=statistics(predicted)))
    if not rows:raise ValueError('No usable grids; no residual or accuracy statistics produced')
    summary=dict(views=len(rows),roles=dict(Counter(r['role'] for r in rows)),intrinsics_refitted=False,
        original_data=not a.independent,independent_session=a.independent,metric_valid=False,
        temporal_repeatability_measured=False,error_cause_identified=False,
        note='Withheld corners were not used to estimate that fold pose. Same-image folds do not replace independent physical validation.',by_role={})
    for role in summary['roles']:
        group=[r for r in rows if r['role']==role]
        summary['by_role'][role]=dict(all_corner_pose=statistics(np.concatenate([r['all_corner_pose_vectors_px'] for r in group])),
            withheld_corner_pose=statistics(np.concatenate([r['withheld_corner_pose_vectors_px'] for r in group])))
    summary['input_hashes']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [a.model_report,a.capture/'corner-diagnostics.json']}
    summary['algorithm_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.mkdir(parents=True,exist_ok=False)
    for name,value in [('summary.json',summary),('observations.json',rows),('skipped.json',skipped)]:
        (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    canvas=np.full((1080,1920,3),22,np.uint8)
    for row in rows:
        color=(80,190,255) if row['role']=='held_out' else (240,160,70)
        for point,vector in zip(row['points'],row['withheld_corner_pose_vectors_px']):
            start=np.rint(point).astype(int);end=np.rint(np.asarray(point)+20*np.asarray(vector)).astype(int)
            cv2.arrowedLine(canvas,tuple(start),tuple(end),color,1,cv2.LINE_AA,tipLength=.2)
    cv2.rectangle(canvas,(0,0),(1920,65),(22,22,22),-1)
    cv2.putText(canvas,'Withheld-corner residual vectors x20 | blue: train, orange: held-out | NOT motion',(15,38),cv2.FONT_HERSHEY_SIMPLEX,.85,(235,235,235),1,cv2.LINE_AA)
    cv2.imwrite(str(a.output/'residual-vectors.jpg'),canvas)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
