"""Candidate intrinsics from verified variable-size visible checkerboard grids.

Each view has its own planar origin/orientation. Reprojection checks are not
independent metric truth; this tool never updates deployment qualification flags.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from checkerboard_observations import grid_topology,same_image_pose
from checkerboard_support import checker_saddle_support
from intrinsics_sanity import inverse_domain_check
from calibration_inputs import reject_invalid_scene


def describe(values):
    a=np.concatenate(values)
    return dict(rms_px=float(np.sqrt(np.mean(a*a))),median_px=float(np.median(a)),p95_px=float(np.quantile(a,.95)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify-checker-saddles',action='store_true');p.add_argument('--split-from',type=Path)
    p.add_argument('--radial-model',choices=('brown5','brown4'),default='brown5');a=p.parse_args()
    reject_invalid_scene(a.capture)
    if a.output.exists():p.error('Output directory must not already exist')
    meta=json.loads((a.capture/'capture.json').read_text());session=json.loads((a.capture/'session.json').read_text())
    observations=json.loads((a.capture/'corner-diagnostics.json').read_text())
    if not meta['completed'] or meta['camera_format'] not in ('nv21','manual_stills'):p.error('Need completed NV21 capture or imported original manual stills')
    if len(observations)!=meta['recorded']:p.error('Corner diagnostics/capture count mismatch')
    square=session['square_mm'];size=meta['delivered_size']
    if not np.isfinite(square) or square<=0:p.error('Positive operator-measured square size required')
    frozen=None
    if a.split_from:
        frozen=json.loads(a.split_from.read_text())
        digest=hashlib.sha256((a.capture/'corner-diagnostics.json').read_bytes()).hexdigest()
        if frozen['input_hashes'].get(str(a.capture/'corner-diagnostics.json'))!=digest:raise ValueError('Frozen split/corner observations mismatch')
    kept=[];skipped={};seen=set();point_support={}
    for row in observations:
        name=row['file']
        extensions=('.nv21',) if meta['camera_format']=='nv21' else ('.jpg','.jpeg','.png')
        if Path(name).name!=name or Path(name).suffix.lower() not in extensions or name in seen:raise ValueError('Invalid/duplicate capture filename')
        seen.add(name);path=a.capture/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['raw_sha256']:raise ValueError('Raw frame hash mismatch: '+name)
        if meta['camera_format']=='manual_stills':
            image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
            if image is None or list(image.shape[::-1])!=size:raise ValueError('Manual image size differs from capture mode')
        if not row['found'] or not row['enough_corners']:skipped[name]='no_supported_visible_grid';continue
        grid=row['grid'];points=np.asarray(row['corners'],np.float32).reshape(-1,2)
        if len(points)<20 or not grid_topology(points,grid):skipped[name]='invalid_grid_topology';continue
        if np.any(points<4) or np.any(points[:,0]>=size[0]-4) or np.any(points[:,1]>=size[1]-4):skipped[name]='corners_at_image_border';continue
        if any(same_image_pose(points,q['points']) for q in kept):skipped[name]='near_duplicate_image_grid';continue
        cols,rows=grid;objects=np.zeros((cols*rows,3),np.float32);objects[:,:2]=np.mgrid[:cols,:rows].T.reshape(-1,2)*square
        if a.verify_checker_saddles:
            if meta['camera_format']=='nv21':gray=np.fromfile(path,np.uint8,count=size[0]*size[1]).reshape(size[1],size[0])
            else:gray=image
            support=checker_saddle_support(gray,points,grid);point_support[name]=support;mask=np.asarray(support['supported'],bool)
            if mask.sum()<20:skipped[name]='fewer_than_20_image_supported_corners';continue
            if frozen and name not in frozen['training_views'] and name not in frozen['held_out_views']:
                skipped[name]='not_in_frozen_split';continue
            objects=objects[mask];used=points[mask]
        else:used=points
        kept.append(dict(name=name,points=used.reshape(-1,1,2),full_grid_points=points,objects=objects,grid=grid))
    if len(kept)<15:p.error(f'Only {len(kept)} distinct views; at least 15 required; skipped={skipped}')
    train=[r for i,r in enumerate(kept) if (r['name'] in frozen['training_views'] if frozen else i%5!=4)]
    held=[r for i,r in enumerate(kept) if (r['name'] in frozen['held_out_views'] if frozen else i%5==4)]
    if len(train)<12 or len(held)<3:p.error(f'Need >=12 training and >=3 held-out views; got {len(train)}, {len(held)}')
    calibration_flags=cv2.CALIB_FIX_K3 if a.radial_model=='brown4' else 0
    result=cv2.calibrateCameraExtended([r['objects'] for r in train],[r['points'] for r in train],tuple(size),None,None,flags=calibration_flags)
    rms,k,d,rvecs,tvecs,std_intrinsics,_,_=result
    if not np.isfinite(k).all() or not np.isfinite(d).all() or min(k[0,0],k[1,1])<=0:raise RuntimeError('Invalid calibration solution')
    def errors(row,r,t):
        projected,_=cv2.projectPoints(row['objects'],r,t,k,d)
        return np.linalg.norm(row['points']-projected,axis=2).ravel()
    training=[errors(row,r,t) for row,r,t in zip(train,rvecs,tvecs)];held_errors=[];held_views={}
    for row in held:
        ok,r,t=cv2.solvePnP(row['objects'],row['points'],k,d)
        if not ok:raise RuntimeError('Held-out pose fit failed')
        e=errors(row,r,t);held_errors.append(e);held_views[row['name']]=describe([e])
    all_points=np.concatenate([r['points'] for r in train]).reshape(-1,2);coverage=np.ptp(all_points,axis=0)/size
    normals=[]
    for r in rvecs:
        rotation,_=cv2.Rodrigues(r);n=rotation[:,2]
        if n[2]<0:n=-n
        normals.append(np.degrees(np.arctan2(n[:2],n[2])))
    normal_span=np.ptp(normals,axis=0);std=std_intrinsics.ravel();relative_std=(std[:2]/np.array([k[0,0],k[1,1]])).tolist()
    warnings=[]
    if np.min(coverage)<.6:warnings.append('training_image_extent_below_60_percent')
    if np.min(normal_span)<10:warnings.append('limited_two_axis_tilt_diversity')
    if not np.isfinite(std).all() or max(relative_std)>.1:warnings.append('large_or_invalid_focal_standard_deviation')
    if describe(held_errors)['p95_px']>1.:warnings.append('held_out_corner_p95_above_1px_review_required')
    domain=inverse_domain_check(k,d,size)
    if not domain['sampled_inverse_consistency_passed']:warnings.append('sampled_distortion_inverse_inconsistent')
    report=dict(image_size=size,square_mm=square,model=a.radial_model,calibration_flags=calibration_flags,
        k3_fixed_zero=a.radial_model=='brown4',camera_matrix=k.tolist(),distortion=d.ravel().tolist(),inverse_domain_check=domain,
        training=describe(training),held_out=describe(held_errors),training_extent_fraction=coverage.tolist(),
        training_views=[r['name'] for r in train],held_out_views=held_views,skipped=skipped,
        board_normal_projection_angle_span_deg=normal_span.tolist(),intrinsic_standard_deviations=std.tolist(),
        relative_focal_standard_deviations=relative_std,warnings=warnings,shared_board_origin_known=False,
        held_out_board_pose_refitted=True,independent_metric_truth=False,intrinsics_qualified=False,installation_calibrated=False,
        candidate_only=True,operator_camera_focus_fixed=session.get('optics_focus_operator_fixed',session.get('camera_and_focus_operator_fixed',False)),
        moving_subject=session.get('moving_subject','not_recorded'),capture=meta,
        mode_equivalence_to_sdk_verified=meta.get('mode_equivalence_to_sdk_verified',False),
        image_saddle_check=a.verify_checker_saddles,point_support=point_support,
        split_from_sha256=hashlib.sha256(a.split_from.read_bytes()).hexdigest() if a.split_from else None,
        input_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [a.capture/'capture.json',a.capture/'session.json',a.capture/'corner-diagnostics.json']})
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'calibration-report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    fs=cv2.FileStorage('candidate.yaml',cv2.FILE_STORAGE_WRITE|cv2.FILE_STORAGE_MEMORY)
    fs.write('image_width',size[0]);fs.write('image_height',size[1]);fs.write('camera_matrix',k);fs.write('distortion_coefficients',d)
    fs.write('distortion_model','brown_conrady');(a.output/'calibration-candidate.yaml').write_text(fs.releaseAndGetString(),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ['image_size','training','held_out','training_extent_fraction','board_normal_projection_angle_span_deg','warnings','candidate_only']}),flush=True)


if __name__=='__main__':main()
