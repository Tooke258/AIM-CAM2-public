"""Copy original manual stills into a verifiable checkerboard candidate session.

Never resize/re-encode originals, invent exposure times, or merge image modes.
Manual App mode equivalence to the SDK remains an explicit unverified property.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from checkerboard_observations import detect_checkerboard,same_image_pose


def import_session(images,output,square_mm,expected_size=(1920,1080)):
    images=Path(images);output=Path(output)
    if not np.isfinite(square_mm) or square_mm<=0:raise ValueError('Positive measured square size required')
    if output.exists():raise ValueError('Output directory must not already exist')
    files=sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not files:raise ValueError('No original manual stills')
    # Validate every file before creating a session; mixed sizes are rejected,
    # rather than silently scaling a subset into the requested calibration mode.
    for path in files:
        im=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        if im is None or list(im.shape[::-1])!=list(expected_size):raise ValueError('Bad or mismatched image size: '+path.name)
    output.mkdir(parents=True,exist_ok=False);(output/'overlays').mkdir();rows=[];previous=[];mapping=[]
    for index,path in enumerate(files):
        name=f'view_{index:04d}'+path.suffix.lower();data=path.read_bytes();shutil.copyfile(path,output/name)
        gray=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE);detection=detect_checkerboard(gray)
        found=detection['found'];points=detection.get('corners');duplicate=any(same_image_pose(points,old) for old in previous) if found else False
        if found and not duplicate:previous.append(points)
        rows.append(dict(file=name,found=found,enough_corners=found,grid=detection.get('grid'),corners=points,
                         raw_sha256=hashlib.sha256(data).hexdigest(),near_duplicate_image_pose=duplicate,detection=detection))
        mapping.append(dict(file=name,source_path=str(path.resolve()),source_sha256=hashlib.sha256(data).hexdigest()))
        preview=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        if found:cv2.drawChessboardCorners(preview,tuple(detection['grid']),np.asarray(points,np.float32),True)
        cv2.imwrite(str(output/'overlays'/f'view_{index:04d}.jpg'),preview)
        print(name,'corners',len(points) if found else 0,'duplicate',duplicate,flush=True)
    capture=dict(completed=True,recorded=len(rows),delivered_size=list(expected_size),camera_format='manual_stills',
                 capture_source='camera_app_manual_originals',clock='file order only; not exposure',mode_equivalence_to_sdk_verified=False)
    session=dict(square_mm=float(square_mm),square_size_source='operator-reported measurement',moving_subject='camera',
                 camera_pose_operator_fixed=False,optics_focus_operator_fixed=True,exposure_timestamp_valid=False,
                 source_timestamps_not_inferred=True,shared_board_origin_known=False,mode_equivalence_to_sdk_verified=False,
                 dataset_role='manual_calibration_candidates_not_yet_pose_screened')
    summary=dict(images=len(rows),supported_grid_candidates=sum(r['found'] for r in rows),distinct_image_grid_candidates=len(previous),
                 no_resizing_or_reencoding=True,metric_valid=False)
    for name,value in [('capture.json',capture),('session.json',session),('corner-diagnostics.json',rows),('source-files.json',mapping),('import-summary.json',summary)]:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--square-mm',type=float,required=True);p.add_argument('--expected-size',nargs=2,type=int,default=[1920,1080]);a=p.parse_args()
    cv2.setNumThreads(1);print(json.dumps(import_session(a.images,a.output,a.square_mm,a.expected_size)),flush=True)


if __name__=='__main__':main()
