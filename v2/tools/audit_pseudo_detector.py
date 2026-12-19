"""Evaluate automatic pseudo acquisition separately from manual-center mapping."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from pseudo_boundary_detector import build_pseudo_envelope,detect_pseudo_boundary
from fit_pseudo_outer_mapping import predict_mapping
from paired_boundary_calibration import PairGeometry
from trough_strip_reference import detect_trough_strip
from fit_yolo_bearing_bias import stats
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['pairs','pack','camera-config','mapping','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False)
    pairs=read(a.pairs);pack=read(a.pack);geometry=PairGeometry(read(a.camera_config));mapping=read(a.mapping)
    if geometry.fingerprint!=mapping['camera_model_fingerprint'] or pack['camera_model_fingerprint']!=geometry.fingerprint:raise ValueError('Camera mismatch')
    samples={s['id']:s for s in pack['samples']};images={};gray={}
    for s in pack['samples']:
        path=a.pack.parent/s['assets']['full']
        if sha(path)!=s['image_sha256']:raise ValueError('Image changed')
        images[s['id']]=cv2.imread(str(path));gray[s['id']]=cv2.cvtColor(images[s['id']],cv2.COLOR_BGR2GRAY)
    train=[r for r in pairs['records'] if r['role']=='calibration_review' and r['pair_available']]
    envelope=build_pseudo_envelope(train,gray)
    # Save the detector envelope before any evaluation-image predictions.
    (a.output/'detector.frozen-before-evaluation.json').write_text(json.dumps(envelope,indent=2)+'\n')
    names=['pseudo_boundary_detector.py','audit_pseudo_detector.py','refine_support_ellipse.py','fit_pseudo_outer_mapping.py']
    frozen={n:sha(Path(__file__).parent/n) for n in names};(a.output/'sources').mkdir()
    for n in names:shutil.copyfile(Path(__file__).parent/n,a.output/'sources'/n)
    rows=[]
    for r in pairs['records']:
        s=samples[r['id']];reference=detect_trough_strip(gray[r['id']]);coarse=s['yolo']
        fit,detail=detect_pseudo_boundary(gray[r['id']],coarse,reference,envelope) if coarse else (None,dict(reason='no_unique_coarse'))
        # All annotations below are read only after the current-image prediction.
        corrected=None;error=pseudo_error=None
        if fit:
            obs=geometry.center(fit['center'])['normalized_xy'];xy=predict_mapping(mapping,obs);corrected=geometry.bearing.camera.project([*xy,1.]).tolist()
            if r['pair_available']:
                error=float(np.linalg.norm(np.asarray(corrected)-r['outer_ellipse']['center']));pseudo_error=float(np.linalg.norm(np.asarray(fit['center'])-r['pseudo_ellipse']['center']))
        rows.append(dict(id=r['id'],role=r['role'],pseudo_ellipse=fit['ellipse'] if fit else None,corrected_center=corrected,corrected_outer_difference_px=error,detected_pseudo_difference_px=pseudo_error,detail=detail))
        print(r['id'],detail['reason'],error,flush=True)
    evaluation=[r for r in rows if r['role']=='evaluation_review'];outputs=[r for r in evaluation if r['corrected_center'] is not None]
    summary=dict(evaluation_samples=len(evaluation),automatic_outputs=len(outputs),missing_ids=[r['id'] for r in evaluation if r['corrected_center'] is None],
        corrected_outer_difference_px=stats([r['corrected_outer_difference_px'] for r in outputs]),detected_pseudo_difference_px=stats([r['detected_pseudo_difference_px'] for r in outputs]),
        independently_qualified_accuracy=False,adopted=False,model_domain_extrapolation_not_qualified=True,
        input_sha256={str(q):sha(q) for q in [a.pairs,a.pack,a.camera_config,a.mapping]},algorithm_sha256=frozen)
    if frozen!={n:sha(Path(__file__).parent/n) for n in names}:raise ValueError('Algorithm changed during evaluation')
    for n,v in [('observations.json',rows),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
