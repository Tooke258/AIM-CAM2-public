"""Export provisional real-image K/D into an explicitly non-measurement ray model."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from pixel_bearing import PixelBearing


def build_candidate(template,report):
    if report.get('candidate_only') is not True or report.get('intrinsics_qualified') is not False:
        raise ValueError('Expected an explicitly unqualified calibration candidate')
    if not report.get('inverse_domain_check',{}).get('sampled_inverse_consistency_passed'):
        raise ValueError('Candidate failed or lacks sampled inverse validation')
    if report['image_size']!=template['camera']['image_size']:raise ValueError('Calibration/template image mode differs')
    c=deepcopy(template);c.pop('bearing_assumption',None)
    c.update(candidate_only=True,synthetic_only=False,purpose='offline_candidate_bearing_only')
    c['camera'].update(matrix=report['camera_matrix'],distortion=report['distortion'],distortion_model='brown_conrady')
    c['qualification']={name:False for name in c['qualification']}
    c['candidate_calibration']=dict(model=report['model'],image_size=report['image_size'],
        held_out_corner_reprojection=report['held_out'],independent_metric_truth=False,
        continuous_domain_validation_available=False,center_projection_qualified=False)
    c['notes']='Provisional K/D from manual images. Raw full-frame pixels only; not a verified angle or metric observation. Installation, center identity and exposure timing remain unqualified.'
    PixelBearing(c)
    return c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['template','calibration-report','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=build_candidate(json.loads(a.template.read_text()),json.loads(a.calibration_report.read_text()))
    result['candidate_calibration']['source_report_sha256']=hashlib.sha256(a.calibration_report.read_bytes()).hexdigest()
    with a.output.open('x',encoding='utf-8') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Exported offline candidate ray configuration:',a.output)


if __name__=='__main__':main()
