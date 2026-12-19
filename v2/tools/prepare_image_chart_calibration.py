"""Attach provisional endpoint image coordinates to independent manual fits only.

This is a calibration worksheet, NOT a qualified scale model. Relative pitch is
unknown in existing images; no dynamic table or tracker gate is auto-populated.
"""
import argparse
import hashlib
import json
from pathlib import Path
from trough_end_reference import image_strip_coordinate


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(manual,observations):
    by={r['id']:r for r in observations}
    if len(by)!=len(observations):raise ValueError('Duplicate endpoint observation IDs')
    records=[]
    for fit in manual['records']:
        if fit['role']!='calibration_review' or not fit.get('scale_table_candidate'):continue
        ref=by.get(fit['id'])
        if ref is None:raise ValueError('Missing calibration reference '+fit['id'])
        if ref['role']!='calibration_review' or ref['source_sha256']!=fit['source_sha256']:
            raise ValueError('Role/source mismatch')
        coordinate=image_strip_coordinate(ref['reference'],ref['end_reference'],fit['ellipse']['center'])
        records.append(dict(id=fit['id'],role=fit['role'],source_sha256=fit['source_sha256'],image_sha256=ref['image_sha256'],
            manual_center=fit['ellipse']['center'],manual_diameters=fit['ellipse']['diameters'],
            diameter_to_width_ratios=fit['diameter_to_width_ratios'],image_coordinate=coordinate,
            relative_pitch_rad=None,endpoint_identity_qualified=False,physical_position_qualified=False))
    valid=[r['image_coordinate']['q_image'] for r in records if r['image_coordinate']['valid']]
    return dict(format_version=1,kind='unqualified_image_chart_calibration_worksheet',records=records,
        reviewed_calibration_records=len(records),coordinate_records=len(valid),
        provisional_q_image_coverage=[min(valid),max(valid)] if valid else None,
        evaluation_records_used=False,relative_pitch_available=False,dynamic_model_generated=False,
        metric_valid=False,not_an_acceptance_gate=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['manual-fits','end-observations','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output file must not already exist')
    result=prepare(json.loads(a.manual_fits.read_text(encoding='utf-8')),json.loads(a.end_observations.read_text(encoding='utf-8')))
    result['input_sha256']={str(path):sha(path) for path in [a.manual_fits,a.end_observations]}
    result['algorithm_sha256']={name:sha(Path(__file__).parent/name) for name in ['prepare_image_chart_calibration.py','trough_end_reference.py']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','input_sha256','algorithm_sha256']}),flush=True)


if __name__=='__main__':main()
