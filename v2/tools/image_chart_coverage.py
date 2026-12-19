"""Experimental reviewed image-position coverage, not physical rail coordinates.

Current independently detected endcaps register position to the trough. No
extrapolation, endpoint holding, scale learning or qualification is performed.
"""
from copy import deepcopy
import numpy as np
from trough_end_reference import image_strip_coordinate


def make_image_chart_coverage(worksheet,scale_model):
    if worksheet.get('kind')!='unqualified_image_chart_calibration_worksheet':
        raise ValueError('Expected independent manual image-chart worksheet')
    if worksheet.get('evaluation_records_used') is not False:
        raise ValueError('Evaluation records cannot define coverage')
    records=worksheet['records'];ids=[r['id'] for r in records]
    size_ids=list(scale_model['calibration_ids'])
    additional=worksheet.get('position_only_calibration_ids',[])
    if not isinstance(additional,list) or any(not isinstance(v,str) or not v for v in additional):
        raise ValueError('Explicit position-only calibration IDs required')
    if len(set(additional))!=len(additional) or set(additional)&set(size_ids):
        raise ValueError('Position-only evidence must be distinct')
    if len(set(ids))!=len(ids) or set(ids)!=set(size_ids+additional):
        raise ValueError('Coverage must match the frozen scale calibration IDs')
    values=[]
    for r in records:
        coordinate=r['image_coordinate']
        if r['role']!='calibration_review' or not coordinate.get('valid'):
            raise ValueError('Every record needs a calibration-only image coordinate')
        if coordinate.get('coordinate_system')!='distorted_image_strip_fraction':
            raise ValueError('Unexpected image coordinate system')
        q=coordinate['q_image']
        if not np.isfinite(q) or not 0<=q<=1:raise ValueError('Invalid image fraction')
        values.append(float(q))
    if len(values)<3 or min(values)==max(values):raise ValueError('Insufficient position support')
    return dict(format_version=1,kind='provisional_reviewed_image_chart_coverage',
        calibration_ids=ids,scale_calibration_ids=size_ids,position_only_calibration_ids=additional,
        q_image_coverage=[min(values),max(values)],
        coordinate_system='distorted_image_strip_fraction',extrapolation_allowed=False,
        position_margin=0.,endpoint_identity_qualified=False,measurement_valid=False,
        reference_scope='Research replay only; same white-trough edge identity, image mode and near-horizontal scene. Not pose invariant.')


class ImageChartFrameCoverage:
    def __init__(self,model,ends):
        self.model=deepcopy(model);self.ends=deepcopy(ends)
        if self.model.get('kind')!='provisional_reviewed_image_chart_coverage':
            raise ValueError('Unsupported position coverage')
        bounds=np.asarray(self.model['q_image_coverage'],float)
        if bounds.shape!=(2,) or not np.isfinite(bounds).all() or not 0<=bounds[0]<bounds[1]<=1:
            raise ValueError('Invalid image coverage')
        if self.model.get('extrapolation_allowed') is not False or self.model.get('position_margin')!=0:
            raise ValueError('No coverage extrapolation or added margin allowed')

    def evaluate(self,strip,point):
        q=image_strip_coordinate(strip,self.ends,point)
        out=dict(consistent=False,coverage_reference='reviewed_image_chart',
            endpoint_identity_qualified=False,measurement_valid=False,image_coordinate=q)
        if not q['valid']:return out|dict(reason='image_chart_'+q['reason'])
        lo,hi=self.model['q_image_coverage']
        passed=lo<=q['q_image']<=hi
        return out|dict(consistent=bool(passed),q_image_coverage=[lo,hi],
            reason='provisional_image_chart_covered' if passed else 'outside_reviewed_image_chart_coverage')
