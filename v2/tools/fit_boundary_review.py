"""Fit manual outer-edge points without snapping them to algorithmic boundaries.

Produces scale-table candidates only, never an automatically qualified calibration.
Evaluation-video labels cannot enter the calibration candidate list.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from refine_support_ellipse import model,rectangle,ellipse_residual
from trough_width_reference import local_trough_width,cross_track_diameter_ratio


def fit_reviews(pack,annotations):
    if annotations.get('format_version')!=1 or annotations.get('pack_id')!=pack['pack_id']:raise ValueError('Annotation pack mismatch')
    samples={s['id']:s for s in pack['samples']};seen=set();records=[];calibration=[]
    for r in annotations['samples']:
        key=r['id']
        if key not in samples or key in seen:raise ValueError('Unknown or duplicate sample ID')
        seen.add(key);s=samples[key];out=dict(id=key,role=s['role'],fit_valid=False,scale_table_candidate=False)
        if type(r.get('reviewed')) is not bool:raise ValueError('Reviewed flag must be an explicit boolean')
        if not r['reviewed']:records.append(out|dict(reason='unreviewed'));continue
        reviewer=r.get('reviewer',annotations.get('reviewer',''))
        if not isinstance(reviewer,str) or not reviewer.strip():raise ValueError('Reviewed record requires reviewer provenance')
        if r.get('visibility')!='clear':records.append(out|dict(reason='not_a_clear_outer_edge_annotation'));continue
        points=np.asarray(r['outer_points_full_px'],float)
        if points.size==0 or len(points)<8:records.append(out|dict(reason='fewer_than_eight_manual_points'));continue
        if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():raise ValueError('Invalid manual points')
        origin=np.asarray(s['crop']['origin']);extent=origin+np.asarray(s['crop']['size'])
        if np.any(points<origin) or np.any(points>extent) or np.any(points<0) or np.any(points>np.asarray(s['image_size'])-1):raise ValueError('Manual points outside source crop')
        if len(np.unique(points,axis=0))<8:records.append(out|dict(reason='insufficient_distinct_points'));continue
        try:state=model(cv2.fitEllipseAMS(points.astype(np.float32).reshape(-1,1,2)))
        except cv2.error:records.append(out|dict(reason='manual_ellipse_fit_failed'));continue
        if not np.isfinite(state).all() or min(state[2:4])<2 or max(state[2:4])*2>max(s['crop']['size']) or np.any(state[:2]<origin) or np.any(state[:2]>extent):
            records.append(out|dict(reason='invalid_manual_fit_geometry'));continue
        angles=np.sort(np.mod(np.arctan2(points[:,1]-state[1],points[:,0]-state[0]),2*np.pi))
        gap=float(np.degrees(np.diff(np.r_[angles,angles[0]+2*np.pi]).max()))
        if gap>120:records.append(out|dict(reason='insufficient_manual_angular_coverage',maximum_gap_deg=gap));continue
        ellipse=rectangle(state);residual=float(np.quantile(ellipse_residual(points,state),.95));width=local_trough_width(s['trough_frame'],ellipse['center'])
        out.update(fit_valid=True,reason='manual_points_fit_only',reviewer=reviewer.strip(),ellipse=ellipse,
            point_residual_p95_px=residual,maximum_gap_deg=gap,source_sha256=s['source_sha256'],frame=s['frame'],
            local_trough_width_px=width,point_source='manual points only; no image-gradient snapping',
            independent_physical_truth=False,measurement_valid=False)
        if width is not None:
            out['diameter_to_width_ratios']=(np.sort(ellipse['diameters'])/width).tolist()
            out['cross_track_diameter_ratio']=cross_track_diameter_ratio(s['trough_frame'],ellipse)
        if s['role']=='calibration_review' and width is not None:
            out['scale_table_candidate']=True;calibration.append(out.copy())
        records.append(out)
    missing=set(samples)-seen
    for key in sorted(missing):records.append(dict(id=key,role=samples[key]['role'],fit_valid=False,scale_table_candidate=False,reason='annotation_missing'))
    return dict(format_version=1,pack_id=pack['pack_id'],records=records,calibration_candidates=calibration,
        real_scale_reference_qualified=False,qualified_knots=[],
        notes='Manual fits remain provisional. Need reviewed physical edge identity, repeated sampling, context and interpolation validation. Evaluation samples are excluded from calibration candidates.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pack',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=fit_reviews(json.loads(a.pack.read_text(encoding='utf-8-sig')),json.loads(a.annotations.read_text(encoding='utf-8-sig')))
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps(dict(manual_fits=sum(r['fit_valid'] for r in result['records']),calibration_candidates=len(result['calibration_candidates']),qualified_knots=0)))


if __name__=='__main__':main()
