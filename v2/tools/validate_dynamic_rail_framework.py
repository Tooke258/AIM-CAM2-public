"""Synthetic interface trajectories: tilt alone must not become along-rail motion.

Pixels are ideal ball-center rays, NOT fitted sphere silhouette centers. Scale
features are scripted bilinear ratios, NOT rendered/calibrated optical features.
All results are numerical diagnostics; no synthetic row can become measured.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from dynamic_scale_reference import FLAGS
from rail_observation_pipeline import RailObservationPipeline
from rail_spatial import RailSpatialSolver


def fixture():
    c=json.loads((Path(__file__).resolve().parents[1]/'configs/rail-spatial-synthetic-example.json').read_text())
    c['rail']['pitch_source']='samples';c['geometry_id']='synthetic_dynamic_rail'
    c['camera']['distortion']=[0.,0.,0.,0.,0.]
    context=dict(image_size=c['camera']['image_size'],coordinate_space='delivered_raw_pixels',
        optics_state_id='synthetic_pinhole',geometry_id=c['geometry_id'],sensor_roi_px=[0,0,1920,1080])
    bounds=[[[[.47+.1*i+.04*j,.53+.1*i+.04*j],[.49+.1*i+.04*j,.55+.1*i+.04*j]] for i in range(2)] for j in range(2)]
    table=dict(format_version=1,kind='position_pitch_scale_grid',reference_id='synthetic_dynamic_scale',synthetic_only=True,
        edge_pair_id='synthetic_edges',context=context,qualification={k:True for k in FLAGS},
        s_m=[-.08,.08],pitch_rad=[-.6,.6],diameter_ratio_intervals=bounds,
        evidence=[['synthetic_00','synthetic_01'],['synthetic_10','synthetic_11']],
        validated_cells=[[True]],max_s_gap_m=.17,max_pitch_gap_rad=1.3)
    return c,table,context


def run_case(name,quantized=False,wrong_size=False):
    c,table,context=fixture();frames=[];truth=[];samples=[]
    for i in range(300):
        stamp=round(i*1000000000/30);t=stamp/1e9
        angle=.5*math.sin(.9*t)
        s=.045 if name=='tilt_only' else .065*math.sin(1.1*t)
        rot,_=cv2.Rodrigues(np.array([0.,angle,0.]))
        point=np.array(c['rail']['pivot_camera_m'])+rot@np.array([s,0.,0.])
        uv,_=cv2.projectPoints(point.reshape(1,1,3),np.zeros(3),np.zeros(3),np.array(c['camera']['matrix']),np.array(c['camera']['distortion']))
        center=uv.reshape(2).tolist();minor=.5+.1*(s+.08)/.16+.04*(angle+.6)/1.2
        diameters=[100*minor,100*(minor+.02)]
        if wrong_size:diameters=[d*.7 for d in diameters]
        frames.append(dict(frame=i,timestamp_ns=stamp,center=center,center_projection_qualified=False,
            ellipse=dict(center=center,diameters=diameters,angle_deg=0.),
            reference=dict(valid=True,edge_pair_id='synthetic_edges',top=dict(coefficients=[0.,490.]),
                bottom=dict(coefficients=[0.,590.]),x_coverage=[0,1919])))
        measured=round(angle/math.radians(.09))*math.radians(.09) if quantized else angle
        samples.append(dict(timestamp_ns=stamp,pitch_rad=measured,valid=True,reference_valid=True))
        truth.append(s)
    data=dict(clock_id='synthetic_clock',angle_reference='relative_to_configured_camera_rail_zero',samples=samples)
    pipeline=RailObservationPipeline(c,table,context,
        dict(clock_id='synthetic_clock',timestamp_reference='synthetic_exposure',exposure_timestamp_valid=False),data)
    rows=[pipeline.process(frame) for frame in frames]
    errors=[abs(r['candidate_along_rail_m']-s) for r,s in zip(rows,truth)]
    zero=RailSpatialSolver(c)
    ignored=[zero.solve(f['center'],dict(valid=True,pitch_rad=0.))['candidate_along_rail_m'] for f in frames]
    assert all(r['spatial']['geometry_valid'] and not r['metric_valid'] for r in rows)
    if wrong_size:assert all(r['scale']['reason']=='scale_mismatch' for r in rows)
    else:assert all(r['scale']['consistent'] for r in rows)
    if not quantized:assert max(errors)<1e-9
    return dict(case=name,frames=len(rows),pitch_quantization_deg=.09 if quantized else 0.,wrong_size=wrong_size,
        geometry_valid=sum(r['spatial']['geometry_valid'] for r in rows),scale_consistent=sum(r['scale']['consistent'] for r in rows),
        metric_valid=sum(r['metric_valid'] for r in rows),max_numerical_s_error_m=max(errors),
        p95_numerical_s_error_m=float(np.quantile(errors,.95)),
        ignoring_pitch_max_s_error_m=max(abs(s-v) for s,v in zip(truth,ignored)),
        rejection_reasons=dict(Counter(reason for r in rows for reason in r['rejection_reasons']))),rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output directory must not already exist')
    summaries=[];all_rows=[]
    for case,quantized,wrong_size in [('tilt_only',False,False),('tilt_slide',False,False),('tilt_slide',True,False),('tilt_slide',False,True)]:
        summary,rows=run_case(case,quantized,wrong_size);summaries.append(summary);all_rows.append(rows)
    c,table,context=fixture()
    summary=dict(synthetic_only=True,not_a_physical_accuracy_benchmark=True,scale_features_scripted_not_rendered=True,
        pixels_are_ideal_center_rays_not_silhouette_centers=True,cases=summaries,
        algorithm_hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ['rail_observation_pipeline.py','dynamic_scale_reference.py','rail_spatial.py','validate_dynamic_rail_framework.py']})
    a.output.mkdir(parents=True,exist_ok=False)
    for name,data in [('summary.json',summary),('fixture.json',dict(spatial=c,scale=table,context=context)),('observations.json',all_rows)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
