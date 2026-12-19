"""Export native/baseline observations as angle-only packets; PTS is not exposure."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import cv2
from bearing_output import BearingOutput


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def timestamp(row):
    pts=row['pts'];base=row['time_base']
    if type(pts) is not int or pts<0 or len(base)!=2 or any(type(v) is not int or v<=0 for v in base):raise ValueError('Explicit nonnegative PTS and positive time base required')
    return round(Fraction(pts*base[0]*1000000000,base[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['observations-dir','video','camera-config','output-config','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    rows_path=a.observations_dir/'observations.json';summary_path=a.observations_dir/'summary.json'
    rows=read(rows_path);upstream=read(summary_path)
    if len(rows)!=upstream['frames'] or not rows:raise ValueError('Incomplete observations')
    if sha(a.video)!=upstream['source_sha256']:raise ValueError('Video/observation source differs')
    cap=cv2.VideoCapture(str(a.video))
    try:size=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    finally:cap.release()
    clock=dict(clock_id='video_pts:'+upstream['source_sha256'],timestamp_reference='video_pts',exposure_timestamp_valid=False)
    producer=BearingOutput(read(a.camera_config),read(a.output_config),clock,size)
    packets=[];diagnostics=[]
    for row in rows:
        supported=row['center'] is not None and row['reason']=='provisional_current_boundary'
        packet,debug=producer.process(row['frame'],timestamp(row),row['center'],supported,row.get('prediction_used',False))
        packets.append(packet);diagnostics.append(dict(frame_id=row['frame'],source_pts=row['pts'],source_time_base=row['time_base'],
            upstream_reason=row['reason'],**debug))
    summary=dict(frames=len(rows),angle_estimates=sum(p['alpha_rad'] is not None for p in packets),
        qualified_angles=sum(p['angle_valid'] for p in packets),missing_angles=sum(p['alpha_rad'] is None for p in packets),
        reasons=dict(Counter(p['reason'] for p in packets)),source_sha256=upstream['source_sha256'],
        coordinates_not_refitted=True,predictions_inserted=False,metric_position_computed=False,velocity_computed=False,
        timestamp_reference='video_pts',exposure_timestamp_valid=False,old_video_optics_match_verified=False,
        input_sha256={str(path):sha(path) for path in [rows_path,summary_path,a.camera_config,a.output_config]},
        source_code_sha256={name:sha(Path(__file__).parent/name) for name in ['bearing_output.py','pixel_bearing.py','rail_spatial.py','replay_bearing_output.py']})
    a.output.mkdir(parents=True,exist_ok=False)
    data=dict(session=producer.session(),frames=packets)
    for name,value in [('bearing-output.json',data),('diagnostics.json',diagnostics),('summary.json',summary)]:
        (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (a.output/'bearing-output.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['frame_id','timestamp_ns','alpha_rad','angle_valid','reason']);writer.writeheader();writer.writerows(packets)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
