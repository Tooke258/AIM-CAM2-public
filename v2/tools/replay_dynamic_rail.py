"""Adapt saved trough replay to the dynamic rail framework; MP4 PTS is not exposure."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from rail_observation_pipeline import RailObservationPipeline


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def adapt_observation(row):
    pts=row['pts'];base=row['time_base']
    if type(pts) is not int or pts<0 or len(base)!=2 or any(type(v) is not int or v<=0 for v in base):
        raise ValueError('Explicit nonnegative PTS and positive rational time base required')
    if type(row['frame']) is not int or row['frame']<0:raise ValueError('Invalid frame index')
    return dict(frame=row['frame'],timestamp_ns=round(Fraction(pts*base[0]*1000000000,base[1])),
                center=row['center'],ellipse=row['ellipse'],reference=row['reference'],
                upstream_reason=row['reason'],center_projection_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['observations-dir','spatial-config','scale-config','capture-context','output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--frame-clock-id',required=True,help='Clock ID for the recording timeline; not a sensor clock without mapping')
    p.add_argument('--pitch-samples',type=Path)
    a=p.parse_args()
    if a.output.exists():p.error('Output directory must not already exist')
    input_path=a.observations_dir/'observations.json';summary_path=a.observations_dir/'summary.json'
    observations=load(input_path);upstream=load(summary_path)
    if not observations or upstream['frames']!=len(observations):raise ValueError('Incomplete observations')
    if any(b['frame']<=f['frame'] for f,b in zip(observations,observations[1:])):raise ValueError('Frame indices must increase')
    timing=dict(clock_id=a.frame_clock_id,timestamp_reference='video_pts',exposure_timestamp_valid=False)
    pipeline=RailObservationPipeline(load(a.spatial_config),load(a.scale_config),load(a.capture_context),timing,
                                     load(a.pitch_samples) if a.pitch_samples else None)
    rows=[pipeline.process(adapt_observation(r)) for r in observations]
    summary=dict(frames=len(rows),pixel_supported=sum(r['spatial']['pixel_supported'] for r in rows),
                 geometry_valid=sum(r['spatial']['geometry_valid'] for r in rows),metric_valid=sum(r['metric_valid'] for r in rows),
                 reasons=dict(Counter(r['reason'] for r in rows)),
                 unavailable_pose_frames=sum(not r['pitch_sample']['valid'] for r in rows),
                 input_centers_preserved=all(r['pixel_center']==f['center'] for r,f in zip(rows,observations)),
                 source_sha256=upstream['source_sha256'],upstream_observations_sha256=sha(input_path),
                 upstream_summary_sha256=sha(summary_path),clock=timing,
                 upstream_center_projection_qualified=False,no_predictions_inserted=True,velocity_computed=False,
                 calibration_and_exposure_not_inferred=True,
                 input_hashes={str(path):sha(path) for path in [a.spatial_config,a.scale_config,a.capture_context]+([a.pitch_samples] if a.pitch_samples else [])},
                 algorithm_hashes={name:sha(Path(__file__).parent/name) for name in ['rail_observation_pipeline.py','dynamic_scale_reference.py','rail_spatial.py','replay_dynamic_rail.py']})
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
