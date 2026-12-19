"""Join supported full-frame centers to calibrated rail geometry; never fill missing observations."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from rail_spatial import PastPitchSamples, RailSpatialSolver


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--track', type=Path, required=True, help='benchmark_support_targets result JSON')
    p.add_argument('--target', default='white')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--pitch-samples', type=Path)
    p.add_argument('--frame-clock-id', default='cam2_device_monotonic')
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    solver = RailSpatialSolver(config)
    capture = json.loads((a.capture/'capture.json').read_text())
    solver.validate_frame_size(capture['delivered_size'])
    records = json.loads(a.track.read_text())
    if records.get('manual_seeds_diagnostic'):
        p.error('Manual-seed diagnostics are not automatic tracker measurements')
    tracking_rows = [r for r in records['frames'] if r['target'] == a.target]
    if not tracking_rows or len({r['frame'] for r in tracking_rows}) != len(tracking_rows):
        p.error('Need nonempty, unique frame rows for the requested target')
    timing = list(csv.DictReader((a.capture/'frames.csv').open(newline='')))
    frame_times = {r['image']:int(r['read_return_monotonic_ns']) for r in timing}
    if len(frame_times) != len(timing):
        p.error('Duplicate capture image timestamps')
    stream = None
    if config['rail']['pitch_source'] == 'samples':
        if not a.pitch_samples:
            p.error('Sampled pitch needs --pitch-samples in the declared frame clock')
        stream = PastPitchSamples(json.loads(a.pitch_samples.read_text()), a.frame_clock_id,
                                  config['gates']['max_pitch_age_ns'])
    elif a.pitch_samples:
        p.error('Fixed pitch configuration must not silently ignore pitch samples')
    rows = []
    last_stamp = None
    for record in tracking_rows:
        stamp = frame_times[record['frame']]
        if last_stamp is not None and stamp <= last_stamp:
            p.error('Tracker frame timestamps must increase strictly')
        last_stamp = stamp
        result, upstream_reason = record['result']
        center = result['center'] if result else None
        pose = stream.sample(stamp) if stream else None
        spatial = solver.solve(center, pose)
        rows.append(dict(frame=record['frame'], target=a.target, time_ns=stamp,
                         time_reference='camera_read_return_not_exposure', frame_clock_id=a.frame_clock_id,
                         exposure_timestamp_valid=False,
                         pixel_center=center, upstream_reason=upstream_reason, pitch_sample=pose,
                         offline_replay=True, **spatial))
    report = dict(frames=len(rows), pixel_supported=sum(r['pixel_supported'] for r in rows),
                  geometry_valid=sum(r['geometry_valid'] for r in rows), metric_valid=sum(r['metric_valid'] for r in rows),
                  reasons=dict(Counter(r['reason'] for r in rows)), no_absolute_position_truth=True,
                  coordinate_frame='camera_x_right_y_down_z_forward',
                  unconstrained_3d=False, support_radius_used=False,
                  velocity_and_acceleration_computed=False, exposure_timestamp_available=False,
                  config_path=str(a.config), config=config, capture_metadata=capture)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'spatial.json').write_text(json.dumps(dict(summary=report, frames=rows), indent=2, allow_nan=False)+'\n')
    with (a.output/'spatial.csv').open('w', newline='') as f:
        names=['frame','target','time_ns','time_reference','frame_clock_id','exposure_timestamp_valid',
               'pixel_x','pixel_y','pixel_supported','geometry_valid','metric_valid','status','reason',
               'along_rail_m','x_camera_m','y_camera_m','z_camera_m',
               'candidate_along_rail_m','candidate_x_camera_m','candidate_y_camera_m','candidate_z_camera_m',
               'ray_line_distance_m','reprojection_error_px','angular_condition','off_axis_angle_rad',
               'pitch_rad','support_radius_used','radius_valid','offline_replay']
        writer=csv.DictWriter(f, fieldnames=names); writer.writeheader()
        for r in rows:
            point = r['position_camera_m'] or [None]*3
            candidate = r['candidate_position_camera_m'] or [None]*3
            row={k:r[k] for k in names if k in r}
            pixel=r['pixel_center'] or [None]*2
            row.update(x_camera_m=point[0],y_camera_m=point[1],z_camera_m=point[2],
                       pixel_x=pixel[0],pixel_y=pixel[1],
                       candidate_x_camera_m=candidate[0],candidate_y_camera_m=candidate[1],candidate_z_camera_m=candidate[2],
                       radius_valid=False)
            writer.writerow(row)
    print(json.dumps({k:report[k] for k in ('frames','pixel_supported','geometry_valid','metric_valid','reasons')}),flush=True)


if __name__ == '__main__':
    main()
