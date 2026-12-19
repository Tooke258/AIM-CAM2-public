"""GPU replay checks with synthetic timing; not OV2640 exposure calibration."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from make_timing_fixture import generate as generate_timing

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
p.add_argument('--opencv', type=Path, default=Path('E:/opencv-cuda-4.13.0'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
root, out = args.root.resolve(), args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
exe = root / 'build/Release/ball_tracker_v2.exe'
if not exe.exists():
    exe = root / 'bin/ball_tracker_v2.exe'
env = os.environ.copy()
env['PATH'] = os.pathsep.join(sorted({str(f.parent) for f in args.opencv.rglob('*.dll')})) + os.pathsep + env['PATH']
profile = dict(format_version=1, profile_id='synthetic-counter-replay', tick_hz=100000000.0,
               nominal_fps=30.0, event='vsync_rising', exposure_mapping_status='unknown', synthetic_only=1)
profile_path = out / 'synthetic-timing.json'
profile_path.write_text(json.dumps(profile, indent=2))
base = 18000000000000000000  # Above 2^53: must survive CSV and C++ uint64 parsing.


def ticks(path, count, scale=1, extra=False):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame_index', 'frame_id', 'timestamp_ticks'])
        for i in range(count + int(extra)):
            w.writerow([i, 100 + i, base + round(i * scale * 1e8 / 30)])


def run(name, video, timing=None, selected=profile_path, limit=None, extra=(), fail=None):
    target = out / name
    cmd = [str(exe), '--input', str(video), '--output', str(target), '--no-video',
           '--kinematics', str(root / 'tests/fixtures/kinematics-reference.json')]
    if timing is not None:
        cmd += ['--timestamps', str(timing), '--timing-profile', str(selected)]
    if limit:
        cmd += ['--max-frames', str(limit)]
    cmd += list(extra)
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, errors='replace')
    if fail:
        assert result.returncode and fail in result.stderr, (name, result.stderr)
        return
    assert result.returncode == 0, (name, result.stderr)
    print(result.stdout.strip(), flush=True)
    rows = list(csv.DictReader((target / 'track.csv').open()))
    meta = json.loads((target / 'timing_model.json').read_text())
    assert all(float(r['prediction_time_s']) > float(r['time_s']) for r in rows)
    return rows, meta


# Same image trajectory played with twice the acquisition interval: v/2 and a/4.
normal_ticks, slow_ticks = out / 'normal.csv', out / 'slow.csv'
ticks(normal_ticks, 90)
ticks(slow_ticks, 90, 2)
a, meta = run('normal', root / 'assets/motion.mp4', normal_ticks, limit=90)
b, _ = run('double-interval', root / 'assets/motion.mp4', slow_ticks, limit=90)
assert meta['source'] == 'fpga_ticks' and meta['synthetic_only'] == 1
assert meta['exposure_time_valid'] == 0 and meta['rolling_shutter_corrected'] == 0
assert int(a[-1]['timestamp_ticks']) == base + round(89 * 1e8 / 30)
assert all(r['exposure_time_valid'] == '0' and r['timestamp_synthetic'] == '1' for r in a)
ratios = {'velocity': [], 'acceleration': []}
for x, y in zip(a[35:], b[35:]):
    v1, v2 = math.hypot(float(x['vx_px_s']), float(x['vy_px_s'])), math.hypot(float(y['vx_px_s']), float(y['vy_px_s']))
    acc1, acc2 = math.hypot(float(x['ax_px_s2']), float(x['ay_px_s2'])), math.hypot(float(y['ax_px_s2']), float(y['ay_px_s2']))
    ratios['velocity'].append(v2 / v1)
    if acc1 > 1:
        ratios['acceleration'].append(acc2 / acc1)
assert abs(float(np.median(ratios['velocity'])) - .5) < .015, ratios
assert abs(float(np.median(ratios['acceleration'])) - .25) < .05, ratios

# Optical positions generated at irregular acquisition times with missing frame IDs.
video, jitter_ticks = out / 'jitter-drop.mp4', out / 'jitter-drop.csv'
truth = generate_timing(video, jitter_ticks)
correct, _ = run('jitter-correct', video, jitter_ticks)
wrong, _ = run('jitter-video-fps-baseline', video)
errors = {}
for name, rows in [('hardware_timing', correct), ('nominal_video_baseline', wrong)]:
    values = [math.hypot(float(r['vx_px_s']) - 60, float(r['vy_px_s']) - 20) for r in rows[35:]]
    errors[name] = dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)))
assert errors['hardware_timing']['p95'] < 3, errors
assert errors['hardware_timing']['median'] < .4 * errors['nominal_video_baseline']['median'], errors
assert sum(int(r['dropped_before']) for r in correct) == 32
for i, r in enumerate(correct):
    assert abs(float(r['time_s']) - truth[i]) < 6e-9
    if i:
        assert abs(float(r['dt_s']) - (truth[i] - truth[i - 1])) < 1.1e-8

mapped = dict(profile, profile_id='synthetic-exposure-map', exposure_mapping_status='calibrated',
              exposure_start_offset_us=-1500, exposure_us=500, reference_raw_row=0)
mapped_path = out / 'synthetic-exposure-map.json'
mapped_path.write_text(json.dumps(mapped))
c, _ = run('mapped', root / 'assets/motion.mp4', normal_ticks, selected=mapped_path, limit=90)
for raw, fixed in zip(a, c):
    assert abs(float(fixed['time_s']) - float(raw['time_s']) + .00125) < 1e-12
    assert fixed['exposure_time_valid'] == '1' and fixed['timestamp_synthetic'] == '1'
    for field in ['center_x', 'vx_px_s', 'ax_px_s2']:
        assert abs(float(raw[field]) - float(fixed[field])) < 1e-10

short = out / 'short.csv'
ticks(short, 2)
run('short-reject', video, short, fail='shorter than decoded')
long = out / 'long.csv'
ticks(long, 181)
run('long-reject', video, long, fail='longer than decoded')
duplicate = out / 'duplicate.csv'
duplicate.write_text('frame_index,frame_id,timestamp_ticks\n0,1,100\n1,2,100\n')
run('duplicate-reject', video, duplicate, fail='increase strictly')
run('pair-reject', video, extra=['--timestamps', str(normal_ticks)], fail='supplied together')
mapped['reference_raw_row'] = 600
bad_row = out / 'bad-row.json'
bad_row.write_text(json.dumps(mapped))
run('row-reject', video, jitter_ticks, selected=bad_row, fail='reference_raw_row outside')
result = dict(checks='PASS', synthetic_only=True, velocity_units='pixels/second', errors=errors,
              time_scale_median_ratios={k: float(np.median(v)) for k, v in ratios.items()}, dropped_frames=32)
(out / 'validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
