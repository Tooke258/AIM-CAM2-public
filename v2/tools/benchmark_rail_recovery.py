"""Compare native rail tracking with/without reacquisition on matched videos."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

from comparison_metrics import describe
from glint_geometry import forward


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fault_video(source, target, rig, track, theta, ambiguous=True):
    """Frames 6..55 are dark. Add one fake glint, then one or two valid-looking pairs."""
    capture = cv2.VideoCapture(str(source))
    size = rig['width'], rig['height']
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'FFV1'), 30, size)
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError('Cannot open input/FFV1 output')
    u = np.array([math.cos(theta), math.sin(theta)])
    origin = track['pivot_m'] + track['normal_offset_m'] * np.array([-u[1], u[0]])
    points = []
    for s in (.05, .12):
        x, z = origin + s * u - track['camera_m']
        points.append(forward([x, 0, -z], rig['radius'], rig['lights'], rig['k']))
    for i in range(120):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f'Input ended at frame {i}')
        if 6 <= i < 56:
            frame.fill(30)
            if 32 <= i < 52:
                marks = points[0][:1] if i < 42 else np.concatenate(points if ambiguous else points[:1])
                for x, y in marks:
                    cv2.circle(frame, (round(x * 16), round(y * 16)), 20, (240,) * 3, shift=4)
        writer.write(frame)
    writer.release()
    capture.release()


def run(exe, video, rig, track, encoder, timestamps, timing, destination, recovery, env):
    command = [str(exe), '--input', str(video), '--rig', str(rig), '--output', str(destination),
               '--track-rig', str(track), '--encoder', str(encoder), '--timestamps', str(timestamps),
               '--timing-profile', str(timing)]
    if recovery:
        command.append('--rail-recovery')
    subprocess.run(command, env=env, check=True)
    (destination / 'command.json').write_text(json.dumps(command, indent=2))
    return rows(destination / 'glints.csv'), rows(destination / 'rail_state.csv')


def evaluate(pixels, states, truth, eligible):
    assert len(pixels) == len(states) == len(truth) and all(None not in r for r in pixels + states)
    observed, errors, prediction = [], [], []
    for i, (p, row) in enumerate(zip(pixels, states)):
        assert p['accepted'] == row['observation_accepted']
        if row['observation_accepted'] == '1':
            observed.append(i)
            errors.append(abs(float(row['s_observed_m']) - truth[i]) * 1000)
        if i + 1 < len(truth) and row['prediction_valid'] == '1' and i in eligible and i + 1 in eligible:
            prediction.append(abs(float(row['s_next_m']) - truth[i+1]) * 1000)
    recovered = [i for i, p in enumerate(pixels) if p.get('tracking_source') == 'rail_recovery']
    return dict(frames=len(states), eligible=len(eligible), accepted=len(observed),
                accepted_eligible=sum(i in eligible for i in observed),
                filter_updates=sum(r['observation_used'] == '1' for r in states),
                false_accepts=sum(i not in eligible or float(e) > 1. for i, e in zip(observed, errors)),
                confirmed_frames=recovered,
                ambiguous_frames=[i for i, p in enumerate(pixels) if p.get('recovery_status') == 'ambiguous'],
                raw_mm=describe(errors), next_mm=describe(prediction),
                native_process_ms=describe([float(p['process_ms']) for p in pixels[10:]]),
                scan_ms=describe([float(p['recovery_ms']) for p in pixels if float(p.get('recovery_ms', 0)) > 0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'video', 'truth', 'rig', 'track', 'encoder', 'timestamps', 'timing', 'output'):
        p.add_argument('--' + name, required=True, type=lambda path: Path(path).resolve())
    p.add_argument('--opencv-bin', type=Path)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if args.opencv_bin:
        env['PATH'] = str(args.opencv_bin.resolve()) + os.pathsep + env['PATH']
    theta = -math.pi / 4
    track, rig = [json.loads(path.read_text()) for path in (args.track, args.rig)]
    u = np.array([math.cos(theta), math.sin(theta)])
    truth = (np.loadtxt(args.truth, encoding='utf-8-sig')[:, [2, 4]] - track['pivot_m']) @ u
    assert len(truth) == 120
    broken = out / 'blackout.mkv'
    fault_video(args.video, broken, rig, track, theta)
    reflection = out / 'single_reflection.mkv'
    fault_video(args.video, reflection, rig, track, theta, ambiguous=False)
    bad_rig = out / 'wrong-seed.json'
    rig['seed'] = [[x + 300, y] for x, y in rig['seed']]
    bad_rig.write_text(json.dumps(rig, indent=2))
    stale_encoder = out / 'stale-encoder.csv'
    encoder_rows = rows(args.encoder)
    with stale_encoder.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(encoder_rows[0]))
        writer.writeheader()
        writer.writerows(encoder_rows[12:])
    clean = set(range(120))
    results = {}
    for name, video, rig_path, encoder, eligible in [
        ('clean', args.video, args.rig, args.encoder, clean),
        ('wrong_seed', args.video, bad_rig, args.encoder, clean),
        ('blackout', broken, args.rig, args.encoder, clean - set(range(6, 56))),
        ('single_reflection_control', reflection, args.rig, args.encoder, clean - set(range(6, 56))),
        ('wrong_seed_no_angle', args.video, bad_rig, stale_encoder, clean - set(range(12))),
    ]:
        result = results[name] = {'input_sha256': digest(video)}
        for mode, exe, recovery in [('baseline', args.baseline, False), ('recovery', args.candidate, True)]:
            pixels, states = run(exe, video, rig_path, args.track, encoder, args.timestamps, args.timing,
                                 out / name / mode, recovery, env)
            result[mode] = evaluate(pixels, states, truth, eligible)
            if name == 'wrong_seed_no_angle' and recovery:
                assert all(r['theta_valid'] == '0' and r['observation_accepted'] == '0' for r in states[:12])
                assert all(r['recovery_status'] == 'idle' for r in pixels[:12])
            if name == 'blackout' and recovery:
                assert not any(r['accepted'] == '1' for r in pixels[6:56])
                assert all(r['recovery_status'] == 'ambiguous' for r in pixels[42:52])
                assert states[50]['state'] == 'invalid' and not states[50]['s_next_m']
                recovered = result[mode]['confirmed_frames'][0]
                assert states[recovered]['status'] == 'warming_up' and not states[recovered]['s_next_m']
    summary = dict(baseline_sha256=digest(args.baseline), candidate_sha256=digest(args.candidate),
                   cases=results, qualification='One 45 degree rendered trajectory, exact synthetic calibration, '
                   'faults injected in image domain, fixed pitch, workstation timings, no hardware validation.')
    assert results['clean']['baseline']['raw_mm'] == results['clean']['recovery']['raw_mm']
    assert results['clean']['recovery']['accepted'] == 120 and not results['clean']['recovery']['confirmed_frames']
    assert all(r['recovery']['false_accepts'] == 0 for name, r in results.items() if name != 'single_reflection_control')
    for name, first in [('wrong_seed', 3), ('blackout', 57), ('wrong_seed_no_angle', 13)]:
        assert results[name]['recovery']['confirmed_frames'] == [first], results[name]
        assert results[name]['recovery']['accepted_eligible'] > results[name]['baseline']['accepted_eligible'], results[name]
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
