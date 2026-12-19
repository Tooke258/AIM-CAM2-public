"""Exercise native dual-glint/outline switching with independently ray-cast silhouettes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from comparison_metrics import describe
from glint_geometry import forward

SHORT = set(range(24, 28))
EMPTY = set(range(42, 46))
HALF = set(range(60, 64))
LONG = set(range(78, 90))


def csv_write(path, header, data):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


def create(out, config):
    w, h = 800, 600
    k = np.array([[866.0254, 0, 399.5], [0, 866.0254, 299.5], [0, 0, 1.]])
    distortion = np.array([-.13, .035, .001, -.001, 0.])
    radius = .01
    lights = np.array([[0., .25, 0.], [0., -.25, 0.]])
    yy, xx = np.indices((h, w))
    rays = cv2.undistortPoints(np.stack((xx, yy), axis=-1).reshape(-1, 1, 2).astype(float), k, distortion).reshape(h, w, 2)
    rays = np.dstack((rays, np.ones((h, w))))
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)

    def glints(c):
        ideal = forward(c, radius, lights, k)
        xy = (ideal - k[:2, 2]) / np.diag(k)[:2]
        return cv2.projectPoints(np.column_stack((xy, np.ones(2))), np.zeros(3), np.zeros(3),
                                 k, distortion)[0].reshape(2, 2)

    times = np.arange(120) / 30
    theta = -.35 + .20 * np.sin(2 * np.pi * .5 * times)
    counts = np.round(theta * 4000 / (2 * np.pi)).astype(int)
    theta = counts * (2 * np.pi / 4000)
    truth = .035 * np.sin(2 * np.pi * .35 * times + .3)
    u = np.column_stack((np.cos(theta), np.sin(theta)))
    n = np.column_stack((-u[:, 1], u[:, 0]))
    centers = np.asarray(config['pivot_m']) - config['camera_m'] + config['normal_offset_m'] * n + truth[:, None] * u
    centers = np.column_stack((centers[:, 0], np.zeros(len(times)), -centers[:, 1]))
    rig = dict(width=w, height=h, k=k.tolist(), radius=radius, lights=lights.tolist(),
               distortion=distortion.tolist(), seed=glints(centers[0]).tolist())
    (out / 'rig.json').write_text(json.dumps(rig))
    (out / 'timing.json').write_text(json.dumps(dict(format_version=1, profile_id='outline-dynamic-synthetic',
        tick_hz=90000, nominal_fps=30, event='vsync_rising', exposure_mapping_status='unknown', synthetic_only=1)))
    ticks = np.arange(len(times)) * 3000 + 100000
    csv_write(out / 'timestamps.csv', ['frame_index', 'frame_id', 'timestamp_ticks'], zip(range(len(times)), range(len(times)), ticks))
    csv_write(out / 'encoder.csv', ['timestamp_ticks', 'count', 'homed', 'direction_valid'],
              zip(ticks, counts, np.ones(len(times), int), np.ones(len(times), int)))
    csv_write(out / 'truth.csv', ['frame', 's_m', 'theta_rad'], zip(range(len(times)), truth, theta))

    rng = np.random.default_rng(258)
    writer = cv2.VideoWriter(str(out / 'input.mkv'), cv2.VideoWriter_fourcc(*'FFV1'), 30, (w, h))
    if not writer.isOpened():
        raise RuntimeError('Cannot open lossless writer')
    for i, c in enumerate(centers):
        # Draw the sphere by ray/sphere intersection, independently of the C++ tangent contour.
        image = np.full((h, w), 24., dtype=np.float32)
        image[253:255] = 88
        image[344:346] = 88
        if i in EMPTY:
            image[277:279] = 91
            image[321:323] = 91
        else:
            along = rays @ c
            distance = np.sqrt(np.maximum(0, c @ c - along**2))
            alpha = np.clip((radius - distance) * 4500 + .5, 0, 1)
            if i in HALF:
                alpha[300:] = 0
            image += alpha * (58 + .025 * (yy - 300))
        if i not in SHORT | EMPTY | HALF | LONG:
            for x, y in glints(c):
                bx, by = int(x), int(y)
                region = np.s_[by-4:by+5, bx-4:bx+5]
                image[region] += 210 * np.exp(-((xx[region]-x)**2 + (yy[region]-y)**2) / (2*1.05**2))
        image = np.clip(image + rng.normal(0, 1.4, image.shape), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    writer.release()
    return truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exe', 'track', 'output'):
        parser.add_argument('--'+name, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output
    truth = create(out, json.loads(args.track.read_text()))
    results = {}
    traces = {}
    for mode in ('glint', 'fallback'):
        cmd = [str(args.exe), '--input', str(out / 'input.mkv'), '--rig', str(out / 'rig.json'),
               '--track-rig', str(args.track), '--timestamps', str(out / 'timestamps.csv'),
               '--timing-profile', str(out / 'timing.json'), '--encoder', str(out / 'encoder.csv'),
               '--output', str(out / mode), '--rail-recovery']
        if mode == 'fallback':
            cmd.append('--outline-fallback')
        subprocess.run(cmd, check=True)
        with (out / mode / 'rail_state.csv').open(newline='') as f:
            trace = traces[mode] = list(csv.DictReader(f))
        assert len(trace) == len(truth) and all(None not in r for r in trace)
        used = {i for i, r in enumerate(trace) if r['observation_used'] == '1'}
        edges = {i for i in used if trace[i]['observation_source'] == 'outline'}
        assert not used & (EMPTY | HALF)
        prediction = [abs(float(r['s_next_m']) - truth[i+1]) * 1000 for i, r in enumerate(trace[:-1])
                      if r['prediction_valid'] == '1' and i in SHORT]
        results[mode] = dict(glint_updates=len(used - edges), outline_updates=len(edges), outline_frames=sorted(edges),
                             short_updates=len(used & SHORT), invalid_frames=sum(r['state']=='invalid' for r in trace),
                             outline_error_mm=describe([abs(float(trace[i]['s_observed_m'])-truth[i])*1000 for i in edges]),
                             next_error_short_mm=describe(prediction),
                             outline_ms=describe([float(r['outline_ms']) for r in trace if float(r['outline_ms'])>0]))
    a, b = traces['glint'], traces['fallback']
    assert results['glint']['short_updates'] == 0 and results['fallback']['short_updates'] >= 3
    assert all(b[i]['observation_source'] != 'outline' and not b[i]['s_next_m'] and b[i]['state']=='invalid'
               for i in range(84, 90))
    assert any(b[i]['observation_used']=='1' for i in range(90, 93))
    assert all(x['observation_source'] == y['observation_source'] and x['s_m'] == y['s_m'] for x, y in zip(a[:24], b[:24]))
    assert results['fallback']['outline_error_mm']['max'] < 1.
    (out / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
