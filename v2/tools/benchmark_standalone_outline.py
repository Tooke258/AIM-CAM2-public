"""Replay complete glint loss and RGB565 green/white switching."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from benchmark_outline_fallback import create, EMPTY, HALF
from comparison_metrics import describe


def rgb565(bgr):
    b5 = bgr[..., 0] >> 3
    g6 = bgr[..., 1] >> 2
    r5 = bgr[..., 2] >> 3
    return np.stack([(b5 << 3) | (b5 >> 2), (g6 << 2) | (g6 >> 4),
                     (r5 << 3) | (r5 >> 2)], axis=-1)


def make_inputs(out, track):
    src = cv2.VideoCapture(str(out / 'input.mkv'))
    enc = cv2.VideoWriter_fourcc(*'FFV1')
    dark, mixed = [cv2.VideoWriter(str(out / f'{name}.mkv'), enc, 30, (800, 600))
                   for name in ('no-led', 'mixed')]
    ambiguous = cv2.VideoWriter(str(out / 'two-spheres.mkv'), enc, 30, (800, 600))
    if not src.isOpened() or not dark.isOpened() or not mixed.isOpened() or not ambiguous.isOpened():
        raise RuntimeError('Cannot open RGB565 test videos')
    rig = json.loads((out / 'rig.json').read_text())
    grid = np.stack(np.meshgrid(np.arange(800), np.arange(600)), axis=-1).reshape(-1, 1, 2).astype(float)
    xy = cv2.undistortPoints(grid, np.asarray(rig['k']), np.asarray(rig['distortion'])).reshape(600, 800, 2)
    rays = np.dstack((xy, np.ones((600, 800))))
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    truth = rows(out / 'truth.csv')
    for i in range(120):
        ok, image = src.read()
        assert ok
        bright = image[..., 1] > 96  # The fixture background and silhouette never reach this level.
        if bright.any():
            mask = cv2.dilate(bright.astype(np.uint8), np.ones((3, 3), np.uint8))
            without_led = cv2.inpaint(image, mask, 2, cv2.INPAINT_TELEA)
        else:
            without_led = image
        dark.write(rgb565(without_led))
        if i < 8:
            theta = float(truth[i]['theta_rad'])
            axis = np.array([np.cos(theta), np.sin(theta)])
            normal = np.array([-axis[1], axis[0]])
            x, z = np.asarray(track['pivot_m']) - track['camera_m'] + track['normal_offset_m']*normal + .085*axis
            c = np.array([x, 0., -z])
            perpendicular = np.sqrt(np.maximum(0, c @ c - (rays @ c)**2))
            blend = np.clip((rig['radius'] - perpendicular)*4500+.5, 0, 1)[..., None]
            ambiguous.write(rgb565(np.rint(without_led*(1-blend)+85*blend).astype(np.uint8)))
        else:
            ambiguous.write(rgb565(without_led))
        # Preserve white specular points outside the green interval as a color-control input.
        if 28 <= i < 76:
            image[bright, 0] = 30
            image[bright, 2] = 38
        mixed.write(rgb565(image))
    dark.release()
    mixed.release()
    ambiguous.release()
    src.release()


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exe', 'track', 'output'):
        parser.add_argument('--'+name, required=True, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    track = json.loads(args.track.read_text())
    truth = create(out, track)
    make_inputs(out, track)
    results = {}
    for name, video, color, mode in [
        ('no_led_continuation', 'no-led', 'green', '--outline-fallback'),
        ('no_led_standalone', 'no-led', 'green', '--outline-standalone'),
        ('ambiguous_cold_start', 'two-spheres', 'green', '--outline-standalone'),
        ('mixed_gray', 'mixed', 'gray', None),
        ('mixed_green', 'mixed', 'green', None),
        ('mixed_green_standalone', 'mixed', 'green', '--outline-standalone'),
    ]:
        dest = out / name
        cmd = [str(args.exe), '--input', str(out / f'{video}.mkv'), '--rig', str(out / 'rig.json'),
               '--track-rig', str(args.track), '--timestamps', str(out / 'timestamps.csv'),
               '--timing-profile', str(out / 'timing.json'), '--encoder', str(out / 'encoder.csv'),
               '--output', str(dest), '--rail-recovery', '--glint-color', color]
        if mode:
            cmd.append(mode)
        subprocess.run(cmd, check=True)
        (dest / 'command.json').write_text(json.dumps(cmd, indent=2))
        state = rows(dest / 'rail_state.csv')
        pixels = rows(dest / 'glints.csv')
        assert len(state) == len(truth) == len(pixels) and all(None not in row for row in state + pixels)
        outline = [i for i, r in enumerate(state) if r['observation_source']=='outline' and r['observation_used']=='1']
        glint = [i for i, r in enumerate(state) if r['observation_source']=='glint' and r['observation_used']=='1']
        assert not (set(outline + glint) & (EMPTY | HALF)), name
        if name == 'ambiguous_cold_start':
            assert all(r['state']=='invalid' and r['outline_status']=='no_unique_outline' for r in state[:8])
            assert outline[0] == 10
        next_errors = [abs(float(r['s_next_m'])-truth[i+1])*1000 for i, r in enumerate(state[:-1]) if r['prediction_valid']=='1']
        results[name] = dict(outline_updates=len(outline), glint_updates=len(glint),
                             first_outline=outline[0] if outline else None,
                             outline_after_green=sum(i >= 76 for i in outline),
                             outline_before_green=sum(i < 28 for i in outline),
                             glint_in_green=sum(28 <= i < 76 for i in glint),
                             glint_outside_green=sum(not 28 <= i < 76 for i in glint),
                             valid_states=sum(r['state']=='valid' for r in state),
                             predictions=len(next_errors), next_mm=describe(next_errors),
                             outline_mm=describe([abs(float(state[i]['s_observed_m'])-truth[i])*1000 for i in outline]),
                             outline_ms=describe([float(r['outline_ms']) for r in state if float(r['outline_ms'])>0]),
                             native_ms=describe([float(p['process_ms']) for p in pixels]))
    assert results['no_led_continuation']['valid_states'] == 0
    n = results['no_led_standalone']
    assert n['glint_updates'] == 0 and n['first_outline'] == 2 and n['outline_updates'] >= 100
    assert n['predictions'] >= 90 and n['outline_mm']['max'] < 1
    assert results['mixed_gray']['glint_outside_green'] >= 40
    assert results['mixed_green']['glint_in_green'] >= 32 and results['mixed_green']['glint_outside_green'] == 0
    h = results['mixed_green_standalone']
    assert h['glint_in_green'] >= 32 and h['glint_outside_green'] == 0
    assert h['outline_before_green'] >= 20 and h['outline_after_green'] >= 35
    (out / 'summary.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
