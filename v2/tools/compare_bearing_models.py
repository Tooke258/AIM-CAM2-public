"""Frozen-pixel ray-model sensitivity; differences are not measured errors."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pixel_bearing import PixelBearing


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def separation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def statistics(values):
    a = np.asarray(values, float)
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), mean=float(a.mean()), p50=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()))


def models(assumed, candidate):
    if candidate.get('candidate_only') is not True:
        raise ValueError('Expected explicitly provisional candidate')
    if assumed['camera']['image_size'] != candidate['camera']['image_size']:
        raise ValueError('Image modes differ')
    k_only = deepcopy(candidate)
    k_only['camera']['distortion'] = [0.] * 5
    return {name: PixelBearing(config) for name, config in
            [('assumed', assumed), ('candidate_k_only', k_only), ('candidate', candidate)]}


def compare(rows, solvers):
    output = []
    for row in rows:
        # Preserve every original pixel and timestamp, including null centers.
        result = {key: deepcopy(row.get(key)) for key in
                  ['frame', 'time_s', 'pts', 'time_base', 'center', 'reason']}
        result.update(measurement_valid=False, angle_calibrated_valid=False)
        estimates = {name: solver.estimate(row.get('center')) for name, solver in solvers.items()}
        result['models'] = estimates
        result['ray_separation_deg'] = None
        if all(e['estimate_available'] for e in estimates.values()):
            result['ray_separation_deg'] = {
                'assumed_to_candidate': separation(estimates['assumed']['ray_camera'], estimates['candidate']['ray_camera']),
                'assumed_to_candidate_k_only': separation(estimates['assumed']['ray_camera'], estimates['candidate_k_only']['ray_camera']),
                'candidate_k_only_to_candidate': separation(estimates['candidate_k_only']['ray_camera'], estimates['candidate']['ray_camera'])}
        output.append(result)
    return output


def sample_grid(solvers, size):
    w, h = size
    xs, ys = np.linspace(0, w - 1, 65), np.linspace(0, h - 1, 37)
    delta = np.zeros((len(ys), len(xs)))
    sensitivity = np.zeros_like(delta)
    closure = []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ray = solvers['candidate'].camera.ray([x, y])
            delta[iy, ix] = separation(solvers['assumed'].camera.ray([x, y]), ray)
            # One-sided inward one-pixel perturbations at the outer border.
            dx, dy = (1 if x < w - 2 else -1), (1 if y < h - 2 else -1)
            sensitivity[iy, ix] = max(separation(ray, solvers['candidate'].camera.ray([x + dx, y])),
                                      separation(ray, solvers['candidate'].camera.ray([x, y + dy])))
            closure.append(float(np.linalg.norm(solvers['candidate'].camera.project(ray) - [x, y])))
    return xs, ys, delta, sensitivity, statistics(closure)


def plot(output, rows, size, grid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xs, ys, delta, sensitivity, _ = grid
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    extent = [xs[0], xs[-1], ys[-1], ys[0]]
    for ax, data, title, label in [
        (axes[0, 0], delta, 'Ray separation: assumed vs Brown4 candidate', 'degrees; model difference'),
        (axes[0, 1], sensitivity, 'Candidate: max x/y one-pixel perturbation', 'degrees per one-pixel step')]:
        im = ax.imshow(data, extent=extent, aspect='equal', cmap='viridis')
        fig.colorbar(im, ax=ax, label=label)
        ax.set(title=title, xlabel='Raw full-frame x (px)', ylabel='Raw full-frame y (px)')
        points = np.asarray([r['center'] for r in rows if r['ray_separation_deg'] is not None])
        if len(points):
            ax.plot(points[:, 0], points[:, 1], 'r.', ms=1, alpha=.4)
    times = [r['time_s'] for r in rows]
    for name, label in [('assumed', 'Old HFOV assumption'), ('candidate_k_only', 'Candidate K, zero D'),
                        ('candidate', 'Candidate K + D')]:
        values = [r['models'][name]['alpha_x_deg'] if r['ray_separation_deg'] is not None else np.nan for r in rows]
        axes[1, 0].plot(times, values, lw=1, label=label)
    axes[1, 0].set(title='Same frozen centers; gaps preserved', xlabel='Source PTS time (s)', ylabel='Signed horizontal angle (deg)')
    axes[1, 0].legend(fontsize=8)
    values = [r['ray_separation_deg']['assumed_to_candidate'] if r['ray_separation_deg'] is not None else np.nan for r in rows]
    axes[1, 1].plot(times, values, lw=1)
    axes[1, 1].set(title='3D ray separation on observed pixels', xlabel='Source PTS time (s)', ylabel='Model difference (deg)')
    fig.suptitle('Offline sensitivity only: no angle truth, no metric position, old-clip optics match unverified')
    fig.savefig(output / 'bearing-comparison.png', dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['baseline-dir', 'video', 'assumed-config', 'candidate-config', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    summary_path, rows_path = a.baseline_dir / 'summary.json', a.baseline_dir / 'observations.json'
    baseline = json.loads(summary_path.read_text())
    if sha256(a.video) != baseline['source_sha256']:
        raise ValueError('Video differs from frozen tracking source')
    configs = [json.loads(path.read_text()) for path in [a.assumed_config, a.candidate_config]]
    solvers = models(*configs)
    cap = cv2.VideoCapture(str(a.video))
    try:
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    finally:
        cap.release()
    for solver in solvers.values():
        solver.camera.validate_frame_size(size)
    raw = json.loads(rows_path.read_text())
    if len(raw) != baseline['frames'] or sum(r.get('center') is not None for r in raw) != baseline['candidate_frames']:
        raise ValueError('Frozen observation counts disagree')
    rows = compare(raw, solvers)
    for old, new in zip(raw, rows):
        if any(old.get(k) != new[k] for k in ['frame', 'time_s', 'pts', 'time_base', 'center', 'reason']):
            raise ValueError('Pixel or timestamp was changed')
    grid = sample_grid(solvers, size)
    available = [r for r in rows if r['ray_separation_deg'] is not None]
    pairs = ['assumed_to_candidate', 'assumed_to_candidate_k_only', 'candidate_k_only_to_candidate']
    angle_deltas = {key: statistics([abs(r['models']['candidate'][key] - r['models']['assumed'][key]) for r in available])
                    for key in ['alpha_x_deg', 'beta_y_deg', 'alpha_offaxis_deg']}
    observed_step = []
    for row in available:
        x, y = row['center']; ray = row['models']['candidate']['ray_camera']
        observed_step.append(max(separation(ray, solvers['candidate'].camera.ray([x + (1 if x < size[0]-2 else -1), y])),
                                 separation(ray, solvers['candidate'].camera.ray([x, y + (1 if y < size[1]-2 else -1)]))))
    report = dict(frames=len(rows), available_frames=len(available), missing_frames=len(rows)-len(available),
        centers_and_timestamps_preserved=True, candidate_only=True, angle_calibrated_valid=False,
        metric_valid=False, old_clip_optics_match_verified=False, source_exposure_timestamps_available=False,
        interpretation='Model sensitivity, not measured error or accuracy improvement; pairwise differences are not additive.',
        angle_definitions=dict(alpha_x_deg='atan2(ray_x,ray_z), signed right positive',
            beta_y_deg='atan2(ray_y,ray_z), signed down positive',
            alpha_offaxis_deg='atan2(norm(ray_xy),ray_z), unsigned angle to optical axis'),
        frame_ray_separation_deg={key: statistics([r['ray_separation_deg'][key] for r in available]) for key in pairs},
        frame_absolute_angle_delta_deg=angle_deltas,
        observed_max_axis_one_pixel_step_deg=statistics(observed_step),
        observed_pixel_bounds=([np.min([r['center'] for r in available], axis=0).tolist(), np.max([r['center'] for r in available], axis=0).tolist()] if available else None),
        grid=dict(shape=[len(grid[1]), len(grid[0])], ray_separation_deg=statistics(grid[2].ravel()),
                  max_axis_one_pixel_step_deg=statistics(grid[3].ravel()), numerical_roundtrip_px=grid[4],
                  physical_accuracy_evidence=False),
        sources={str(path): sha256(path) for path in [a.video, summary_path, rows_path, a.assumed_config, a.candidate_config]})
    a.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('summary.json', report), ('bearings.json', rows)]:
        (a.output / name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    with (a.output / 'bearings.csv').open('w', newline='', encoding='utf-8') as f:
        keys = ['frame', 'time_s', 'pts', 'time_base_num', 'time_base_den', 'x_px', 'y_px',
                'estimate_available', 'candidate_only', 'angle_calibrated_valid', 'metric_valid',
                'assumed_alpha_x_deg', 'candidate_k_only_alpha_x_deg',
                'candidate_alpha_x_deg', 'candidate_beta_y_deg', 'candidate_alpha_offaxis_deg', 'ray_separation_deg']
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        for row in rows:
            center = row['center']
            writer.writerow(dict(frame=row['frame'], time_s=row['time_s'], pts=row['pts'],
                time_base_num=row['time_base'][0], time_base_den=row['time_base'][1],
                estimate_available=row['models']['candidate']['estimate_available'],
                candidate_only=True, angle_calibrated_valid=False, metric_valid=False,
                x_px=None if center is None else center[0],
                y_px=None if center is None else center[1],
                **{name+'_alpha_x_deg': row['models'][name]['alpha_x_deg'] for name in solvers},
                candidate_beta_y_deg=row['models']['candidate']['beta_y_deg'],
                candidate_alpha_offaxis_deg=row['models']['candidate']['alpha_offaxis_deg'],
                ray_separation_deg=None if row['ray_separation_deg'] is None else row['ray_separation_deg']['assumed_to_candidate']))
    plot(a.output, rows, size, grid)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
