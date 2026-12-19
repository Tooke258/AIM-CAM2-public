"""Measure the current silhouette objective as physical sphere radius shrinks."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comparison_metrics import describe

RADII_MM = (10, 8, 6, 5, 4, 3, 2, 1.5, 1, .75, .5)
CONTRAST = (60, 24, 12)
K = np.array([[866.0254, 0, 399.5], [0, 866.0254, 299.5], [0, 0, 1.]])
DIST = np.array([-.13, .035, .001, -.001, 0.])
FRAMES = 72


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def fixture(track, out):
    t = np.arange(FRAMES) / 30
    theta = np.round((-.48 + .22*np.sin(2*np.pi*.53*t))*4000/(2*np.pi))*2*np.pi/4000
    s = .065*np.sin(2*np.pi*.43*t + .47)
    u = np.column_stack((np.cos(theta), np.sin(theta)))
    n = np.column_stack((-u[:, 1], u[:, 0]))
    xz = np.asarray(track['pivot_m']) - track['camera_m'] + track['normal_offset_m']*n + s[:, None]*u
    center = np.column_stack((xz[:, 0], np.zeros(len(t)), -xz[:, 1]))
    image_center = cv2.projectPoints(center, np.zeros(3), np.zeros(3), K, DIST)[0].reshape(-1, 2)
    with (out / 'truth.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 's_m', 'theta_rad'])
        w.writerows(zip(range(FRAMES), s, theta))
    # Supersample each pixel in a fixed crop about the true projected center.
    # Rendering uses independent pixel ray/sphere intersection, not outline code.
    data = []
    ox, oy = np.meshgrid(np.arange(-1, 2)/3, np.arange(-1, 2)/3)
    for c, (x, y) in zip(center, image_center):
        x0, y0 = int(x)-49, int(y)-49
        xx, yy = np.meshgrid(np.arange(x0, x0+99), np.arange(y0, y0+99))
        uv = np.stack((xx[...,None]+ox.ravel(), yy[...,None]+oy.ravel()), axis=-1)
        xy = cv2.undistortPoints(uv.reshape(-1,1,2), K, DIST).reshape(99,99,9,2)
        ray = np.concatenate((xy, np.ones((99,99,9,1))), axis=-1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        perpendicular_sq = np.maximum(0, c@c - (ray@c)**2)
        data.append((slice(y0,y0+99), slice(x0,x0+99), perpendicular_sq))
    return data


def render(out, radius, contrast, data):
    fourcc = cv2.VideoWriter_fourcc(*'FFV1')
    writer = cv2.VideoWriter(str(out), fourcc, 30, (800,600))
    if not writer.isOpened():
        raise RuntimeError('Could not open FFV1 writer')
    rng = np.random.default_rng(258)
    background = np.broadcast_to(np.linspace(28,37,800,dtype=np.float32),(600,800)).copy()
    background[253:255] += 22
    background[344:346] += 22
    for y, x, distance in data:
        image = background.copy()
        alpha = (distance < radius*radius).mean(axis=-1).astype(np.float32)
        image[y,x] += contrast * cv2.GaussianBlur(alpha,(5,5),.65)
        image += rng.standard_normal(image.shape,dtype=np.float32)*1.5
        image = np.clip(np.rint(image),0,255).astype(np.uint8)
        rb, g = image>>3, image>>2
        writer.write(np.stack(((rb<<3)|(rb>>2),(g<<2)|(g>>4),(rb<<3)|(rb>>2)),axis=-1))
    writer.release()


def summarize(frames, samples):
    diameters = np.array([float(r['diameter_px']) for r in frames])
    result = {'projected_diameter_px': dict(min=float(min(diameters)),median=float(np.median(diameters)),max=float(max(diameters)))}
    for mode in ('global', 'local'):
        errors = [abs(float(r[f'{mode}_s_m'])-float(r['truth_s_m']))*1000
                  for r in frames if r[f'{mode}_status']=='accepted']
        result[mode] = dict(status=dict(Counter(r[f'{mode}_status'] for r in frames)),
                            accepted=len(errors), error_mm=describe(errors))
    result['global']['ms'] = describe([float(r['global_ms']) for r in frames])
    by_frame = defaultdict(list)
    for r in samples:
        by_frame[int(r['frame'])].append(r)
    grid = np.linspace(-2.5,2.5,101)
    curves, peaks, peaks_valid, widths, zero_score, peak_offsets = [], [], [], [], [], []
    for samples in by_frame.values():
        x = np.array([float(r['offset_mm']) for r in samples])
        y = np.array([float(r['score']) for r in samples])
        best = np.argmax(y)
        peaks.append(y[best])
        peak_offsets.append(abs(x[best]))
        zero_score.append(np.interp(0,x,y))
        curves.append(np.interp(grid,x,y,left=np.nan,right=np.nan))
        valid_scores = [float(r['score']) for r in samples if r['perimeter_valid']=='1']
        if valid_scores:
            peaks_valid.append(max(valid_scores))
        if y[best] > 0:
            # Half-height of the contiguous raw score lobe around its maximum.
            left = right = best
            while left>0 and y[left-1] >= .5*y[best]:
                left-=1
            while right+1<len(y) and y[right+1] >= .5*y[best]:
                right+=1
            if left>0 and right+1<len(y):
                l = np.interp(.5*y[best],y[left-1:left+1],x[left-1:left+1])
                r = np.interp(.5*y[best],y[right:right+2][::-1],x[right:right+2][::-1])
                widths.append(r-l)
    median = lambda seq: float(np.median(seq)) if len(seq) else None
    result['objective'] = dict(frames_scored=len(by_frame), frames_with_perimeter=len(peaks_valid),
        median_peak_score=median(peaks), median_valid_peak_score=median(peaks_valid), median_truth_score=median(zero_score),
        frames_passing_raw_perimeter_and_score=sum(score>=.43 for score in peaks_valid),
        median_peak_absolute_offset_mm=median(peak_offsets), median_fwhm_mm=median(widths))
    if not curves:
        return result, grid, np.full(len(grid),np.nan)
    values = np.asarray(curves)
    aggregate = np.array([median(col[np.isfinite(col)]) for col in values.T],dtype=float)
    return result, grid, aggregate


def plot(out, results, curves):
    fig, axes = plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    for contrast in CONTRAST:
        items = [r for r in results if r['contrast']==contrast][::-1]
        x = [r['projected_diameter_px']['median'] for r in items]
        axes[0].plot(x, [r['global']['accepted']/FRAMES*100 for r in items],'.-',label=f'Contrast {contrast}')
        axes[1].plot(x, [r['global']['error_mm']['p95'] if r['global']['error_mm'] else np.nan for r in items],'.-')
    for radius in (10,4,2,1.5,1,.5):
        x,y = curves[(radius,24)]
        if np.isfinite(y).any():
            axes[2].plot(x,y,label=f'R={radius:g} mm')
    axes[0].set(ylabel='Global acceptance (%)',xlabel='Median projected diameter (px)')
    axes[0].legend()
    axes[1].set(ylabel='Absolute position error P95 (mm)',xlabel='Median projected diameter (px)')
    axes[2].set(xlabel='Along-rail offset from truth (mm)',ylabel='Median raw score, contrast 24')
    axes[2].axhline(.43,ls='--',color='gray',linewidth=1)
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(out/'radius-limit.png',dpi=150)
    plt.close(fig)


def replay_tracker(exe, track, out):
    fixture_rows = rows(out/'truth.csv')
    timestamps, encoder, timing = [out/name for name in ('timestamps.csv','encoder.csv','timing.json')]
    ticks = [100000+i*3000 for i in range(FRAMES)]
    for path, header, data in [
        (timestamps,['frame_index','frame_id','timestamp_ticks'],[(i,i,t) for i,t in enumerate(ticks)]),
        (encoder,['timestamp_ticks','count','homed','direction_valid'],
         [(t,round(float(r['theta_rad'])*4000/(2*np.pi)),1,1) for t,r in zip(ticks,fixture_rows)]),
    ]:
        with path.open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)
    timing.write_text(json.dumps(dict(format_version=1,profile_id='radius-limit',tick_hz=90000,
        nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))
    results = []
    truth = [float(r['s_m']) for r in fixture_rows]
    for radius in (10,3,2,1.5,1):
        case = out/f'r{radius:g}-c24'
        rig = case/'rig.json'
        rig.write_text(json.dumps(dict(width=800,height=600,k=K.tolist(),distortion=DIST.tolist(),
            radius=radius/1000,seed=[[399.5,315],[399.5,285]],lights=[[0,.25,0],[0,-.25,0]])))
        dest = case/'tracker'
        subprocess.run([str(exe),'--input',str(case/'input.mkv'),'--rig',str(rig),'--output',str(dest),
            '--timestamps',str(timestamps),'--timing-profile',str(timing),'--track-rig',str(track),
            '--encoder',str(encoder),'--outline-standalone','--glint-color','green'],check=True)
        trace = rows(dest/'rail_state.csv')
        assert len(trace)==FRAMES
        accepted = [i for i,r in enumerate(trace) if r['observation_source']=='outline' and r['observation_used']=='1']
        assert all(r['observation_source']!='glint' for r in trace)
        results.append(dict(radius_mm=radius,contrast=24,outline_updates=len(accepted),
            valid_states=sum(r['state']=='valid' for r in trace),
            first_outline=accepted[0] if accepted else None,
            outline_error_mm=describe([abs(float(trace[i]['s_observed_m'])-truth[i])*1000 for i in accepted])))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('probe','track','output'):
        p.add_argument('--'+name, type=lambda v:Path(v).resolve(), required=True)
    p.add_argument('--tracker', type=lambda v:Path(v).resolve(), help='Also verify selected radii end to end')
    p.add_argument('--reuse-inputs', action='store_true', help='Reuse videos already generated in the output directory')
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    data = None if a.reuse_inputs else fixture(json.loads(a.track.read_text()),a.output)
    results, curves = [], {}
    for radius in RADII_MM:
        for contrast in CONTRAST:
            case = a.output / f'r{radius:g}-c{contrast}'
            case.mkdir(exist_ok=True)
            video = case/'input.mkv'
            if data is not None:
                render(video,radius/1000,contrast,data)
            subprocess.run([str(a.probe),str(video),str(a.track),str(a.output/'truth.csv'),str(radius/1000),
                            str(contrast),str(case/'frames.csv'),str(case/'curve.csv')],check=True)
            frames = rows(case/'frames.csv')
            assert len(frames)==FRAMES
            result, x, y = summarize(frames,rows(case/'curve.csv'))
            result.update(radius_mm=radius,contrast=contrast)
            results.append(result)
            curves[radius,contrast] = x,y
            print(f'R={radius:g} mm C={contrast}: global={result["global"]["accepted"]}/{FRAMES}, '
                  f'local={result["local"]["accepted"]}/{FRAMES}',flush=True)
    with a.probe.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    (a.output/'summary.json').write_text(json.dumps(dict(frames_per_case=FRAMES,probe_sha256=digest,
        qualification='Synthetic no-glint sphere; fixed ball-center trajectory across radii; exact radius and geometry; '
                      'three contrast levels, paired RGB565/noise/PSF, no physical trough-contact changes.',
        cases=results,native_cases=replay_tracker(a.tracker,a.track,a.output) if a.tracker else []),indent=2)+'\n')
    plot(a.output,results,curves)


if __name__ == '__main__':
    main()
