"""Sparse lighting probes: offline true-contour contrast and known-seed tracker replay.

Truth is used for evaluation and the explicitly declared initial seed only.
These one-frame probes do not measure temporal tracking rate or sensor performance.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg as ff
import numpy as np
from evaluate_sphere_stages import residual_jacobian


def contour_photometry(video, truth, profile):
    reader = ff.read_frames(str(video), pix_fmt='rgb24')
    width, height = next(reader)['size']
    rgb = np.frombuffer(next(reader), dtype=np.uint8).reshape(height, width, 3).astype(float)
    reader.close()
    # Approximate OpenCV RGB-to-gray coefficients; numerical diagnostic only.
    gray = rgb @ np.array([.299, .587, .114])
    a = profile['assumed_intrinsics']
    k = np.array([[a['fx_px'], 0, a['cx_px']], [0, a['fy_px'], a['cy_px']], [0, 0, 1.]])
    c = np.array([truth[f'camera_{axis}_m'] for axis in 'xyz'])
    radius = profile['ball_diameter_m'] / 2
    inv = np.linalg.inv(k)
    q = inv.T @ (np.eye(3) * (c @ c - radius * radius) - np.outer(c, c)) @ inv
    aa, bb = q[:2, :2], q[:2, 2]
    h = -np.linalg.solve(aa, bb)
    size = bb @ np.linalg.solve(aa, bb) - q[2, 2]
    angles = np.arange(128) * 2 * np.pi / 128
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    dist = np.sqrt(size / np.einsum('ni,ij,nj->n', directions, aa, directions))

    def sample(uv):
        x, y = uv.T
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        if np.any(ix < 0) or np.any(iy < 0) or np.any(ix + 1 >= width) or np.any(iy + 1 >= height):
            raise ValueError('True silhouette outside diagnostic sampling domain')
        u, v = x - ix, y - iy
        return (1-v)*((1-u)*gray[iy,ix]+u*gray[iy,ix+1]) + v*((1-u)*gray[iy+1,ix]+u*gray[iy+1,ix+1])

    delta = sample(h + directions*(dist-1.2)[:,None]) - sample(h + directions*(dist+1.2)[:,None])
    return dict(median_abs_contrast=float(np.median(abs(delta))),
        fraction_abs_gt4=float(np.mean(abs(delta)>4)), fraction_abs_gt14=float(np.mean(abs(delta)>14)),
        fraction_bright_gt4=float(np.mean(delta>4)), fraction_dark_gt4=float(np.mean(delta< -4)),
        qualification='128 exact-contour radial samples, inner/outer +/-1.2px, RGB565 preview gray levels'), (c,k,radius)


def main():
    p=argparse.ArgumentParser();p.add_argument('--matrix',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=['legacy','local','consensus'],default=['legacy','local','consensus'])
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    matrix=args.matrix.resolve();manifest=json.loads((matrix/'manifest.json').read_text())
    if json.loads((matrix/'progress.json').read_text())['status']!='finished':raise RuntimeError('Incomplete render')
    records=[];tool=Path(__file__).with_name('blender_replay.py')
    for case in manifest['cases']:
        fixture=matrix/case['fixture'];truth=json.loads((fixture/'truth.json').read_text());assert len(truth)==1
        profile=json.loads((fixture/'profile.json').read_text());record=dict(**case,runs={})
        for mode in args.modes:
            target=out/'runs'/case['case']/f"pose-{case['pose']:03}-{mode}"
            result=subprocess.run([sys.executable,str(tool),'--fixture',str(fixture),'--output',str(target),'--edge-mode',mode],capture_output=True,text=True,errors='replace')
            if result.returncode:raise RuntimeError(result.stdout+result.stderr)
            evaluation=json.loads((target/'evaluation.json').read_text())
            rows=list(csv.DictReader((target/'tracking/sphere_track.csv').open()));assert len(rows)==1
            row=rows[0];c=np.array([truth[0][f'camera_{axis}_m'] for axis in 'xyz'])
            estimated=np.array([float(row[f'camera_{axis}_m']) for axis in 'xyz'])
            data=dict(accepted=row['accepted']=='1',position_error_mm=float(np.linalg.norm(estimated-c)*1000) if row['accepted']=='1' else None,
                executable_sha256=evaluation['executable_sha256'],input_sha256=evaluation['input_sha256'])
            if 'photometry' not in record:
                record['photometry'],_=contour_photometry(target/'input-rgb565.mkv',truth[0],profile)
            if mode=='consensus':
                _,(c,k,r)=contour_photometry(target/'input-rgb565.mkv',truth[0],profile)
                candidates=list(csv.DictReader((target/'tracking/edge_candidates.csv').open()))
                points=np.array([[float(v['x']),float(v['y'])] for v in candidates]).reshape(-1,2)
                residual,_=residual_jacobian(points,c,k,r)
                data['true_contour_candidate_rays_075px']=len({int(v['ray']) for v,e in zip(candidates,residual) if abs(e)<=.75})
                data['association']=next(csv.DictReader((target/'tracking/edge_association.csv').open()))
            record['runs'][mode]=data
        records.append(record)
        (out/'results.json').write_text(json.dumps(dict(synthetic_only=True,polarization_simulated=False,
            qualification='27 single-frame known-seed probes; not temporal tracking; no calibrated sensor/materials or rendering convergence claim',cases=records),indent=2))
        print(case['case'],case['pose'],record['photometry']['fraction_abs_gt4'],flush=True)
    (out/'checks.json').write_text(json.dumps(dict(execution='PASS',probes=len(records),replays=len(records)*len(args.modes)),indent=2))


if __name__=='__main__':main()
