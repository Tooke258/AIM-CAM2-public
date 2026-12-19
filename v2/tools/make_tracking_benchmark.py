"""Deterministic image-only stress fixtures with independent analytic motion truth."""
import argparse
import csv
import json
import math
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np


def trajectory(name, t):
    if name == 'fast_start':
        w, phase = 4., -.3
        return (400 + 220 * math.sin(w*t+phase), 300 + 90 * math.sin(1.2*t),
                220*w*math.cos(w*t+phase), 108*math.cos(1.2*t),
                -220*w*w*math.sin(w*t+phase), -129.6*math.sin(1.2*t))
    if name == 'reversal':
        # Continuous position, abrupt velocity reversal at t=2; derivatives at the event are undefined.
        x = 200 + 140*t if t < 2 else 480 - 140*(t-2)
        return x, 300 + 30*math.sin(t), 140 if t < 2 else -140, 30*math.cos(t), 0, -30*math.sin(t)
    return (400 + 160*math.sin(.9*t+.1), 300 + 90*math.sin(1.1*t+.3),
            144*math.cos(.9*t+.1), 99*math.cos(1.1*t+.3),
            -129.6*math.sin(.9*t+.1), -108.9*math.sin(1.1*t+.3))


def disk(image, x, y, radius, intensity, arc=360, direction=0):
    left, top = max(0, int(x-radius-3)), max(0, int(y-radius-3))
    right, bottom = min(800, int(x+radius+4)), min(600, int(y+radius+4))
    yy, xx = np.mgrid[top:bottom, left:right]
    coverage = np.zeros(xx.shape, np.float32)
    for sy in [-.375, -.125, .125, .375]:
        for sx in [-.375, -.125, .125, .375]:
            dx, dy = xx+sx-x, yy+sy-y
            mask = dx*dx + dy*dy <= radius*radius
            if arc < 360:
                mask &= dx*math.cos(direction)+dy*math.sin(direction) >= radius*math.cos(math.radians(arc/2))
            coverage += mask/16
    patch = image[top:bottom, left:right]
    texture = intensity + .04*max(0, intensity-24)*np.sin((xx-x)*.25)*np.cos((yy-y)*.2)
    patch[:] = patch*(1-coverage) + texture*coverage


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    yy, xx = np.mgrid[:600, :800]
    background = (24 + .5*np.sin(xx*.07)*np.cos(yy*.09)).astype(np.float32)
    for name in ['smooth', 'fast_start', 'reversal', 'motion_blur', 'low_contrast', 'clutter', 'arcs_and_loss', 'noisy_occlusion']:
        video, truth = output/f'{name}.mp4', output/f'{name}.csv'
        writer = ff.write_frames(str(video), (800,600), fps=30, codec='libx264', quality=9,
                                 macro_block_size=1, pix_fmt_out='yuv420p')
        writer.send(None)
        rng = np.random.default_rng(712024)
        with truth.open('w', newline='') as f:
            csvout = csv.writer(f)
            csvout.writerow(['frame','time_s','x','y','vx','vy','ax','ay','radius','arc_degrees',
                             'visible','derivative_valid','next_x','next_y','exposure_s'])
            for i in range(150):
                t = i/30
                state = trajectory(name, t)
                x, y, vx, vy, ax, ay = state
                radius = 28 + .4*math.sin(.4*t)
                arc = 360
                if name == 'arcs_and_loss':
                    arc = 360 if i<35 or i>=125 else 120 if i<55 else 60 if i<75 else 45 if i<95 else 30 if i<110 else 0
                if name == 'noisy_occlusion' and 60<=i<85:
                    arc=0
                intensity = 210
                if name == 'low_contrast':
                    intensity = 24 + max(24, 186-162*math.exp(-((t-2.8)/.75)**2))
                exposure = .02 if name == 'motion_blur' and i>=35 else 0
                images = []
                for offset in np.linspace(-exposure/2, exposure/2, 7) if exposure else [0]:
                    image = background.copy()
                    if name == 'clutter':
                        # Similar stationary disks and bright straight edges, away from the initial target.
                        disk(image, 170, 160, 28, 205)
                        disk(image, 650, 440, 22, 215)
                        image[180:183, 100:720] = 100
                        image[420:423, 100:720] = 100
                        image[200:400, 120:123] = 100
                    if arc:
                        xt, yt = trajectory(name, t+float(offset))[:2]
                        disk(image, xt, yt, radius, intensity, arc, .8*t)
                    images.append(image)
                gray = np.clip(np.mean(images, axis=0), 0, 255).astype(np.uint8)
                if name == 'noisy_occlusion':
                    gray = np.clip(gray.astype(np.float32)+rng.normal(0,4,gray.shape),0,255).astype(np.uint8)
                # Model RGB565 channel quantization before encoding, without claiming a sensor noise model.
                rgb = np.stack([(gray>>3)*8, (gray>>2)*4, (gray>>3)*8], axis=2)
                writer.send(rgb.tobytes())
                nx, ny = trajectory(name, t+1/30)[:2]
                derivative_valid = not (name == 'reversal' and abs(t-2)<1e-9)
                csvout.writerow([i,t,x,y,vx,vy,ax,ay,radius,arc,int(arc>0),int(derivative_valid),nx,ny,exposure])
        writer.close()
        cases.append(dict(name=name, video=video.name, truth=truth.name))
        print(f'generated {name}: 150 frames', flush=True)
    manifest = dict(format_version=1, synthetic_only=True, fps=30, width=800, height=600,
                    scope='2D image tracking stress; no lens/rolling-shutter/real-sensor accuracy claim', cases=cases)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    generate(parser.parse_args().output.resolve())
