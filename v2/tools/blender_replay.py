"""Convert Blender preview frames, replay native CUDA tracker and evaluate against independent scene truth."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
import numpy as np
from evaluate_sphere_stages import evaluate,projection


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--edge-polarity',choices=['auto','bright','dark'],default='auto')
    p.add_argument('--edge-mode',choices=['legacy','local','consensus'],default='legacy')
    p.add_argument('--image-domain',choices=['preview','linear'],default='preview')
    p.add_argument('--linear-gain',type=float,default=4.)
    args=p.parse_args();fixture=args.fixture.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];manifest=json.loads((fixture/'manifest.json').read_text())
    if json.loads((fixture/'progress.json').read_text())['status']!='finished':raise RuntimeError('Render incomplete')
    profile=json.loads((fixture/'profile.json').read_text());truth=json.loads((fixture/'truth.json').read_text())
    if len(truth)!=manifest['frames']:raise RuntimeError('Truth length mismatch')
    video=out/'input-rgb565.mkv'
    if args.image_domain=='preview':
        subprocess.run([ff.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-framerate','30','-start_number','0',
            '-i',str(fixture/'frames/%06d.png'),'-vf','lutrgb=r=floor(val/8)*8:g=floor(val/4)*4:b=floor(val/8)*8',
            '-frames:v',str(len(truth)),'-c:v','ffv1','-pix_fmt','bgr0',str(video)],check=True)
    else:
        if not math.isfinite(args.linear_gain) or args.linear_gain<=0:raise ValueError('Invalid linear gain')
        reader=ff.read_frames(str(fixture/'linear/%06d.exr'),pix_fmt='gbrpf32le',bits_per_pixel=96,input_params=['-framerate','30'])
        meta=next(reader);width,height=meta['size']
        if (width,height)!=(profile['image_width'],profile['image_height']):raise ValueError('EXR resolution mismatch')
        writer=ff.write_frames(str(video),(width,height),fps=30,codec='ffv1',quality=None,macro_block_size=1,pix_fmt_out='bgr0');writer.send(None)
        for i in range(len(truth)):
            planes=np.frombuffer(next(reader),dtype='<f4').reshape(3,height,width)
            rgb=np.transpose(planes[[2,0,1]],(1,2,0))
            if not np.all(np.isfinite(rgb)):raise ValueError('Nonfinite EXR radiance')
            rgb=np.rint(np.clip(rgb*args.linear_gain,0,1)*255).astype(np.uint8)
            rgb[:,:,0]=(rgb[:,:,0]>>3)*8;rgb[:,:,1]=(rgb[:,:,1]>>2)*4;rgb[:,:,2]=(rgb[:,:,2]>>3)*8
            writer.send(rgb.tobytes())
        writer.close();reader.close()
    # Display-only small H.264 preview; not used by the evaluator.
    subprocess.run([ff.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',str(video),'-c:v','libx264','-crf','19',
        '-pix_fmt','yuv420p',str(out/'scene-preview.mp4')],check=True)
    a=profile['assumed_intrinsics'];k=np.array([[a['fx_px'],0,a['cx_px']],[0,a['fy_px'],a['cy_px']],[0,0,1.]])
    c=np.array([truth[0][f'camera_{axis}_m'] for axis in 'xyz']);_,h,r=projection(c,k,profile['ball_diameter_m']/2)
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    target=out/'tracking';exe=root/'build/Release/ball_tracker_sphere.exe'
    result=subprocess.run([str(exe),'--input',str(video),'--profile',str(fixture/'profile.json'),'--output',str(target),
        '--timestamps',str(fixture/'timestamps.csv'),'--timing-profile',str(fixture/'timing.json'),
        '--seed',str(h[0]),str(h[1]),str(r),'--no-video','--diagnostics','--edge-polarity',args.edge_polarity,'--edge-mode',args.edge_mode],env=env,capture_output=True,text=True,errors='replace')
    (out/'native.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    metrics=evaluate(target,truth,profile)
    report=dict(pipeline='PASS',sensor_calibrated=False,material_calibrated=False,edge_polarity=args.edge_polarity,edge_mode=args.edge_mode,
        image_domain=args.image_domain,linear_gain=args.linear_gain if args.image_domain=='linear' else None,
        qualification=f'Integration smoke only: {manifest["samples"]} samples/frame not rendering-converged, placeholder geometry/materials, {args.image_domain} to RGB565, no real CMOS model',
        renderer=manifest,executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),metrics=metrics)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(pipeline='PASS',frames=metrics['frames'],full_frames=metrics['full_frames'],
        full_observation_rate=metrics['full_observation_rate'],full_accurate_rate_2mm=metrics['full_accurate_rate_2mm'],
        valid_rate=metrics['valid_rate'],position_p95_m=(metrics['posterior_position_m'] or {}).get('p95')),indent=2))


if __name__=='__main__':main()
