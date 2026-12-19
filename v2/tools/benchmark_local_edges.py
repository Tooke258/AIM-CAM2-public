"""Audit opt-in edge association: held-out images, blank/noisy negatives and seed tolerance."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
import numpy as np
from evaluate_sphere_stages import evaluate,projection


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage-fixtures',type=Path,required=True)
    p.add_argument('--blender-fixture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=['legacy','local','consensus'],default=['legacy','local'])
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];exe=root/'build/Release/ball_tracker_sphere.exe'
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    base=json.loads((root/'configs/sphere-synthetic-dfov60-camera-xyz.json').read_text());records=[]
    timing=out/'timing.json';timing.write_text(json.dumps(dict(format_version=1,profile_id='edge-audit-uniform-synthetic',
        tick_hz=90000,nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))

    def trial(identifier,group,video,profile,truth,mode,frames=None,radius_factor=1.,center_offset=0):
        run=out/'runs'/identifier;run.mkdir(parents=True,exist_ok=True)
        selected=run/'profile.json';selected.write_text(json.dumps(profile))
        n=len(truth) if truth is not None else frames
        ticks=run/'timestamps.csv'
        with ticks.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['frame_index','frame_id','timestamp_ticks'])
            for i in range(n):w.writerow([i,100+i,18000000000000000000+3000*i])
        if truth is not None:
            a=profile['assumed_intrinsics'];k=np.array([[a['fx_px'],0,a['cx_px']],[0,a['fy_px'],a['cy_px']],[0,0,1.]])
            c=np.array([truth[0][f'camera_{axis}_m'] for axis in 'xyz']);_,h,r=projection(c,k,profile['ball_diameter_m']/2)
        else:h=np.array([400.,300.]);r=40.
        command=[str(exe),'--input',str(video),'--profile',str(selected),'--output',str(run),
            '--timestamps',str(ticks),'--timing-profile',str(timing),'--seed',str(h[0]+center_offset),str(h[1]),str(r*radius_factor),
            '--edge-mode',mode,'--no-video','--diagnostics']
        result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
        (run/'native.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(identifier+': '+result.stderr)
        rows=list(csv.DictReader((run/'sphere_track.csv').open()));assert len(rows)==n
        data=evaluate(run,truth,profile) if truth is not None else dict(frames=n,
            no_target_false_observations=sum(row['accepted']=='1' for row in rows),
            no_target_valid_states=sum(row['state_valid']=='1' for row in rows))
        record=dict(id=identifier,group=group,mode=mode,radius_factor=radius_factor,center_offset_px=center_offset,
            command=command,input_sha256=hashlib.sha256(Path(video).read_bytes()).hexdigest(),metrics=data)
        records.append(record)
        (out/'results.json').write_text(json.dumps(dict(synthetic_only=True,experimental=True,
            exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),cases=records),indent=2))
        print(identifier,data.get('full_accurate_rate_2mm'),data.get('no_target_false_observations'),flush=True)
        return rows

    datasets={}
    for name in ['clean_rgb565_ffv1','low_contrast','noise8','rails','occlusion','similar_ball_replacement','fast_sharp']:
        source=args.stage_fixtures/name
        truth=json.loads((source/'truth.json').read_text());video=source/'input.mkv'
        datasets[name]=(video,base,truth)
        for mode in args.modes:trial(name+'-'+mode,'heldout',video,base,truth,mode)

    source=args.blender_fixture
    bprofile=json.loads((source/'profile.json').read_text());btruth=json.loads((source/'truth.json').read_text())
    bvideo=out/'blender-rgb565.mkv'
    subprocess.run([ff.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(source/'frames/%06d.png'),
        '-vf','lutrgb=r=floor(val/8)*8:g=floor(val/4)*4:b=floor(val/8)*8','-frames:v',str(len(btruth)),
        '-c:v','ffv1','-pix_fmt','bgr0',str(bvideo)],check=True)
    datasets['steel']=(bvideo,bprofile,btruth)
    for mode in args.modes:trial('steel-'+mode,'blender',bvideo,bprofile,btruth,mode)

    for sigma in [0,8,16]:
        for seed in ([258] if sigma==0 else [258,73193]):
            rng=np.random.default_rng(seed);video=out/f'empty-sigma{sigma}-seed{seed}.mkv'
            writer=ff.write_frames(str(video),(800,600),fps=30,codec='ffv1',quality=None,macro_block_size=1,pix_fmt_out='bgr0');writer.send(None)
            for i in range(60):
                gray=np.clip(50+rng.normal(0,sigma,(600,800)),0,255).astype(np.uint8)
                rgb=np.stack([(gray>>3)*8,(gray>>2)*4,(gray>>3)*8],-1);writer.send(rgb.tobytes())
            writer.close()
            for mode in args.modes:trial(f'empty-s{sigma}-seed{seed}-'+mode,'no_target',video,base,None,mode,frames=60)

    for name in ['clean_rgb565_ffv1','steel']:
        video,profile,truth=datasets[name]
        for factor,offset in [(.9,0),(1.1,0),(1.,6.)]:
            for mode in args.modes:
                trial(f'{name}-radius{factor}-offset{offset}-'+mode,'initialization',video,profile,truth,mode,radius_factor=factor,center_offset=offset)
    checks=dict(execution='PASS',cases=len(records),candidate_promoted=False,
        note='Accuracy and false-observation failures are retained measurements; execution PASS is not algorithm acceptance.')
    (out/'checks.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':main()
