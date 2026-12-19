"""Negative/dropout and high-counter timestamp audit of the native glint pipeline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import cv2
import imageio_ffmpeg as ff
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    exe=Path(__file__).resolve().parents[1]/'build/Release/ball_tracker_glint.exe';env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    baseline=list(csv.DictReader((a.baseline/'glints.csv').open()));rig=a.baseline/'rig.json'
    source=a.fixture/'V01_np_clean.mp4';cases=[]
    def run(name,video,extra=()):
        target=out/name;command=[str(exe),'--input',str(video),'--rig',str(rig),'--output',str(target),*extra]
        result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        (target/'command.json').write_text(json.dumps(command));return list(csv.DictReader((target/'glints.csv').open()))
    for name,hidden in [('blank',range(120)),('one-glint-short',range(30,38)),('one-glint-long',range(30,60))]:
        video=out/(name+'.mkv');writer=ff.write_frames(str(video),(800,600),fps=30,codec='ffv1',quality=None,macro_block_size=1,pix_fmt_out='bgr0');writer.send(None)
        cap=cv2.VideoCapture(str(source));count=0
        while True:
            ok,image=cap.read()
            if not ok:break
            if name=='blank':image[:]=20
            elif count in hidden:
                row=baseline[count];assert row['accepted']=='1'
                x,y=round(float(row['p2x'])),round(float(row['p2y']));image[max(0,y-8):y+9,max(0,x-8):x+9]=0
            writer.send(cv2.cvtColor(image,cv2.COLOR_BGR2RGB).tobytes());count+=1
        cap.release();writer.close();rows=run(name,video);assert len(rows)==120
        false=sum(rows[i]['accepted']=='1' for i in hidden)
        recovery=next((i for i in range(hidden.stop,120) if rows[i]['accepted']=='1'),None)
        cases.append(dict(name=name,frames=120,hidden_frames=len(hidden),accepted_without_two_real_glints=false,first_recovery_frame=recovery))
    ticks=out/'timestamps.csv'
    with ticks.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['frame_index','frame_id','timestamp_ticks'])
        for i in range(120):writer.writerow([i,100+i,18000000000000000000+3000*i])
    timing=out/'timing.json';timing.write_text(json.dumps(dict(format_version=1,profile_id='synthetic-high-tick-audit',tick_hz=90000,nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))
    hardware=run('timestamp',source,['--timestamps',str(ticks),'--timing-profile',str(timing)])
    assert all(row['timestamp_ticks']==str(18000000000000000000+i*3000) and row['exposure_time_valid']=='0' for i,row in enumerate(hardware))
    assert [r['accepted'] for r in hardware]==[r['accepted'] for r in baseline]
    differences=[abs(float(r[f'camera_{axis}_m'])-float(b[f'camera_{axis}_m'])) for r,b in zip(hardware,baseline) if r['accepted']=='1' for axis in 'xyz']
    assert max(differences)<1e-8
    checks=dict(execution='PASS',negative_cases=cases,high_timestamp_check='PASS',maximum_timestamp_position_difference_m=max(differences),
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        qualification='Synthetic lossless dark/one-highlight masking controls; negative false accepts are reported, not hidden by execution PASS.')
    (out/'checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
