"""Shared post-run evaluator for initialized Python and C++/CUDA glint pipelines."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from track_active_glints import rig_from_metadata,track,evaluate_trace


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backend',choices=['python','cuda'],required=True);p.add_argument('--groups',nargs='+');p.add_argument('--videos',nargs='+')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);records=[]
    if not a.fixtures.is_dir():raise FileNotFoundError(a.fixtures)
    exe=Path(__file__).resolve().parents[1]/'build/Release/ball_tracker_glint.exe';env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    folders=sorted(p.parent for p in a.fixtures.rglob('camera_params.txt') if 'light1_pos' in p.read_text(encoding='utf-8-sig'))
    if a.groups:folders=[f for f in folders if f.name in a.groups]
    if not folders:raise ValueError('No eligible dual-light rig metadata found')
    for folder in folders:
        rig=rig_from_metadata(folder)
        for video in sorted(folder.glob('*.mp4')):
            if 'diff_noise' in video.name or '_cross' in video.name or a.videos and video.name not in a.videos:continue
            target=out/'runs'/folder.name/video.stem;target.mkdir(parents=True,exist_ok=True)
            (target/'rig.json').write_text(json.dumps({key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in rig.items()},indent=2))
            if a.backend=='python':rows=track(video,rig,target)
            else:
                command=[str(exe),'--input',str(video),'--rig',str(target/'rig.json'),'--output',str(target)]
                result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace');(target/'native.log').write_text(result.stdout+result.stderr)
                if result.returncode:raise RuntimeError(str(video)+'\n'+result.stdout+result.stderr)
                (target/'command.json').write_text(json.dumps(command,indent=2));rows=[]
                for raw in csv.DictReader((target/'glints.csv').open()):
                    row={}
                    for key,value in raw.items():
                        if key is None:raise ValueError('CSV column mismatch')
                        try:row[key]=float(value) if value else None
                        except ValueError:row[key]=value
                    row['frame']=int(row['frame']);row['accepted']=int(row['accepted']);rows.append(row)
            report=evaluate_trace(rows,rig,folder,video,a.backend)
            (target/'evaluation.json').write_text(json.dumps(report,indent=2))
            records.append(dict(folder=folder.name,video=video.name,**report))
            metadata=dict(backend=a.backend,cases=records,executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest() if a.backend=='cuda' else None,
                geometry_reference_sha256=hashlib.sha256(Path(__file__).with_name('glint_geometry.py').read_bytes()).hexdigest(),
                python_reference_sha256=hashlib.sha256(Path(__file__).with_name('track_active_glints.py').read_bytes()).hexdigest())
            (out/'results.json').write_text(json.dumps(metadata,indent=2));print(folder.name,video.name,report['accepted'],(report['position_error_m']or{}).get('p95'),flush=True)
    if not records:raise ValueError('No eligible videos matched')
    (out/'checks.json').write_text(json.dumps(dict(execution='PASS',cases=len(records),frames=sum(r['frames'] for r in records)),indent=2))


if __name__=='__main__':main()
