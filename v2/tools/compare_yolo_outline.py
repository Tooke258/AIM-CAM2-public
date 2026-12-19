"""Replay geometry alone or with an offline YOLO seed; boxes never become observations."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np

from bearing_track_geometry import track_position
from train_yolo_steel3mm import center, stress


def verdict(row, key, truth):
    if row[key+'_status']!='accepted':
        return 'miss' if truth is not None else 'correct_empty'
    if truth is None:
        return 'false_negative_scene'
    return 'correct' if abs(float(row[key+'_s_m'])-truth)<=.002 else 'mislocalized'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('render','output','probe','track-rig'):
        p.add_argument('--'+name,type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--trained',type=Path)
    mode.add_argument('--oracle',action='store_true',help='Diagnostic: seed local matcher with the known true position')
    a=p.parse_args()
    manifest=json.loads((a.render/'manifest.json').read_text())
    records=[r for r in manifest['frames'] if r['split']=='test']
    trained=a.trained and json.loads((a.trained/'summary.json').read_text())
    detections={}
    if trained:
        detections={r['path']:r['candidates'] for r in json.loads((a.trained/'stress-detections.json').read_text())}
    base=json.loads(a.track_rig.read_text())
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    camera=out/'camera.json'
    camera.write_text(json.dumps({k:manifest[k] for k in ('k','width','height')}))
    result={}
    for scene in sorted({r['scene'] for r in records}):
        d=out/scene
        d.mkdir(exist_ok=True)
        rr=[(n,r) for n,r in enumerate(records) if r['scene']==scene]
        ref=rr[0][1]
        cfg={**base,**{k:ref[k] for k in ('camera_m','pivot_m','normal_offset_m')}}
        path=d/'rail.json'
        path.write_text(json.dumps(cfg))
        video=d/'input.mkv'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'FFV1'),30,(800,600))
        if not writer.isOpened():raise RuntimeError('Cannot open FFV1 writer')
        positions=[]
        for n,r in rr:
            im=stress(cv2.imread(str(a.render/r['path'])),7200+n)
            writer.write(im)
            # Out-of-range sentinel explicitly disables the local attempt.
            seed=r['s_m'] if a.oracle and r['s_m'] is not None else 1.
            if trained:
                boxes=detections[r['path']]
                if boxes and boxes[0]['confidence']>=trained['threshold']:
                    u,_=center(boxes[0]['box'])
                    alpha=math.atan((u-.5-manifest['k'][0][2])/manifest['k'][0][0])
                    try:
                        q=track_position(alpha,r['theta_rad'],cfg['camera_m'],cfg['pivot_m'],cfg['normal_offset_m'])
                        seed=q['s_m']
                    except ValueError:
                        pass
            positions.append((seed,r['theta_rad']))
        writer.release()
        seeds=d/'seeds.csv'
        with seeds.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['frame','seed_s_m','theta_rad'])
            w.writerows((i,s,theta) for i,(s,theta) in enumerate(positions))
        output=d/'probe.csv'
        subprocess.run([str(a.probe.resolve()),str(video),str(path),str(seeds),str(manifest['radius_m']),
            'yolo_seed' if trained else 'blind',str(output),str(d/'curve.csv'),str(camera)],check=True)
        with output.open(newline='') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(rr)
        counts={k:Counter() for k in ('blind','yolo_confirmed','blind_or_yolo','blind_reasons','seed_reasons')}
        for row,(_,item),(seed,_) in zip(rows,rr,positions):
            truth=item['s_m']
            blind=verdict(row,'global',truth)
            guided=verdict(row,'local',truth)
            counts['blind'][blind]+=1
            counts['yolo_confirmed'][guided]+=1
            counts['blind_or_yolo'][guided if row['global_status']!='accepted' else blind]+=1
            counts['blind_reasons'][row['global_status']]+=1
            if cfg['s_min_m']<=seed<=cfg['s_max_m']:
                counts['seed_reasons'][row['local_status']]+=1
        result[scene]={k:dict(v) for k,v in counts.items()}
    (out/'summary.json').write_text(json.dumps(dict(yolo_enabled=bool(trained),oracle_diagnostic=a.oracle,results=result),indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
