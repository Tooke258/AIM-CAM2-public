import argparse
import collections
import csv
import json
import math
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--opencv',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
root=args.root.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
exe=root/'build/Release/ball_tracker_v2.exe'
if not exe.exists():exe=root/'bin/ball_tracker_v2.exe'
env=os.environ.copy();env['PATH']=os.pathsep.join(sorted({str(x.parent) for x in args.opencv.rglob('*.dll')}))+os.pathsep+env['PATH']
cases=[('sample','test_sample.mp4',None,None),('motion','motion.mp4','motion.csv',None),('static','static.mp4','static.csv',None),
       ('occlusion','occlusion.mp4','occlusion.csv',None),('long_occlusion','long_occlusion.mp4','long_occlusion.csv',None),
       ('arcs','arcs.mp4','arcs.csv',None),('arcs_rotating','arcs_rotating.mp4','arcs_rotating.csv',None),
       ('distortion_uncorrected','distorted.avi','distortion_ideal.csv',None),
       ('distortion_corrected','distorted.avi','distortion_ideal.csv','synthetic-calibration.yaml')]


def describe(values):
    if not values:return None
    v=sorted(values)
    return {'n':len(v),'mean':sum(v)/len(v),'p95':v[int(.95*(len(v)-1))],'max':v[-1]}


all_results={}
for name,video,truth,calibration in cases:
    target=output/name
    command=[str(exe),'--input',str(root/'assets'/video),'--output',str(target)]
    if calibration:command+=['--calibration',str(root/'assets'/calibration)]
    result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
    print(result.stdout.strip(),flush=True)
    if result.returncode:raise RuntimeError(result.stderr)
    data=json.loads((target/'summary.json').read_text())
    if truth:
        gt=list(csv.DictReader((root/'assets'/truth).open()))
        rows=list(csv.DictReader((target/'track.csv').open()))
        assert len(rows)==len(gt)
        groups=collections.defaultdict(lambda:{'total':0,'accepted':0,'modes':collections.Counter(),'accepted_error':[],'all_error':[],'prediction_error':[]})
        for i,(r,g) in enumerate(zip(rows,gt)):
            arc=int(float(g.get('arc_degrees',360 if g.get('visible','1')=='1' else 0)))
            group=groups[arc];group['total']+=1;group['modes'][r['mode']]+=1
            gx,gy=float(g['x']),float(g['y'])
            if name=='distortion_uncorrected':
                # Compare raw estimates to raw-domain truth, never to rectified coordinates.
                nx,ny=(gx-400)/650,(gy-300)/645;r2=nx*nx+ny*ny;radial=1-.3*r2+.08*r2*r2
                gx=650*(nx*radial+2*.001*nx*ny-.002*(r2+2*nx*nx))+400
                gy=645*(ny*radial+.001*(r2+2*ny*ny)+2*(-.002)*nx*ny)+300
            error=math.hypot(float(r['center_x'])-gx,float(r['center_y'])-gy)
            group['all_error'].append(error)
            if r['accepted']=='1':group['accepted']+=1;group['accepted_error'].append(error)
            if i and rows[i-1]['prediction_valid']=='1':group['prediction_error'].append(math.hypot(float(rows[i-1]['next_x'])-gx,float(rows[i-1]['next_y'])-gy))
        data['evaluation_by_visible_arc']={str(arc):{'total':g['total'],'accepted':g['accepted'],'modes':dict(g['modes']),
            'accepted_error_px':describe(g['accepted_error']),'all_frame_error_px':describe(g['all_error']),
            'valid_next_prediction_error_px':describe(g['prediction_error'])} for arc,g in groups.items()}
    all_results[name]=data
    print(json.dumps({name:data},ensure_ascii=False),flush=True)

# Wrong-size calibration must fail explicitly; no scaling or uncalibrated fallback is allowed.
bad=output/'wrong-size-calibration.yaml'
bad.write_text((root/'assets/synthetic-calibration.yaml').read_text().replace('image_width: 800','image_width: 801'))
guard=subprocess.run([str(exe),'--input',str(root/'assets/arcs.mp4'),'--output',str(output/'calibration-guard'),'--calibration',str(bad),'--no-video'],env=env,capture_output=True,text=True,errors='replace')
assert guard.returncode!=0 and 'differs from calibration' in guard.stderr,guard.stderr
all_results['calibration_dimension_guard']='PASS'
assert all_results['sample']['modes'].get('full_contour')==60
for name in ['motion','static']:
    data=all_results[name]['evaluation_by_visible_arc']['360']
    assert data['accepted']==data['total'] and data['accepted_error_px']['p95']<.3
assert all_results['motion']['evaluation_by_visible_arc']['360']['valid_next_prediction_error_px']['p95']<1
for name in ['arcs','arcs_rotating','distortion_corrected']:
    for angle in ['180','120','90','60','45']:
        data=all_results[name]['evaluation_by_visible_arc'][angle]
        assert data['accepted']==data['total'],(name,angle,'arc acceptance')
        assert data['accepted_error_px']['p95']<1.5,(name,angle,'arc accuracy')
    assert all_results[name]['evaluation_by_visible_arc']['30']['accepted']<15,(name,'must expose weak-arc failure')
    assert all_results[name]['evaluation_by_visible_arc']['360']['accepted']==60,(name,'full contour recovery')
assert all_results['long_occlusion']['evaluation_by_visible_arc']['0']['accepted']==0
assert all_results['occlusion']['evaluation_by_visible_arc']['0']['accepted']==0
assert all_results['occlusion']['evaluation_by_visible_arc']['180']['accepted']==5
for name,data in all_results.items():
    if isinstance(data,dict):assert data['process_ms_after_10_frames']['p95']<10,(name,'processing latency')
all_results['regression_assertions']='PASS'
(output/'all-results.json').write_text(json.dumps(all_results,indent=2),encoding='utf-8')
print('V2 replay, calibration guard, and regression assertions PASSED.',flush=True)
