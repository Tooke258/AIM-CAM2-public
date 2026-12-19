"""Headless sequential stress/latency runs. Never reads truth in the tracker process."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

from evaluate_tracking import describe, evaluate

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--exe',type=Path)
p.add_argument('--fixtures',type=Path,required=True)
p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
p.add_argument('--output',type=Path,required=True)
p.add_argument('--repeats',type=int,default=1)
p.add_argument('--threshold-px',type=float,default=1.)
p.add_argument('--pixel-only',action='store_true')
args=p.parse_args()
root, fixtures, output=args.root.resolve(),args.fixtures.resolve(),args.output.resolve()
output.mkdir(parents=True,exist_ok=True)
exe=args.exe or root/'build/Release/ball_tracker_v2.exe'
if not exe.exists():exe=root/'bin/ball_tracker_v2.exe'
if args.repeats<1 or args.threshold_px<=0:raise ValueError('repeats and threshold must be positive')
env=os.environ.copy()
env['PATH']=os.pathsep.join(sorted({str(f.parent) for f in args.opencv.rglob('*.dll')}))+os.pathsep+env['PATH']
manifest=json.loads((fixtures/'manifest.json').read_text())
report=dict(synthetic_only=True, schema_version=1, headless=True, repeats=args.repeats,
            kinematics_enabled=not args.pixel_only, physical_parameters_placeholder=not args.pixel_only,
            fixture_manifest=manifest, metric_scope='software replay; no sensor-to-result latency', cases={})
for case in manifest['cases']:
    name=case['name']
    truth=list(csv.DictReader((fixtures/case['truth']).open()))
    repeats=[]
    for repeat in range(args.repeats):
        target=output/name/str(repeat)
        command=[str(exe),'--input',str(fixtures/case['video']),'--output',str(target),'--no-video']
        if not args.pixel_only:
            command+=['--kinematics',str(root/'configs/kinematics-placeholder-800x600.json')]
        start=time.perf_counter()
        result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
        wall=time.perf_counter()-start
        if result.returncode:raise RuntimeError((name,result.stderr))
        rows=list(csv.DictReader((target/'track.csv').open()))
        summary=json.loads((target/'summary.json').read_text())
        metrics=evaluate(rows,truth,args.threshold_px)
        metrics['legacy_process_ms']=describe([float(r['process_ms']) for r in rows[30:]])
        metrics['process_wall_s']=wall
        metrics['latency']=summary.get('latency')
        if metrics['latency'] is not None:
            times=list(csv.DictReader((target/'latency.csv').open()))
            assert len(times)==len(rows)
            for i,timing in enumerate(times):
                assert int(timing['frame'])==i
                for key,value in timing.items():
                    if key.endswith('_ms'):assert math.isfinite(float(value)) and float(value)>=0,(name,key,value)
                assert float(timing['result_ready_ms'])>=float(timing['algorithm_ms'])
                assert float(timing['iteration_ms'])>=float(timing['result_ready_ms'])
                stages=sum(float(timing[k]) for k in ['preprocess_ms','initialization_ms','predict_ms','template_ms','edges_ms','update_ms','geometry_ms'])
                assert stages<=float(timing['algorithm_ms'])+.01
            steady=times[metrics['latency']['warmup_frames']:]
            for key in ['algorithm_ms','result_ready_ms','iteration_ms']:
                actual=sum(float(r[key])>float(r['frame_budget_ms']) for r in steady)
                expected=metrics['latency'][{'algorithm_ms':'algorithm_deadline_misses','result_ready_ms':'result_ready_deadline_misses','iteration_ms':'iteration_deadline_misses'}[key]]
                assert actual==expected
        repeats.append(metrics)
        e=metrics['accepted_position_error_px']
        print(f'{name} [{repeat}]: accurate observations {100*metrics["accurate_visible_observation_rate"]:.1f}%, '
              f'accepted position p95 {e["p95"]:.3f}px, algorithm p95 {metrics["legacy_process_ms"]["p95"]:.3f}ms',flush=True)
    report['cases'][name]=dict(repeats=repeats)
(output/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(f'Benchmark saved to {output / "benchmark.json"}',flush=True)
