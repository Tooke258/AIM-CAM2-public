"""Complete the default q=2 reference on the exact common variants of a finished study.

Writes a separate report; never appends results from a new executable to the frozen study.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from benchmark_sphere import evaluate


def aggregate(records):
    result={}
    for label,rows in [('all',records)]+[(s,[r for r in records if r['scenario']==s]) for s in sorted({r['scenario'] for r in records})]:
        metrics=['position_m','velocity_m_s','acceleration_m_s2','next_position_m']
        delay=[d['settling_delay_s'] for r in rows for d in r['metrics']['velocity_settling']]
        result[label]=dict(cases=len(rows),mean_full_accurate_rate=sum(r['full_accurate_rate_2mm'] for r in rows)/len(rows),
            **{k+'_mean_case_rmse':sum(r['metrics'][k]['rmse'] for r in rows)/len(rows) for k in metrics},
            velocity_settling_delay_s=delay)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();study=args.study.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];exe=root/'build/Release/ball_tracker_sphere.exe'
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    original=[json.loads(s) for s in (study/'results.jsonl').read_text().splitlines()]
    common=json.loads((study/'filter-comparison.json').read_text())['common_variants']
    template={r['parameters']['variant']:r for r in original if r['group']=='filter'}
    cases={c['name']:c for c in json.loads((study/'fixtures/manifest.json').read_text())['cases']}
    records=[]
    for variant in common:
        reference=template[variant];case=cases[reference['scenario']];fixtures=study/'fixtures'
        profile=json.loads((fixtures/case['profile']).read_text());profile['jerk_psd_m2_s5']=2.;profile['edge_sigma_px']=.6
        run=out/f'variant-{variant:03}';run.mkdir(exist_ok=True);selected=run/'profile.json';selected.write_text(json.dumps(profile))
        command=[str(exe),'--input',str(study/'variants'/f'{variant:03}.mp4'),'--profile',str(selected),'--output',str(run),'--no-video']
        if case['calibration']:command+=['--calibration',str(fixtures/case['calibration'])]
        result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
        (run/'native.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stderr)
        rows=list(csv.DictReader((run/'sphere_track.csv').open()));truth=list(csv.DictReader((fixtures/case['truth']).open()))
        metrics=evaluate(rows,truth,profile)
        full=[(r,g) for r,g in zip(rows,truth) if g['visible']=='1' and g['partial']=='0']
        accurate=sum(r['accepted']=='1' and math.hypot(float(r['x_m'])-float(g['X']),float(r['y_m'])-float(g['Y']))<=.002 for r,g in full)/len(full)
        records.append(dict(variant=variant,scenario=case['name'],metrics=metrics,full_accurate_rate_2mm=accurate))
    groups={'q2_sigma0.6':aggregate(records)}
    for q,s in [(.05,.6),(.01,.25),(.2,.6)]:
        selected=[r for r in original if r['group']=='filter' and r['parameters']['variant'] in common
                  and r['parameters']['jerk_psd']==q and r['parameters']['edge_sigma_px']==s]
        assert len(selected)==len(common)
        groups[f'q{q}_sigma{s}']=aggregate(selected)
    (out/'comparison.json').write_text(json.dumps(dict(synthetic_only=True,common_variants=common,
        statistic='arithmetic mean of per-case RMSEs; not pooled RMSE',
        reference_executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        candidates_from_frozen_study_signature=json.loads((study/'study.json').read_text())['signature'],
        interpretation='Default reference rerun using refactored plane path, whose anchor accuracy is regression checked; do not combine latency statistics across builds.',groups=groups,reference_cases=records),indent=2))
    for name,group in groups.items():print(name,json.dumps(group['all']),flush=True)


if __name__=='__main__':main()
