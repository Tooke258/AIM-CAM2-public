"""Replay three sparse material/shadow controls with both edge strategies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=Path(__file__).resolve().parents[1];out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);records=[]
    for name in ['steel128','diffuse128','steel128-no-shadow']:
        for mode in ['legacy','local']:
            target=out/'controls'/f'{name}-{mode}'
            r=subprocess.run([sys.executable,str(root/'tools/blender_replay.py'),'--fixture',str(args.fixtures/name),
                '--output',str(target),'--edge-mode',mode],capture_output=True,text=True,errors='replace')
            if r.returncode:raise RuntimeError(r.stdout+r.stderr)
            metrics=json.loads((target/'evaluation.json').read_text())['metrics']
            record=dict(case=name,mode=mode,accepted=metrics['full_accepted'],
                points_position_error_m=(metrics['posterior_position_m'] or {}).get('mean'))
            records.append(record);print(record,flush=True)
    (out/'control-comparison.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
