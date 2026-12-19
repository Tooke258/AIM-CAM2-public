"""Sequential baseline gates; requires a built CUDA tracker and prepared fixtures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--opencv',type=Path,default=Path(os.environ.get('AIM_OPENCV_ROOT','E:/opencv-cuda-4.13.0')))
    p.add_argument('--output',type=Path,default=root/'results/baseline')
    p.add_argument('--repeats',type=int,default=1)
    args=p.parse_args()
    if args.repeats<1:raise ValueError('--repeats must be positive')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    (output/'logs').mkdir(exist_ok=True)
    report=dict(checks='IN_PROGRESS',synthetic_only=True,root=str(root),steps=[])
    report_path=output/'baseline-validation.json'
    report_path.write_text(json.dumps(report,indent=2))
    env=os.environ.copy()
    if os.name=='nt':
        dirs=sorted({str(f.parent) for f in args.opencv.rglob('*.dll')})
        if not dirs:raise RuntimeError('CUDA OpenCV DLLs not found; set --opencv')
        env['PATH']=os.pathsep.join(dirs)+os.pathsep+env['PATH']
    def run(name,command):
        print(f'RUN {name}',flush=True)
        start=time.perf_counter()
        result=subprocess.run([str(c) for c in command],env=env,capture_output=True,text=True,errors='replace')
        log=output/'logs'/f'{name}.log';log.write_text(result.stdout+result.stderr,encoding='utf-8')
        report['steps'].append(dict(name=name,exit_code=result.returncode,elapsed_s=time.perf_counter()-start,log=str(log)))
        if result.returncode:
            report['checks']='FAIL';report_path.write_text(json.dumps(report,indent=2))
            raise RuntimeError(f'{name} failed; see {log}\n'+(result.stdout+result.stderr)[-4000:])
        print(f'PASS {name}',flush=True)
    if not (root/'assets/arcs.mp4').exists() or not (root/'assets/scale/manifest.json').exists():
        raise RuntimeError('Run tools/prepare_fixtures.py before validation')
    py=sys.executable
    run('ctest',['ctest','--test-dir',root/'build','-C','Release','--output-on-failure'])
    run('scale-projection',[py,root/'tests/test_scale_projection.py'])
    run('fixture-labels',[py,root/'tests/test_fixture_labels.py'])
    run('vision',[py,root/'tools/run_v2_tests.py','--root',root,'--opencv',args.opencv,'--output',output/'vision'])
    run('kinematics',[py,root/'tools/test_kinematics_replay.py','--root',root,'--opencv',args.opencv,'--output',output/'kinematics'])
    run('timing',[py,root/'tools/test_timing_replay.py','--root',root,'--opencv',args.opencv,'--output',output/'timing'])
    run('stress-fixtures',[py,root/'tools/make_tracking_benchmark.py','--output',output/'stress-fixtures'])
    run('stress-benchmark',[py,root/'tools/benchmark_tracking.py','--root',root,'--opencv',args.opencv,'--fixtures',output/'stress-fixtures','--output',output/'stress','--repeats',args.repeats])
    run('stress-gates',[py,root/'tools/verify_tracking_benchmark.py',output/'stress/benchmark.json'])
    run('scale-benchmark',[py,root/'tools/benchmark_scale.py','--root',root,'--opencv',args.opencv,'--fixtures',root/'assets/scale','--output',output/'scale','--radius-dynamics','adaptive'])
    run('scale-gates',[py,root/'tools/verify_scale_benchmark.py',output/'scale/scale-benchmark.json'])
    report['checks']='PASS';report_path.write_text(json.dumps(report,indent=2))
    print(f'PASS baseline: {report_path}',flush=True)


if __name__=='__main__':main()
