"""Prepare all standard V2 fixtures from a clean checkout, without downloaded media."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

from make_scale_fixtures import generate as generate_scale
from make_timing_fixture import generate as generate_timing


def normalize_motion_truth(output):
    # The shared V1 renderer marks its half-occluded frames invisible. V2 evaluates
    # the remaining 180-degree silhouette as an observable partial contour.
    for name in ['static','motion','occlusion','long_occlusion']:
        path=output/f'{name}.csv'
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        for row in rows:
            half=name=='occlusion' and 135<=int(row['frame'])<=139
            if half:row['visible']='1'
            row['arc_degrees']='180' if half else '360' if row['visible']=='1' else '0'
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=root/'assets')
    p.add_argument('--opencv',type=Path,default=Path(os.environ.get('AIM_OPENCV_ROOT','E:/opencv-cuda-4.13.0')))
    p.add_argument('--distort-tool',type=Path)
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    helper=args.distort_tool or (root/'build/Release/distort_fixture.exe' if os.name=='nt' else root/'build/distort_fixture')
    if not helper.is_file():raise RuntimeError('Build V2 with BUILD_TESTING=ON first, or supply --distort-tool')
    env=os.environ.copy()
    if os.name=='nt':
        paths=sorted({str(f.parent) for f in args.opencv.rglob('*.dll')})
        if not paths:raise RuntimeError('CUDA OpenCV DLLs not found; set --opencv')
        env['PATH']=os.pathsep.join(paths)+os.pathsep+env['PATH']
    subprocess.run([sys.executable,str(root.parent/'tools/make_fixtures.py'),'--output',str(out)],check=True,env=env)
    normalize_motion_truth(out)
    subprocess.run([sys.executable,str(root/'tools/make_arc_fixtures.py'),'--output',str(out)],check=True,env=env)
    subprocess.run([str(helper.resolve()),str(out/'distortion_ideal.mp4'),str(out/'distorted.avi'),str(out/'synthetic-calibration.yaml')],check=True,env=env)
    sample=root/'assets/test_sample.mp4'
    if sample.resolve()!=(out/'test_sample.mp4').resolve():shutil.copy2(sample,out/'test_sample.mp4')
    generate_timing(out/'timing-jitter.mp4',out/'timing-jitter.csv')
    generate_scale(out/'scale')
    print(f'Prepared standard V2 fixtures at {out}',flush=True)


if __name__=='__main__':main()
