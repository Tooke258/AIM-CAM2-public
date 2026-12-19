"""Synthetic known centers and real no-ball seed probes; no real metrology claim."""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from refine_support_boundary import refine_support_boundary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path)
    p.add_argument('--coarse',type=Path)
    p.add_argument('--empty-capture',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if bool(a.video)!=bool(a.coarse):p.error('Video and coarse inputs must be paired')
    spec=importlib.util.spec_from_file_location('boundary_image_fixtures',Path(__file__).parents[1]/'tests/test_support_boundary.py')
    fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
    cv2.setNumThreads(1);rng=np.random.default_rng(20518);synthetic=[];negative=[]
    for ratio in [1.,1.15,1.3]:
        for angle in [0.,.45,1.1]:
            for blur in [.65,1.5]:
                image,truth=fixtures.fixture(a=46.,b=46./ratio,angle=angle,blur=blur)
                seed=truth+rng.normal(0,2,2);fit,reason=refine_support_boundary(image,seed,radius_range=(32,62))
                center=fit['center'] if fit else None
                synthetic.append(dict(ratio=ratio,angle=angle,blur=blur,seed=seed.tolist(),truth=truth.tolist(),
                    center=center,reason=reason,error_px=float(np.linalg.norm(np.array(center)-truth)) if center else None))
    if a.video:
        import av
        from track_video_bearing import proposals
        coarse=json.loads(a.coarse.read_text());by={}
        for r in coarse['frames']:by.setdefault(r['frame'],[]).append(r)
        with av.open(str(a.video)) as container:
            for index,frame in enumerate(container.decode(video=0)):
                if index not in {0,193,387,484,677}:continue
                image=cv2.cvtColor(frame.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY)
                cs=proposals(by[index],[350,440,1340,220])
                if len(cs)!=1:raise ValueError('Expected one reviewed ball candidate for exclusion mask')
                ball=cs[0]['center']
                for x in np.linspace(400,1640,13):
                    seed=[float(x),540.]
                    if np.linalg.norm(np.array(seed)-ball)<135:continue
                    fit,reason=refine_support_boundary(image,seed,radius_range=(32,62))
                    negative.append(dict(source='video',frame=index,seed=seed,excluded_ball=ball,
                        center=fit['center'] if fit else None,reason=reason))
    if a.empty_capture:
        width,height=json.loads((a.empty_capture/'capture.json').read_text())['delivered_size']
        for file in sorted(a.empty_capture.glob('frame_*.nv21')):
            gray=np.fromfile(file,np.uint8,count=width*height).reshape(height,width)
            for x in np.linspace(450,1620,13):
                seed=[float(x),float(505+(x-400)*.066)]
                fit,reason=refine_support_boundary(gray,seed,radius_range=(32,62))
                negative.append(dict(source='operator_confirmed_empty_trough',frame=file.name,seed=seed,
                    center=fit['center'] if fit else None,reason=reason))
    errors=[r['error_px'] for r in synthetic if r['error_px'] is not None]
    summary=dict(synthetic_cases=len(synthetic),synthetic_supported=len(errors),
        synthetic_p95_error_px=float(np.quantile(errors,.95)) if errors else None,
        synthetic_max_error_px=max(errors) if errors else None,
        video_negative_probes=sum(r['source']=='video' for r in negative),
        empty_capture_probes=sum(r['source']=='operator_confirmed_empty_trough' for r in negative),
        negative_center_outputs=sum(r['center'] is not None for r in negative),
        no_real_center_ground_truth=True,cv2_version=cv2.__version__,numpy_version=np.__version__)
    a.output.write_text(json.dumps(dict(summary=summary,synthetic=synthetic,negative=negative),indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
