"""Paint detected trough edges into synthetic input videos; never paint ball truth.

Render labels are privileged synthetic provenance. They must not be passed to
the runtime detector. Both control and painted clips use the same video codec.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import av
import cv2
import numpy as np
from color_anchor_reference import *
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from mandatory_numerics_native import NativeMandatoryNumerics
from render_boundary_comparisons import Video

CALIBRATION={2:[0,104,578,766],3:[51,83]}


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mandatory-library',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    native=NativeMandatoryNumerics(a.mandatory_library);fitter=partial(robust_edge_batch,proposal_engine=native.proposals)
    source_names=['color_anchor_reference.py','generate_color_reference_batch.py','trough_strip_reference.py','trough_reference_batch.py','trough_width_reference.py','mandatory_numerics_native.py','render_boundary_comparisons.py']
    (a.output/'generation-sources').mkdir()
    for name in source_names:shutil.copy2(Path(__file__).parent/name,a.output/'generation-sources'/name)
    manifest=dict(scope=__doc__,synthetic_only=True,ball_pixels_not_used_to_place_markers=True,source_clips={},calibration_selection=CALIBRATION,variants=['control','clean','dim','stress'],
                  color_bgr=PALETTE,offsets_px=OFFSETS,line_width_px=6,codec='libx264 crf20 yuv420p same for control and paint',
                  stress='0.6 brightness; top middle marker absent F180..239; duplicate top left marker F420..479; unrelated blue disk outside anchors',
                  runtime_allowed_inputs='decoded pixels plus frozen calibration model; no render labels/current paint coordinates',source_sha256={name:sha(Path(__file__).parent/name) for name in source_names})
    (a.output/'frozen-before-generation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    cal=[];exports=[]
    for clip in [2,3,5]:
        source_path=a.base/f'cam2-motion-batch-20261118-2110/clip_{clip}/source.mp4';out=a.output/f'clip{clip}';out.mkdir()
        expected=read(a.base/f'cam2-outer-first-20261120-v4/clip{clip}/summary.json')
        if sha(source_path)!=expected['source_sha256']:raise ValueError('Original source changed')
        manifest['source_clips'][str(clip)]=dict(path=str(source_path),sha256=sha(source_path))
        variants=['control','clean']+(['dim','stress'] if clip==5 else [])
        writers={v:Video(out/(v+'-input.mp4')) for v in variants};labels=[]
        with av.open(str(source_path)) as source:
            for i,frame in enumerate(source.decode(video=0)):
                image=frame.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                ref=detect_trough_strip(gray,edge_refiner=fitter,column_sampler=native.columns);t=float(frame.pts*frame.time_base)
                labels.append(dict(frame=i,time_s=t,pts=frame.pts,time_base=[frame.time_base.numerator,frame.time_base.denominator],render_reference=ref))
                for variant,writer in writers.items():writer.push(image if variant=='control' else paint_edges(image,ref,variant,i),t,'full_source_clip')
                if i in CALIBRATION.get(clip,[]):cal.append(dict(id=f'C{clip}-F{i:04d}',clip=clip,frame=i,reference=ref))
                if i%250==0:print('generated',clip,i,flush=True)
        if len(labels)!=expected['frames']:raise ValueError('Incomplete generation')
        for variant,writer in writers.items():exports.append(dict(clip=clip,variant=variant,**writer.close()))
        (out/'generation-labels.json').write_text(json.dumps(labels,indent=2,allow_nan=False)+'\n')
    # Build only from the six declared clip2/3 calibration frames. Evaluation
    # labels are not read during model construction or runtime inference.
    model=initial_model(cal);bias={mode:{edge:[[] for _ in range(3)] for edge in EDGES} for mode in ['gray','color']}
    for clip in [2,3]:
        selected={r['frame']:r for r in cal if r['clip']==clip}
        for variant,mode in [('control','gray'),('clean','color')]:
            with av.open(str(a.output/f'clip{clip}/{variant}-input.mp4')) as source:
                for i,f in enumerate(source.decode(video=0)):
                    if i not in selected:continue
                    image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);reference=selected[i]['reference']
                    for edge in EDGES:
                        for j,probe in enumerate(model['patches'][edge]):
                            roi=probe['color_roi' if mode=='color' else 'gray_roi'];x,y,w,h=roi
                            point,reason=LocalAnchorReference.color_point(image[y:y+h,x:x+w],roi,model['hsv_ranges'][edge]) if mode=='color' else LocalAnchorReference.gray_point(gray[y:y+h,x:x+w],roi,edge,model['minimum_profile_gradient'])
                            if point is not None:bias[mode][edge][j].append(point[1]-(OFFSETS[edge] if mode=='color' else 0)-float(np.polyval(reference[edge]['coefficients'],point[0])))
    model['bias_calibration_counts']={mode:{k:[len(v) for v in values] for k,values in data.items()} for mode,data in bias.items()}
    for mode,data in bias.items():
        for edge,values in data.items():
            if mode=='color' and any(len(v)<4 for v in values):raise ValueError('Insufficient color calibration observations')
            model[mode+'_bias'][edge]=[float(np.median(v)) if v else 0. for v in values]
    (a.output/'model.frozen-before-evaluation.json').write_text(json.dumps(model,indent=2)+'\n')
    manifest.update(exports=exports,model_sha256=sha(a.output/'model.frozen-before-evaluation.json'))
    if manifest['source_sha256']!={name:sha(Path(__file__).parent/name) for name in source_names}:raise ValueError('Code changed during generation')
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(dict(exports=len(exports),model=model)),flush=True)


if __name__=='__main__':main()
