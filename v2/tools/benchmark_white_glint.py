"""CAM2 frozen RGB-ROI glint benchmark, with real same-frame NPU co-load.

PNG decode and SDK image load are outside timing. Detector identity/boxes are
frozen, not accepted from this NPU run. No camera/display/queue/color-conversion
timing is claimed. Serial stage timing is not an online FPS measurement.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,json,platform,time,zlib
from pathlib import Path
import cv2,numpy as np
from white_glint import GlintConfig,detect_white_glint
from white_glint_mapping import predict
from paired_boundary_calibration import PairGeometry

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['bundle','output','npu-model']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3);a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists() or a.repeats<1:raise ValueError('Invalid output/repeats')
    root=a.bundle;fixture=read(root/'fixture.json');model=read(root/'model.json');geometry=PairGeometry(read(root/'camera.json'));config=GlintConfig(**model['detector_config'])
    assert sha(root/'model.json')==fixture['model_sha256'] and sha(root/'camera.json')==fixture['camera_sha256']
    assert geometry.fingerprint==model['camera_model_fingerprint']
    assert all(sha(root/n)==v for n,v in fixture['algorithm_sha256'].items())
    expected='5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c';assert sha(a.npu_model)==expected
    from maix import image
    from maixcam2_yolo_raw import RawYOLO26
    mud=root/'white-glint-npu.mud'
    mud.write_text('[basic]\ntype = axmodel\nmodel_npu = '+str(a.npu_model)+'\nmodel_vnpu = '+str(a.npu_model)+'\n\n[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\ninput_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
    detector=RawYOLO26(str(mud),integer_boxes=False);inputs=[]
    for s in fixture['samples']:
        assert sha(root/s['patch'])==s['patch_sha256'] and sha(root/s['tile'])==s['tile_sha256']
        patch=cv2.imread(str(root/s['patch']));tile=image.load(str(root/s['tile']),format=image.Format.FMT_RGB888)
        inputs.append((s,patch,tile,zlib.crc32(patch)))
    def infer(item):
        s,patch,tile,crc=item;start=time.perf_counter_ns();objects=detector.detect(tile,conf_th=.2,iou_th=.7);npu_done=time.perf_counter_ns()
        found=detect_white_glint(patch,dict(box=s['box_local']),config);glint_done=time.perf_counter_ns();raw=None;point=None
        if found['center'] is not None:
            raw=(np.asarray(found['center'])+s['origin']).tolist();ray=geometry.center(raw)['normalized_xy'];mapped=predict(model,ray);point=geometry.bearing.camera.project([*mapped,1.]).tolist()
            source='WHITE_GLINT_MAPPED'
        else:point=((np.asarray(s['box_local'][:2])+s['box_local'][2:])/2+np.asarray(s['origin'])).tolist();source='YOLO_CENTER'
        end=time.perf_counter_ns();assert zlib.crc32(patch)==crc
        if raw is None:assert s['expected_glint'] is None
        else:assert np.linalg.norm(np.asarray(raw)-s['expected_glint'])<1e-6
        assert np.linalg.norm(np.asarray(point)-s['expected_output'])<1e-5 and source==s['expected_source']
        return dict(id=s['id'],source=source,raw_glint_center=raw,output_center=point,reason=found['reason'],npu_candidates=len(objects),
            npu_signature=zlib.crc32(np.asarray([[o.x,o.y,o.w,o.h,o.score] for o in objects],np.float32).tobytes()),
            npu_ms=(npu_done-start)/1e6,detection_ms=(glint_done-npu_done)/1e6,mapping_ms=(end-glint_done)/1e6,total_ms=(end-start)/1e6,
            measurement_valid=False,angle_valid=False,prediction_used=False)
    for _ in range(12):infer(inputs[0])
    rows=[]
    for repeat in range(a.repeats):
        for item in inputs:rows.append(dict(repeat=repeat,**infer(item)))
    n=len(inputs)
    for i in range(n):
        for repeat in range(1,a.repeats):
            assert all(rows[i][k]==rows[i+repeat*n][k] for k in ['raw_glint_center','output_center','source','reason','npu_candidates','npu_signature'])
    result=dict(scope=__doc__,samples=n,repeats=a.repeats,rows=rows,fixture_sha256=sha(root/'fixture.json'),npu_model_sha256=expected,
        summary={k:stats([r[k] for r in rows]) for k in ['detection_ms','mapping_ms','npu_ms','total_ms']},
        glint_outputs=sum(r['raw_glint_center'] is not None for r in rows),repeats_identical=True,pc_saved_roi_agreement=True,
        environment=dict(platform=platform.platform(),python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__),
        algorithm_sha256={n:sha(root/n) for n in fixture['algorithm_sha256']})
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(summary=result['summary'],outputs=result['glint_outputs'],rows=len(rows))),flush=True)

if __name__=='__main__':main()
