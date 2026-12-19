"""Paired same-input NN/glint audit: hardware tile versus exact software tile.

Video decode and dual inference are diagnostic work, not a live speed test.
"""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,numpy as np
from maix import camera,image
from ivps_front_native import IvpsFront
from nv21_front_native import Nv21Front,Nv21Glint
from white_glint_native import NativeWhiteGlint
from maixcam2_yolo_raw import RawYOLO26
from benchmark_glint_pipeline import Postprocess


def nv21(bgr):
    h,w=bgr.shape[:2]
    raw=cv2.cvtColor(bgr,cv2.COLOR_BGR2YUV_I420).reshape(-1)
    area=h*w;chroma=area//4
    out=np.empty(area*3//2,np.uint8);out[:area]=raw[:area]
    out[area::2]=raw[area+chroma:];out[area+1::2]=raw[area:area+chroma]
    return out.reshape(h*3//2,w)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('library','reference-library','glint-library','model-mud','video','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();a.output.mkdir(exist_ok=False);cv2.setNumThreads(1)
    fixture=dict(crop_xywh=[400,460,1300,260],scene_xyxy=[440,480,1690,710],diagnostics=True,
        detector_config=dict(threshold=240,minimum_peak=245,inner_fraction=.42,minimum_area=3,
        maximum_box_area_fraction=.15,close_kernel=1,competing_ratio=.8,competing_distance_px=3.))
    cam=bridge=native=cap=None
    try:
        detector=RawYOLO26(str(a.model_mud),integer_boxes=False)
        cam=camera.Camera(1920,1080,image.Format.FMT_YVU420SP,fps=60,buff_num=2)
        cam.skip_frames(30)
        bridge=IvpsFront(a.library);reference=Nv21Front(a.reference_library)
        (a.output/'liveness-color.json').write_text(json.dumps(bridge.validate_hardware(),indent=2)+'\n')
        roi=np.empty((390,1300),np.uint8)
        # Audit the replay physical-buffer path against the actual retained frame.
        for _ in range(8):
            bridge.read(roi,True)
            actual=bridge.rgb.copy()
            np.testing.assert_array_equal(bridge.prepare(roi),actual)
        (a.output/'live-replay-parity.json').write_text(json.dumps(dict(frames=8,byte_identical=True))+'\n')
        native=NativeWhiteGlint(a.glint_library)
        posts=[Postprocess(fixture,Nv21Glint(reference,native)) for _ in range(2)]
        cap=cv2.VideoCapture(str(a.video))
        if not cap.isOpened():raise RuntimeError('Video open failed')
        rows=[];last=-1.;index=0
        while not a.limit or index<a.limit:
            ok,frame=cap.read()
            if not ok:break
            if frame.shape!=(1080,1920,3):raise RuntimeError('Video geometry changed')
            stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if stamp<=last:raise RuntimeError('Video timestamp is not strictly increasing')
            last=stamp
            roi=nv21(frame[460:720,400:1700])
            tiles=[reference.prepare(roi),bridge.prepare(roi)]
            results=[]
            for post,tile in zip(posts,tiles):
                sdk_image=image.cv2image(tile,bgr=False,copy=False)
                objects=detector.detect(sdk_image,conf_th=.2,iou_th=.7)
                array=np.asarray([[o.x,o.y,o.w,o.h,o.score] for o in objects],np.float64).reshape(-1,5)
                results.append(post(dict(frame=index,time_s=stamp,pts=round(stamp*1e9),time_base=[1,1000000000]),roi,array))
            both=all(r['raw_glint_center'] is not None for r in results)
            delta=float(np.linalg.norm(np.subtract(results[0]['raw_glint_center'],results[1]['raw_glint_center']))) if both else None
            rows.append(dict(frame=index,time_s=stamp,software=results[0],hardware=results[1],raw_glint_delta_px=delta))
            if index in (0,200,400,600,800) or (delta is not None and delta>1) or any(r['raw_glint_center'] is None for r in results):
                if index<1000:
                    cv2.imwrite(str(a.output/f'F{index:04d}.jpg'),frame[460:720,400:1700])
            index+=1
            if index%100==0:print('AUDITED',index,flush=True)
        if not rows:raise RuntimeError('Empty audit')
        (a.output/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        deltas=[r['raw_glint_delta_px'] for r in rows if r['raw_glint_delta_px'] is not None]
        summary=dict(frames=len(rows),timestamp_reference='OpenCV CAP_PROP_POS_MSEC',
            source_video=str(a.video),source_sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),
            software_glints=sum(r['software']['raw_glint_center'] is not None for r in rows),
            hardware_glints=sum(r['hardware']['raw_glint_center'] is not None for r in rows),
            both=len(deltas),raw_glint_delta_px=dict(zip(('p50','p95','max'),map(float,np.percentile(deltas,[50,95,100])))),
            same_current_input=True,accuracy_against_ground_truth=False,inference_per_frame=2)
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
    finally:
        if cap is not None:cap.release()
        if native:native.close()
        if bridge:bridge.close()
        if cam:cam.close()


if __name__=='__main__':main()
