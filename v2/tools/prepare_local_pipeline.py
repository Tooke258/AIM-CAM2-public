"""Portable chronological replay fixture; no hardware or app modifications."""
import argparse
import json
from pathlib import Path
import shutil
import zlib
import av
import cv2
import numpy as np
from color_anchor_reference import LocalAnchorReference,bgr_to_nv21_planes
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=90);a=p.parse_args()
    if not 8<=a.count<=120:raise ValueError('Bounded diagnostic fixture count required')
    a.output.mkdir(exist_ok=False,parents=True);(a.output/'frames').mkdir();cv2.setNumThreads(1)
    base_bundle=a.base/'cam2-outer-first-20261120-v4/board-bundle'
    for file in base_bundle.glob('*.py'):
        current=Path(__file__).parent/file.name
        shutil.copy2(current if current.exists() else file,a.output/file.name)
    for file in ['scale.json','coverage.json','envelope.json','mapping.json','camera.json']:shutil.copy2(base_bundle/file,a.output/file)
    for file in ['local_frame_pool.py','benchmark_local_pipeline.py','parallel_circle_batches.py','budgeted_outer_search.py','color_anchor_reference.py','maixcam2_yolo_raw.py','outer_first_tracking.py','mandatory_numerics_native.py']:shutil.copy2(Path(__file__).parent/file,a.output/file)
    shutil.copy2(Path(__file__).resolve().parents[1]/'tests/test_local_frame_pool.py',a.output/'test_local_frame_pool.py')
    model_path=a.base/'cam2-color-anchor-20261120/model.frozen-before-evaluation.json';shutil.copy2(model_path,a.output/'color-model.json');model=read(model_path)
    detector=LocalAnchorReference(model);patches=[(edge,i,p['color_roi']) for edge in ['top','bottom'] for i,p in enumerate(model['patches'][edge])]
    old=read(a.base/'cam2-outer-first-20261120-v4/clip3/observations.json');source_path=a.base/'cam2-motion-batch-20261118-2110/clip_3/source.mp4'
    color_path=a.base/'cam2-color-anchor-20261120/clip3/clean-input.mp4';samples=[]
    with av.open(str(source_path)) as original,av.open(str(color_path)) as painted:
        for i,(of,pf) in enumerate(zip(original.decode(video=0),painted.decode(video=0))):
            if i>=a.count:break
            bgr=of.to_ndarray(format='bgr24');gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);y,vu=bgr_to_nv21_planes(pf.to_ndarray(format='bgr24'));chunks=[gray.ravel()]
            for edge,j,(x,yy,w,h) in patches:chunks.extend([np.ascontiguousarray(y[yy:yy+h,x:x+w]).ravel(),np.ascontiguousarray(vu[yy//2:(yy+h)//2,x//2:(x+w)//2]).ravel()])
            payload=np.concatenate(chunks);name=f'frames/F{i:04d}.bin';payload.tofile(a.output/name)
            x,yy,w,h=300,380,1440,560;rh=round(h*320/w);top=(320-rh)//2;tile=np.full((320,320,3),114,np.uint8);tile[top:top+rh]=cv2.resize(bgr[yy:yy+h,x:x+w],(320,rh));tile_name=f'frames/F{i:04d}-tile.png';cv2.imwrite(str(a.output/tile_name),tile)
            samples.append(dict(frame_id=i,source_timestamp_ns=round(float(of.pts*of.time_base)*1e9),time_s=old[i]['time_s'],coarse=old[i]['chosen_coarse'],payload=name,payload_crc32=zlib.crc32(payload),payload_sha256=sha(a.output/name),tile=tile_name,tile_sha256=sha(a.output/tile_name)))
    if len(samples)!=a.count:raise ValueError('Incomplete fixture')
    metadata=dict(format_version=1,scope='Chronological saved clip3 gray + synthetic color anchor patches; real NPU co-load, frozen coarse control; no camera',samples=samples,payload_bytes=2073600+sum(r[2]*r[3]*3//2 for _,_,r in patches),gray_bytes=2073600,patches=patches,image_size=[1920,1080],
        coarse_source='frozen same-frame v4 chosen_coarse; current NPU candidates are audited co-load, not used to change identity',timestamp_reference='video_pts, not exposure',source_video_sha256=sha(source_path),color_video_sha256=sha(color_path),model_sha256=sha(a.output/'color-model.json'),algorithm_sha256={f.name:sha(f) for f in a.output.glob('*.py')})
    (a.output/'fixture.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(dict(frames=len(samples),payload_bytes=metadata['payload_bytes'])),flush=True)


if __name__=='__main__':main()
