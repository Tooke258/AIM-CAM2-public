"""Build an isolated portable bundle; does not install or update the CAM2 app."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['pack','detector','mapping','camera-config','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);pack=json.loads(a.pack.read_text());sources={};samples=[]
    names=['benchmark_pseudo_runtime.py','trough_reference_batch.py','paired_boundary_calibration.py','pixel_bearing.py','rail_spatial.py','refine_support_ellipse.py','refine_support_circle.py','fit_pseudo_outer_mapping.py','fit_yolo_bearing_bias.py','pseudo_boundary_detector.py','trough_strip_reference.py','trough_width_reference.py','replay_bearing_output.py','bearing_output.py','maixcam2_yolo_raw.py','maixcam2_capture.py']
    for name in names:shutil.copyfile(Path(__file__).parent/name,a.output/name);sources[name]=sha(a.output/name)
    for name,path in [('detector.json',a.detector),('mapping.json',a.mapping),('camera.json',a.camera_config)]:shutil.copyfile(path,a.output/name)
    (a.output/'images').mkdir();(a.output/'tiles').mkdir()
    for i,s in enumerate(pack['samples']):
        image_path=a.pack.parent/s['assets']['full'];image_name=f'images/{i:02d}.png';shutil.copyfile(image_path,a.output/image_name)
        bgr=cv2.imread(str(image_path));x,y,w,h=300,380,1440,560;factor=320/w;rh=round(h*factor);top=(320-rh)//2
        tile=np.full((320,320,3),114,np.uint8);tile[top:top+rh]=cv2.resize(bgr[y:y+h,x:x+w],(320,rh));tile_name=f'tiles/{i:02d}.png';cv2.imwrite(str(a.output/tile_name),tile)
        samples.append(dict(id=s['id'],image=image_name,image_sha256=sha(a.output/image_name),coarse=s['yolo'],npu_tile=tile_name,npu_tile_sha256=sha(a.output/tile_name)))
    data=dict(format_version=1,samples=samples,sources=sources,source_pack_id=pack['pack_id'],npu_input=dict(setting='band320',roi=[300,380,1440,560],preloaded_host_letterboxed=True),
        input_sha256={str(q):sha(q) for q in [a.pack,a.detector,a.mapping,a.camera_config]})
    (a.output/'benchmark.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(dict(samples=len(samples),bundle=str(a.output))),flush=True)


if __name__=='__main__':main()
