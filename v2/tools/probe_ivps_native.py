"""Same-frame AX reader and synchronous VPP/TDP probe; no YOLO claims."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from maix import camera,image,gpio,pinmap,err
from ivps_front_native import IvpsFront
from nv21_front_native import Nv21Front


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--reference-library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=60)
    p.add_argument('--hardware',action='store_true')
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    err.check_raise(pinmap.set_pin_function('B25','GPIOB25'))
    lamp=gpio.GPIO('B25',gpio.Mode.OUT);lamp.value(1)
    cam=reader=None
    try:
        cam=camera.Camera(1920,1080,image.Format.FMT_YVU420SP,fps=60,buff_num=2)
        cam.skip_frames(60)
        reader=IvpsFront(a.library);ref=Nv21Front(a.reference_library)
        roi=np.empty((390,1300),np.uint8)
        records=[]
        for i in range(a.frames):
            begin=time.monotonic_ns();row=reader.read(roi,a.hardware);done=time.monotonic_ns()
            row['call_ms']=(done-begin)/1e6
            if i in (0,a.frames-1):
                roi.tofile(a.output/f'roi-{i}.nv21')
                cv2.imwrite(str(a.output/f'roi-{i}.png'),cv2.cvtColor(roi,cv2.COLOR_YUV2BGR_NV21))
                expected=ref.prepare(roi).copy()
                if a.hardware:
                    observed=reader.rgb.copy()
                    delta=observed.astype(np.int16)-expected.astype(np.int16)
                    row['nn_tile_mae']=float(np.abs(delta[128:192]).mean())
                    row['nn_tile_max_error']=int(np.abs(delta).max())
                    cv2.imwrite(str(a.output/f'tile-hw-{i}.png'),cv2.cvtColor(observed,cv2.COLOR_RGB2BGR))
                    np.save(a.output/f'tile-hw-{i}.npy',observed)
                cv2.imwrite(str(a.output/f'tile-ref-{i}.png'),cv2.cvtColor(expected,cv2.COLOR_RGB2BGR))
            records.append(row)
        (a.output/'ivps.txt').write_text(Path('/proc/ax_proc/ivps').read_text())
        (a.output/'results.json').write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(dict(frames=len(records),first=records[0],last=records[-1],sequence_diffs=np.unique(np.diff([r['sequence'] for r in records])).tolist())),flush=True)
    finally:
        if reader:reader.close()
        if cam:cam.close()
        lamp.value(1)


if __name__=='__main__':main()
