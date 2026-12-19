"""Measure hardware RGB channel delivery; sequential channels are NOT frame paired."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from maix import camera, image, gpio, pinmap, err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=120)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    err.check_raise(pinmap.set_pin_function('B25', 'GPIOB25'))
    lamp = gpio.GPIO('B25', gpio.Mode.OUT)
    lamp.value(1)
    cam = rgb = None
    try:
        cam = camera.Camera(1920, 1080, image.Format.FMT_YVU420SP, fps=60, buff_num=2)
        cam.skip_frames(60)
        full = cam.read()
        y = image.image2cv(full, ensure_bgr=False, copy=False)
        cv2.imwrite(str(a.output/'full-y.png'), y)
        del y, full
        rgb = cam.add_channel(640, 360, image.Format.FMT_RGB888, fps=60, buff_num=2)
        # Drain both channels during warmup, then measure the RGB path alone.
        for _ in range(30):
            f = cam.read()
            del f
            f = rgb.read()
            del f
        Path(a.output/'ivps.txt').write_text(Path('/proc/ax_proc/ivps').read_text())
        rows = []
        cpu = time.process_time_ns()
        for i in range(a.frames):
            t0 = time.monotonic_ns()
            f = rgb.read()
            t1 = time.monotonic_ns()
            v = image.image2cv(f, ensure_bgr=False, copy=False)
            t2 = time.monotonic_ns()
            if v.shape != (360, 640, 3) or not v.flags.c_contiguous:
                raise RuntimeError(('Unexpected RGB layout', v.shape, v.strides))
            if i == a.frames-1:
                cv2.imwrite(str(a.output/'rgb-bgr.png'), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
            rows.append(dict(read_ns=t1, read_ms=(t1-t0)/1e6, borrow_ms=(t2-t1)/1e6))
            del v, f
        cpu_ms = (time.process_time_ns()-cpu)/1e6
        def stats(vals):
            return dict(zip(('p50', 'p95', 'max'), map(float, np.percentile(vals, [50,95,100]))))
        result = dict(frames=len(rows), shape=[360,640,3], cpu_ms=cpu_ms,
                      read_cadence_hz=(len(rows)-1)*1e9/(rows[-1]['read_ns']-rows[0]['read_ns']),
                      read_ms=stats([r['read_ms'] for r in rows]),
                      borrow_ms=stats([r['borrow_ms'] for r in rows]),
                      same_frame_pairing_verified=False, includes_yolo=False,
                      exposure_timestamps_available=False, rows=rows)
        (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='rows'}), flush=True)
    finally:
        if rgb is not None:
            rgb.close()
        if cam is not None:
            cam.close()
        lamp.value(1)


if __name__ == '__main__':
    main()
