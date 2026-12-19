"""Run on CAM2: compare a detector using the fixed, host-letterboxed replay inputs."""
import argparse
import json
from pathlib import Path
import time

from maix import image, nn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=('yolo11', 'yolo26'), required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--conf', type=float, default=.20)
    p.add_argument('--limit', type=int)
    p.add_argument('--apply-nms', action='store_true', help='Required for a YOLO26 one-to-many export')
    p.add_argument('--decoder', choices=('sdk','raw'), default='sdk')
    p.add_argument('--integer-boxes', action='store_true', help='Raw decoder: mimic SDK coordinate truncation')
    a = p.parse_args()
    setup_begin = time.monotonic_ns()
    if a.decoder=='raw':
        from maixcam2_yolo_raw import RawYOLO11, RawYOLO26
        begin = time.monotonic_ns()
        detector=(RawYOLO26 if a.family=='yolo26' else RawYOLO11)(str(a.model),integer_boxes=a.integer_boxes)
    else:
        begin = time.monotonic_ns()
        detector = getattr(nn, a.family.upper())(model=str(a.model), dual_buff=False)
    load_ms = (time.monotonic_ns()-begin)/1e6
    setup_ms = (time.monotonic_ns()-setup_begin)/1e6
    assert (detector.input_width(), detector.input_height()) == (320, 320)
    assert detector.input_format() == image.Format.FMT_RGB888
    rows = json.loads((a.dataset/'frames.json').read_text())[:a.limit]

    def read(name):
        return image.load(str(a.dataset/'tiles'/name), format=image.Format.FMT_RGB888)

    def infer(img):
        objects = detector.detect(img, conf_th=a.conf, iou_th=.70)
        if not a.apply_nms:
            return objects
        kept = []
        for obj in sorted(objects,key=lambda b:-b.score):
            duplicate = False
            for old in kept:
                if obj.class_id!=old.class_id:
                    continue
                iw=max(0,min(obj.x+obj.w,old.x+old.w)-max(obj.x,old.x))
                ih=max(0,min(obj.y+obj.h,old.y+old.h)-max(obj.y,old.y))
                intersection=iw*ih
                union=obj.w*obj.h+old.w*old.h-intersection
                if union>0 and intersection/union>.70:
                    duplicate=True
                    break
            if not duplicate:
                kept.append(obj)
        return kept

    sample = read(rows[0]['tiles'][0]['name'])
    for _ in range(12):
        infer(sample)
    frames = []
    for row in rows:
        boxes, times, forward_times, decode_times = [], [], [], []
        for tile in row['tiles']:
            img = read(tile['name'])
            begin = time.monotonic_ns()
            objects = infer(img)
            times.append((time.monotonic_ns()-begin)/1e6)
            if a.decoder=='raw':
                forward_times.append(detector.last_forward_ms)
                decode_times.append(detector.last_decode_ms)
            for obj in objects:
                scale=tile.get('scale',1.25)
                if scale<=0:
                    raise ValueError('Invalid letterbox scale')
                x = (obj.x-tile.get('pad_x',0))/scale+tile['x']
                y = (obj.y-tile.get('pad_y',40))/scale+tile['y']
                boxes.append(dict(box=[x,y,x+obj.w/scale,y+obj.h/scale],
                                  confidence=float(obj.score), class_id=obj.class_id))
        frames.append({k:v for k,v in row.items() if k!='tiles'} |
                      dict(candidates=sorted(boxes,key=lambda b:-b['confidence']), tile_ms=times,
                           forward_ms=forward_times,decode_ms=decode_times))
    a.output.write_text(json.dumps(dict(family=a.family,decoder=a.decoder,integer_boxes=a.integer_boxes,
                                       conf=a.conf,apply_nms=a.apply_nms,
                                       load_ms=load_ms,setup_ms=setup_ms,frames=frames)))
    print('REPLAY_OK', len(frames), a.output, flush=True)


if __name__=='__main__':
    main()
