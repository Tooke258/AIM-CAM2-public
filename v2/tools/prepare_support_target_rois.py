"""Prepare whole-tray and exhaustive overlapping strip tiles, without ball-location crops."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--targets', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_CONFIG_DIR'] = str(a.capture/'settings')
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    targets = json.loads(a.targets.read_text())['targets']
    width, height = json.loads((a.capture/'capture.json').read_text())['delivered_size']
    (a.output/'tiles').mkdir(parents=True, exist_ok=False)
    frames, inputs, references = [], [], []
    for file in sorted(a.capture.glob('frame_*.nv21')):
        raw = np.fromfile(file, np.uint8).reshape(height*3//2, width)
        bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
        for setting in ('tray320', 'strip640'):
            row = dict(path=file.name, setting=setting, truth_kind='unlabelled real paired image', tiles=[])
            for t in targets:
                x, y, w, h = t['tray_rect']
                tile_w = w if setting == 'tray320' else 640
                offsets = [0] if tile_w == w else list(dict.fromkeys([0, (w-tile_w)//2, w-tile_w]))
                for index, offset in enumerate(offsets):
                    patch = bgr[y:y+h, x+offset:x+offset+tile_w]
                    assert patch.shape[:2] == (h, tile_w)
                    scale = 320/max(tile_w, h)
                    rw, rh = round(tile_w*scale), round(h*scale)
                    px, py = (320-rw)//2, (320-rh)//2
                    padded = np.full((320, 320, 3), 114, np.uint8)
                    padded[py:py+rh, px:px+rw] = cv2.resize(patch, (rw, rh))
                    name = f'{file.stem}-{setting}-{t["name"]}-{index}.png'
                    cv2.imwrite(str(a.output/'tiles'/name), padded)
                    tile = dict(name=name, x=x+offset, y=y, scale=scale, pad_x=px, pad_y=py)
                    row['tiles'].append(tile)
                    inputs.append(padded)
                    references.append((len(frames), tile))
            frames.append(row)
    model = YOLO(str(a.weights))
    records = [{k:v for k,v in row.items() if k != 'tiles'} | dict(candidates=[]) for row in frames]
    # Bound GPU memory while keeping identical square letterboxing on PC and board.
    for start in range(0, len(inputs), 16):
        results = model.predict(inputs[start:start+16], imgsz=320, conf=.2, iou=.7,
                                max_det=300, device='0', rect=False, verbose=False)
        for result, (row_index, tile) in zip(results, references[start:start+16]):
            for b, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                b = b.astype(float)
                b[[0,2]] = (b[[0,2]]-tile['pad_x'])/tile['scale']+tile['x']
                b[[1,3]] = (b[[1,3]]-tile['pad_y'])/tile['scale']+tile['y']
                records[row_index]['candidates'].append(dict(box=b.tolist(), confidence=float(score)))
    (a.output/'frames.json').write_text(json.dumps(frames, indent=2)+'\n')
    (a.output/'coarse-pc.json').write_text(json.dumps(dict(frames=records), indent=2)+'\n')
    print('Prepared', len(frames), 'frame/settings and', len(inputs), 'tiles', flush=True)


if __name__ == '__main__':
    main()
