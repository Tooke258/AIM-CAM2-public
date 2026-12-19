"""Compare YOLO11n and both YOLO26n heads on unchanged held-out images."""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from train_yolo_steel3mm import tiles, stress, error, summarize, X0, Y0


def replay(model, folder, records, nms):
    results = []
    if records:
        sample = tiles(stress(cv2.imread(str(folder/records[0]['path'])), 7200))
        for _ in range(3):
            model.predict(sample, imgsz=320, device='0', conf=.01, max_det=5,
                          rect=False, nms=nms, verbose=False)
        torch.cuda.synchronize()
    for index, row in enumerate(records):
        frame = cv2.imread(str(folder/row['path']))
        if frame is None:
            raise FileNotFoundError(folder/row['path'])
        source = tiles(stress(frame, 7200+index))
        torch.cuda.synchronize()
        t = time.monotonic()
        found = model.predict(source, imgsz=320, device='0', conf=.01, max_det=5,
                              rect=False, nms=nms, verbose=False)
        candidates = []
        for i, result in enumerate(found):
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                b = box + [X0[i], Y0, X0[i], Y0]
                candidates.append(dict(box=b.tolist(), confidence=float(score)))
        distinct = []
        for c in sorted(candidates, key=lambda r: -r['confidence']):
            if all(error(c['box'], b['box']) > 4 for b in distinct):
                distinct.append(c)
        torch.cuda.synchronize()
        results.append(dict(**row, candidates=distinct[:4], milliseconds=(time.monotonic()-t)*1000))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-root', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_CONFIG_DIR'] = str(a.output/'settings')
    from ultralytics import YOLO
    import torch
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    suites = [('original', a.baseline_root/'render'),
              ('matte', a.baseline_root/'matte-holdout'),
              ('challenge', a.baseline_root/'matte-decoy-challenge')]
    summary = {}
    for name, weights, nms in [('yolo11n', a.baseline_root/'matte-roboflow/train/weights/best.pt', None),
                                ('yolo26n_one2many', a.weights, None),
                                ('yolo26n_one2one', a.weights, False)]:
        model = YOLO(str(weights))
        valfolder = a.baseline_root/'render'
        val = [r for r in json.loads((valfolder/'manifest.json').read_text())['frames'] if r['split']=='val']
        vpred = replay(model, valfolder, val, nms)
        (a.output/f'{name}-validation.json').write_text(json.dumps(vpred, indent=2)+'\n')
        points = [(float(t), summarize(vpred, float(t))) for t in np.r_[np.arange(.05,.96,.05),1.]]
        eligible = [(t,r) for t,r in points if r['negative_fpr'] <= .05]
        threshold = max(eligible, key=lambda r:(r[1]['correct_roi'],-r[1]['wrong_roi'],
                                                -r[1]['false_on_negative'],-r[0]))[0]
        summary[name] = dict(validation_selected_threshold=threshold, suites={})
        for suite, folder in suites:
            rows = [r for r in json.loads((folder/'manifest.json').read_text())['frames'] if r['split']=='test']
            pred = replay(model, folder, rows, nms)
            (a.output/f'{name}-{suite}.json').write_text(json.dumps(pred, indent=2)+'\n')
            summary[name]['suites'][suite] = dict(fixed_0_20=summarize(pred,.20),
                                                validation_selected=summarize(pred,threshold))
            print(name, suite, json.dumps(summary[name]['suites'][suite]), flush=True)
        (a.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
