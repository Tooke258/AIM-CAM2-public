"""Repeat the existing YOLO11 pilot's two-stage training with YOLO26n."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time


def fingerprint(folder):
    digest = hashlib.sha256()
    count = 0
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix in ('.png', '.jpg', '.txt'):
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(bytes.fromhex(hashlib.sha256(path.read_bytes()).hexdigest()))
            count += 1
    return dict(files=count, sha256=digest.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(out/'ultralytics-settings')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['WANDB_MODE'] = 'disabled'
    import cv2
    import torch
    import yaml
    from ultralytics import YOLO, __version__
    from ultralytics.models.yolo.detect import DetectionTrainer

    class PilotTrainer(DetectionTrainer):
        def read_results_csv(self):
            if not self.csv.is_file():
                return {}
            with self.csv.open(newline='') as f:
                rows = csv.DictReader(f)
                result = {k.strip(): [] for k in rows.fieldnames or []}
                for row in rows:
                    for k, v in row.items():
                        result[k.strip()].append(float(v) if v and v.strip() else None)
                return result

    assert torch.cuda.is_available(), 'CUDA required for this pilot'
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    controls = ('epochs', 'batch', 'imgsz', 'optimizer', 'lr0', 'lrf', 'nbs', 'seed',
                'deterministic', 'patience', 'mosaic', 'mixup', 'copy_paste', 'scale',
                'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'warmup_epochs', 'warmup_bias_lr',
                'warmup_momentum', 'weight_decay', 'momentum', 'close_mosaic')
    meta = dict(ultralytics=__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                model='YOLO26n', stages=[], qualification='Same existing training datasets; no new real labels.')
    checkpoint = out/'yolo26n.pt'
    for name, reference in (('stage1', 'study'), ('stage2', 'matte-roboflow')):
        baseline = a.baseline_root/reference
        args = yaml.safe_load((baseline/'train/args.yaml').read_text())
        dataset = baseline/'dataset'
        record = dict(stage=name, baseline=reference, dataset=fingerprint(dataset),
                      controls={k: args[k] for k in controls if k in args})
        meta['stages'].append(record)
        meta['state'] = 'training '+name
        (out/'status.json').write_text(json.dumps(meta, indent=2)+'\n')
        if (out/name/'weights/best.pt').exists():
            raise FileExistsError('Choose a fresh run folder: '+str(out/name))
        model = YOLO(str(checkpoint))
        begin = time.monotonic()
        model.train(trainer=PilotTrainer, data=str(dataset/'ball.yaml'), device='0', workers=0,
                    project=str(out), name=name, exist_ok=False, plots=False, amp=True,
                    **record['controls'])
        record['training_seconds'] = time.monotonic()-begin
        checkpoint = out/name/'weights/best.pt'
        record['checkpoint'] = str(checkpoint)
        record['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        del model
        torch.cuda.empty_cache()
    meta['state'] = 'trained'
    meta['checkpoint'] = str(checkpoint)
    (out/'status.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('TRAINED', checkpoint, flush=True)


if __name__ == '__main__':
    main()
