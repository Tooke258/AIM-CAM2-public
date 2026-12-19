"""Bounded scene finetune, whole-video validation, no final-test selection."""
import argparse
import csv
import json
import os
from pathlib import Path
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['weights','dataset','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    provenance=json.loads((a.dataset/'provenance.json').read_text())
    review=json.loads((a.dataset/'negative-review.json').read_text())
    if not review.get('review_complete') or review['contact_sha256']!=sha(a.dataset/'negative-contact.jpg') or review['upper_contact_sha256']!=sha(a.dataset/'upper-negative-contact.jpg'):
        raise ValueError('Independent negative-crop review required')
    if set(provenance['source_images_by_video'])!={'2','3'}:raise ValueError('Unexpected source videos')
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings');os.environ['WANDB_MODE']='disabled'
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    class SceneTrainer(DetectionTrainer):
        def read_results_csv(self):
            if not self.csv.is_file():return {}
            with self.csv.open(newline='') as f:
                rows=csv.DictReader(f);result={k.strip():[] for k in rows.fieldnames or []}
                for row in rows:
                    for k,v in row.items():result[k.strip()].append(float(v) if v and v.strip() else None)
            return result
    cv2.setNumThreads(1);torch.set_num_threads(4)
    controls=dict(epochs=20,imgsz=320,batch=8,workers=0,device='0',optimizer='AdamW',lr0=.0005,lrf=.1,
        freeze=10,patience=0,seed=193,deterministic=True,amp=False,cache=False,plots=False,close_mosaic=5,
        mosaic=.2,mixup=0.,degrees=10.,scale=.5,translate=.1,fliplr=.5,flipud=0.,hsv_h=.015,hsv_s=.3,hsv_v=.3)
    (a.output/'frozen-training-plan.json').write_text(json.dumps(dict(input_weights_sha256=sha(a.weights),
        dataset_provenance_sha256=sha(a.dataset/'provenance.json'),negative_review_sha256=sha(a.dataset/'negative-review.json'),
        controls=controls,final_videos_excluded=[4,5],selection='best checkpoint by video3 validation only'),indent=2)+'\n')
    model=YOLO(str(a.weights))
    def progress(trainer):
        (a.output/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,total_epochs=20,
            metrics={k:float(v) for k,v in trainer.metrics.items()}),indent=2)+'\n')
    model.add_callback('on_fit_epoch_end',progress)
    model.train(trainer=SceneTrainer,data=str(a.dataset/'ball.yaml'),project=str(a.output),name='train',exist_ok=False,**controls)
    best=a.output/'train/weights/best.pt'
    (a.output/'trained.json').write_text(json.dumps(dict(best=str(best),sha256=sha(best),device=torch.cuda.get_device_name(0),
        original_weights_preserved=True,board_deployment_changed=False),indent=2)+'\n')
    print('TRAINED',best,flush=True)


if __name__=='__main__':main()
