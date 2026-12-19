"""Compare YOLO checkpoints on a held-out matte-trough render manifest."""
import argparse
import json
import os
from pathlib import Path

from train_yolo_steel3mm import summarize, validate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--run',type=Path,nargs='+',required=True,help='Run folders with summary.json and train/weights/best.pt')
    p.add_argument('--device',default='0')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str((a.output/'ultralytics-settings').resolve())
    os.environ['YOLO_AUTOINSTALL']='false'
    import torch
    from ultralytics import YOLO

    manifest=json.loads((a.render/'manifest.json').read_text())
    frames=manifest['frames']
    if manifest.get('preset')!='matte-holdout' or any(f['split']!='test' or f['trough_bsdf']!='diffuse' for f in frames):
        p.error('Expected the diffuse matte-holdout preset with only test images')
    scores={}
    for run in a.run:
        name=run.name
        if name in scores:
            p.error(f'Duplicate run name: {name}')
        config=json.loads((run/'summary.json').read_text())
        model=YOLO(str((run/'train/weights/best.pt').resolve()))
        threshold=config['threshold']
        pred=validate(model,a.render,frames,a.device,torch,'test','stress')
        scenes={s:summarize([r for r in pred if r['scene']==s],threshold) for s in sorted({r['scene'] for r in pred})}
        neg={k:summarize([r for r in pred if r['negative_type']==k],threshold) for k in ('empty','flat_discs')}
        scores[name]=dict(threshold=threshold,dataset=config['dataset'],test=summarize(pred,threshold),
                          fixed_threshold_0_20=summarize(pred,.2),per_scene=scenes,per_negative_type=neg)
        (a.output/(name+'-detections.json')).write_text(json.dumps(pred,indent=2)+'\n')
    a.output.joinpath('summary.json').write_text(json.dumps(scores,indent=2)+'\n')
    print(json.dumps(scores,indent=2))


if __name__=='__main__':
    main()
