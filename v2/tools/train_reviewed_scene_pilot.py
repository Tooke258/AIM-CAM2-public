"""Execute the prepared fixed-epoch pilot; preserve baseline and device models."""
import argparse,csv,hashlib,json,os,time,gc
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','0'),default='0');p.add_argument('--gpu-budget-mib',type=int,default=1024)
    a=p.parse_args();plan=json.loads((a.dataset/'pilot-plan.json').read_text());provenance=json.loads((a.dataset/'provenance.json').read_text())
    weights=Path(plan['starting_weights'])
    if sha(weights)!=plan['starting_weights_sha256']:raise ValueError('Starting weights changed')
    for r in provenance['records']:
        image=a.dataset/'images'/r['split']/(r['id']+Path(r['image']).suffix);label=a.dataset/'labels'/r['split']/(r['id']+'.txt')
        if sha(image)!=r['image_sha256'] or sha(label)!=r['label_sha256']:raise ValueError('Prepared dataset changed')
    if not 256<=a.gpu_budget_mib<=2048:raise ValueError('Bounded GPU budget required')
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings');os.environ['WANDB_MODE']='disabled'
    import cv2,torch,ultralytics
    from ultralytics import YOLO,settings
    from ultralytics.models.yolo.detect import DetectionTrainer
    settings.update({k:False for k in settings if k in ['wandb','mlflow','clearml','comet','dvc','neptune','raytune','tensorboard','hub']})
    cv2.setNumThreads(1);torch.set_num_threads(4)
    device=a.device;memory=None
    if device=='0':
        if not torch.cuda.is_available():device='cpu'
        else:
            free,total=torch.cuda.mem_get_info();memory=dict(free_before_mib=free/2**20,total_mib=total/2**20,budget_mib=a.gpu_budget_mib)
            if free<(a.gpu_budget_mib+256)*2**20:device='cpu'
            else:torch.cuda.set_per_process_memory_fraction(a.gpu_budget_mib*2**20/total,0)
    class PilotTrainer(DetectionTrainer):
        def read_results_csv(self):
            if not self.csv.is_file():return {}
            with self.csv.open(newline='') as f:
                reader=csv.DictReader(f);result={k.strip():[] for k in reader.fieldnames or []}
                for row in reader:
                    for k,v in row.items():result[k.strip()].append(float(v) if v and v.strip() else None)
            return result
    run=dict(state='starting',device=device,gpu_memory=memory,controls=plan['controls'],torch=torch.__version__,ultralytics=ultralytics.__version__,
        dataset_manifest_sha256=sha(a.dataset/'provenance.json'),pilot_plan_sha256=sha(a.dataset/'pilot-plan.json'),starting_weights_sha256=sha(weights),
        current_campaign_independent_validation=False,selection='fixed last.pt after 10 epochs',board_deployment_changed=False)
    write(a.output/'run.json',run);start=time.monotonic()
    try:
        model=YOLO(str(weights))
        if list(model.names.values())!=['steel_ball']:raise ValueError('Single steel_ball checkpoint required')
        def progress(trainer):
            write(a.output/'progress.json',dict(epoch=min(int(trainer.epoch)+1,10),total_epochs=10,phase='final_validation' if trainer.epoch>=10 else 'epoch_end',elapsed_s=time.monotonic()-start,
                metrics={k:float(v) for k,v in trainer.metrics.items()},device=device))
        model.add_callback('on_fit_epoch_end',progress)
        model.train(trainer=PilotTrainer,data=str(a.dataset/'ball.yaml'),project=str(a.output),name='train',exist_ok=False,device=device,**plan['controls'])
        last=a.output/'train/weights/last.pt'
        if not last.is_file():raise ValueError('Last checkpoint missing')
        with (a.output/'train/results.csv').open(newline='') as f:epochs_completed=len(list(csv.DictReader(f)))
        if epochs_completed!=10:raise ValueError('Fixed 10-epoch run did not complete')
        run.update(state='trained',epochs_completed=epochs_completed,elapsed_s=time.monotonic()-start,last=str(last),last_sha256=sha(last),baseline_unchanged=sha(weights)==plan['starting_weights_sha256'])
        write(a.output/'progress.json',dict(epoch=10,total_epochs=10,phase='complete',elapsed_s=run['elapsed_s'],device=device))
        write(a.output/'run.json',run);print(json.dumps(run),flush=True)
    except BaseException as error:
        run.update(state='failed',error=repr(error),elapsed_s=time.monotonic()-start);write(a.output/'run.json',run);raise
    finally:
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

if __name__=='__main__':main()
