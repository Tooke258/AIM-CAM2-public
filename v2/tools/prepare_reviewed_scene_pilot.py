"""Prepare a bounded finetune dataset with the whole new campaign in train.

Historical video2 remains train; video3 remains validation. This prepares files
only: no model import, downloads, hardware access or automatic training.
"""
import argparse,hashlib,json,math,shutil
from pathlib import Path
from collections import Counter
from audit_reviewed_ball_boxes import verify_export
from sample_box_review import ReviewStore

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def labels(p):
    lines=Path(p).read_text().splitlines()
    for line in lines:
        fields=line.split()
        if len(fields)!=5 or fields[0]!='0':raise ValueError('Single steel_ball class required')
        x,y,w,h=map(float,fields[1:])
        if not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=0 or max(w,h)>1 or min(x-w/2,y-h/2)<-1e-6 or max(x+w/2,y+h/2)>1+1e-6:
            raise ValueError('Invalid normalized ball box')
    return len(lines)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pool','export','historical','weights','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();store=ReviewStore(a.pool);review_sha=sha(store.path);verified=verify_export(a.export,store)
    if any(store.state()['counts'][k] for k in ['pending','draft']):raise ValueError('Finish review first')
    meta=json.loads((a.historical/'provenance.json').read_text());negative=json.loads((a.historical/'negative-review.json').read_text())
    if not negative.get('review_complete'):raise ValueError('Historical negatives not reviewed')
    for field,name in [('contact_sha256','negative-contact.jpg'),('upper_contact_sha256','upper-negative-contact.jpg')]:
        if sha(a.historical/name)!=negative[field]:raise ValueError('Historical negative review no longer matches images')
    if set(meta['source_images_by_video'])!={'2','3'}:raise ValueError('Unexpected historical split')
    if not a.weights.is_file():raise ValueError('Local starting checkpoint required')
    records=[]
    for sid,r in store.data['records'].items():
        if r['status'] not in ('positive','empty'):continue
        image=a.export/'images'/(sid+'.png');label=a.export/'labels'/(sid+'.txt');sample=store.samples[sid]
        records.append(dict(id='current_'+sid,split='train',source_group=sample['split_group'],source_id=sid,
            image=str(image),label=str(label),image_sha256=sha(image),label_sha256=sha(label),boxes=labels(label),origin='reviewed_r'+str(store.data['revision'])))
    for r in meta['records']:
        rehearsal=r.get('rehearsal') is True
        split='train' if rehearsal or r.get('video')==2 else 'val' if r.get('video')==3 else None
        if split is None or split!=r['split']:raise ValueError('Historical video leakage')
        images=[p for p in (a.historical/'images'/split).glob(r['id']+'.*') if p.suffix.lower() in ('.png','.jpg','.jpeg')]
        if len(images)!=1:raise ValueError('Missing or ambiguous historical image')
        image=images[0];label=a.historical/'labels'/split/(r['id']+'.txt')
        if sha(image)!=r['image_sha256'] or sha(label)!=r['label_sha256']:raise ValueError('Historical file hash changed')
        count=labels(label)
        if not rehearsal and bool(r['negative'])!=(count==0):raise ValueError('Historical negative flag does not match labels')
        records.append(dict(id='historical_'+r['id'],split=split,
            source_group='existing_training_rehearsal' if rehearsal else 'historical_video_'+str(r['video']),
            source_id='rehearsal_'+r['image_sha256'] if rehearsal else r['source_id'],
            source_sha256=r['image_sha256'] if rehearsal else r['source_sha256'],image=str(image),label=str(label),image_sha256=sha(image),label_sha256=sha(label),boxes=count,
            origin='historical_rehearsal' if rehearsal else 'historical_reviewed'))
    for field in ['image_sha256','source_sha256','source_id','source_group']:
        train={r[field] for r in records if r['split']=='train' and field in r};val={r[field] for r in records if r['split']=='val' and field in r}
        if train&val:raise ValueError('Train/validation overlap in '+field)
    if len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate output ID')
    a.output.mkdir(parents=True,exist_ok=False)
    for split in ['train','val']:
        (a.output/'images'/split).mkdir(parents=True);(a.output/'labels'/split).mkdir(parents=True)
    for r in records:
        shutil.copy2(r['image'],a.output/'images'/r['split']/(r['id']+Path(r['image']).suffix))
        shutil.copy2(r['label'],a.output/'labels'/r['split']/(r['id']+'.txt'))
    (a.output/'ball.yaml').write_text('path: '+json.dumps(a.output.resolve().as_posix())+'\ntrain: images/train\nval: images/val\nnames: {0: steel_ball}\n',encoding='utf-8')
    controls=dict(epochs=10,imgsz=320,batch=4,workers=0,optimizer='AdamW',lr0=.0003,lrf=.1,freeze=10,
        patience=0,seed=1203,deterministic=True,amp=False,cache=False,plots=False,mosaic=0.,mixup=0.,
        degrees=5.,scale=.15,translate=.075,fliplr=.5,flipud=0.,hsv_h=.015,hsv_s=.25,hsv_v=.25)
    plan=dict(starting_weights=str(a.weights.resolve()),starting_weights_sha256=sha(a.weights),controls=controls,
        selection='Fixed 10-epoch pilot; compare last checkpoint. Historical video3 validation monitors retention only.',
        new_campaign_split='all train',current_installation_independent_validation_available=False,
        frozen_433_role='regression only; not train/validation/model selection',videos4_5_excluded=True,
        baseline_and_board_preserved=True,training_started=False)
    result=dict(counts=dict(Counter(r['split'] for r in records)),box_counts={s:sum(r['boxes'] for r in records if r['split']==s) for s in ['train','val']},
        empty_images={s:sum(r['boxes']==0 for r in records if r['split']==s) for s in ['train','val']},
        source_groups={s:sorted({r['source_group'] for r in records if r['split']==s}) for s in ['train','val']},
        source_frames={s:len({r['source_id'] for r in records if r['split']==s}) for s in ['train','val']},
        review_sha256=review_sha,review_revision=store.data['revision'],export=verified,historical_manifest_sha256=sha(a.historical/'provenance.json'),
        historical_negative_review_sha256=sha(a.historical/'negative-review.json'),cross_split_hash_and_source_overlap=False,
        records=records,training_started=False,model_deployed=False)
    if sha(store.path)!=review_sha:raise ValueError('Review changed during preparation')
    (a.output/'provenance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (a.output/'pilot-plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))

if __name__=='__main__':main()
