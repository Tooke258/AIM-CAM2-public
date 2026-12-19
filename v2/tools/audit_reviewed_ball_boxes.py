"""Read-only audit of human box labels and existing YOLO draft proposals.

No model inference, training, hardware access, or changes to the review store.
Metrics describe this selected candidate pool, not independent test accuracy.
"""
import argparse,hashlib,json,math,shutil
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from sample_box_review import ReviewStore

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.

def match_boxes(boxes,proposals,threshold=.5):
    edges=sorted([(iou(g,p['box_xyxy']),i,j) for i,g in enumerate(boxes) for j,p in enumerate(proposals)],reverse=True)
    gt=set();pred=set()
    for overlap,i,j in edges:
        if overlap>=threshold and i not in gt and j not in pred:gt.add(i);pred.add(j)
    return dict(tp=len(gt),fp=len(proposals)-len(pred),fn=len(boxes)-len(gt))

def verify_export(directory,store):
    value=json.loads((directory/'manifest.json').read_text(encoding='utf-8-sig'))
    approved={sid:r for sid,r in store.data['records'].items() if r['status'] in ('positive','empty')}
    if value['source_review_revision']!=store.data['revision']:raise ValueError('Export revision differs')
    if {s['sample_id'] for s in value['samples']}!=set(approved):raise ValueError('Export sample set differs')
    if value['images']!=len(approved) or len(value['samples'])!=len(approved):raise ValueError('Invalid export counts')
    if any(s['split']!='unassigned' or s['split_group']!=store.samples[s['sample_id']]['split_group'] for s in value['samples']):
        raise ValueError('Export grouping differs from candidate provenance')
    expected_images={sid+'.png' for sid in approved};expected_labels={sid+'.txt' for sid in approved}
    if {p.name for p in (directory/'images').iterdir()}!=expected_images or {p.name for p in (directory/'labels').iterdir()}!=expected_labels:
        raise ValueError('Unexpected or missing export files')
    for sid,r in approved.items():
        if sha(directory/'images'/(sid+'.png'))!=store.samples[sid]['image_sha256']:raise ValueError('Export image changed')
        lines=(directory/'labels'/(sid+'.txt')).read_text().splitlines()
        if len(lines)!=len(r['boxes']):raise ValueError('Export label count differs')
        w,h=store.samples[sid]['image_size']
        for line,(x0,y0,x1,y1) in zip(lines,r['boxes']):
            v=line.split()
            expected=[(x0+x1)/(2*w),(y0+y1)/(2*h),(x1-x0)/w,(y1-y0)/h]
            if len(v)!=5 or v[0]!='0' or any(not math.isfinite(float(x)) or abs(float(x)-y)>5.1e-10 for x,y in zip(v[1:],expected)):
                raise ValueError('Export normalized coordinates differ')
    return dict(directory=str(directory),images=len(approved),revision=value['source_review_revision'],verified=True,training_ready=value['training_ready'])

def contacts(store,rows,out):
    out.mkdir();font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for start in range(0,len(rows),12):
        page=Image.new('RGB',(1440,1020),(22,28,36));draw=ImageDraw.Draw(page)
        for pos,row in enumerate(rows[start:start+12]):
            sid=row['sample_id'];r=store.data['records'][sid];image=Image.open(store.image(sid)).convert('RGB');overlay=ImageDraw.Draw(image)
            for prop in row['proposals']:
                overlay.rectangle(prop['box_xyxy'],outline=(255,160,40),width=2)
            for box in r['boxes']:overlay.rectangle(box,outline=(0,255,255),width=2)
            x=(pos%4)*360;y=(pos//4)*340
            draw.text((x+8,y+5),sid,font=font,fill='white')
            draw.text((x+8,y+28),f"gt={len(r['boxes'])} pred={len(row['proposals'])} bestIoU={row['best_iou']:.2f}",font=font,fill=(220,225,235))
            context=image.copy();context.thumbnail((344,82));page.paste(context,(x+8,y+54))
            if r['boxes']:
                boxes=np.array(r['boxes']);x0,y0=boxes[:,:2].min(axis=0);x1,y1=boxes[:,2:].max(axis=0);pad=max(x1-x0,y1-y0)*.6
                crop=image.crop((max(0,math.floor(x0-pad)),max(0,math.floor(y0-pad)),min(image.width,math.ceil(x1+pad)),min(image.height,math.ceil(y1+pad))))
                crop.thumbnail((344,188));page.paste(crop,(x+8,y+142))
        page.save(out/f'page-{start//12+1:02d}.jpg',quality=94)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pool',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();store=ReviewStore(a.pool);review_hash=sha(store.path);a.output.mkdir(parents=True,exist_ok=False)
    states=store.state();rows=[];widths=[];heights=[];totals=Counter();top1=0;all_boxes=0;unchanged_proposal_boxes=0
    if states['counts']['pending'] or states['counts']['draft']:raise ValueError('Review not complete')
    for sid,sample in store.samples.items():
        r=store.data['records'][sid];store.validate(sid,r)
        if r.get('sample_id')!=sid or r.get('image_sha256')!=sample['image_sha256'] or sha(store.image(sid))!=sample['image_sha256']:raise ValueError('Image/review mismatch')
        with Image.open(store.image(sid)) as image:
            if list(image.size)!=sample['image_size']:raise ValueError('Native dimensions changed')
        boxes=r['boxes'];all_boxes+=len(boxes)
        widths.extend(b[2]-b[0] for b in boxes);heights.extend(b[3]-b[1] for b in boxes)
        draft=json.loads((a.pool/'drafts'/(sid+'.json')).read_text())
        unchanged_proposal_boxes+=sum(any(np.allclose(box,p['box_xyxy'],atol=1e-6,rtol=0) for p in draft['detector_proposals']) for box in boxes)
        props=[v for v in draft['detector_proposals'] if v['confidence']>=.35]
        counts=match_boxes(boxes,props);totals.update(counts)
        best=max((iou(g,p['box_xyxy']) for g in boxes for p in props),default=0.)
        first=max(props,key=lambda p:p['confidence']) if props else None
        top_iou=max((iou(g,first['box_xyxy']) for g in boxes),default=0.) if first else 0.
        top1+=top_iou>=.5
        rows.append(dict(sample_id=sid,status=r['status'],boxes=boxes,proposals=props,best_iou=best,top_score_box_iou=top_iou,counts=counts,source_session=sample['source_session']))
    exports=[]
    for directory in sorted((a.pool/'exports').glob('reviewed-*')):
        value=json.loads((directory/'manifest.json').read_text())
        if value['source_review_revision']==store.data['revision']:exports.append(verify_export(directory,store))
    if not exports:
        created=store.export();exports.append(verify_export(Path(created['directory']),store))
    rows.sort(key=lambda r:(r['counts']['fn']==0 and r['counts']['fp']==0,r['best_iou'],r['sample_id']))
    contacts(store,rows,a.output/'contact')
    n=len(rows);precision=totals['tp']/(totals['tp']+totals['fp']) if totals['tp']+totals['fp'] else None
    recall=totals['tp']/all_boxes if all_boxes else None
    summary=dict(revision=store.data['revision'],review_sha256=review_hash,manifest_sha256=store.manifest_sha,
        counts=states['counts'],boxes=all_boxes,boxes_per_image=dict(Counter(len(r['boxes']) for r in rows)),
        box_width_px=dict(min=min(widths),median=float(np.median(widths)),max=max(widths)) if widths else None,box_height_px=dict(min=min(heights),median=float(np.median(heights)),max=max(heights)) if heights else None,
        reviewed_boxes_equal_to_a_draft=unchanged_proposal_boxes,
        source_sessions=len({r['source_session'] for r in rows}),split_groups=sorted({s['split_group'] for s in store.samples.values()}),
        exports=exports,draft_comparison=dict(confidence_threshold=.35,iou_threshold=.5,**dict(totals),precision=precision,recall=recall,
          top_score_iou50_images=top1,no_iou50_match_images=sum(r['best_iou']<.5 and bool(r['boxes']) for r in rows),
          images_with_unmatched_proposals=sum(r['counts']['fp']>0 for r in rows),
          qualification='Selected soon-to-train pool and cached PC ONNX proposals, not independent test or CAM2 NPU accuracy'),
        camera_accessed=False,training_started=False,review_modified=False,training_ready=False)
    shutil.copy2(store.path,a.output/f'annotations-reviewed-r{store.data["revision"]}.json')
    if sha(store.path)!=review_hash:raise ValueError('User changed annotations during audit; rerun on latest revision')
    (a.output/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
