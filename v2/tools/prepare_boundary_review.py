"""Select a targeted, unlabeled human-review pack; never infer silhouette truth."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_origin(center,size,image_size):
    return np.clip(np.rint(center).astype(int)-size//2,[0,0],np.asarray(image_size)-size).astype(int).tolist()


def read_clip(batch,measurements,clip):
    root=batch/f'clip_{clip}';paths={name:root/(('guarded-bounded' if name=='old' else 'family-development') if clip<4 else ('guarded-validation' if name=='old' else 'family-validation'))/'bearing.json' for name in ['old','family']}
    tracks={k:json.loads(p.read_text())['frames'] for k,p in paths.items()}
    measures=json.loads((measurements/f'clip{clip}_measurements.json').read_text())
    if len(tracks['old'])!=len(tracks['family']) or len(measures)!=len(tracks['old']):raise ValueError('Input frame counts differ')
    features=[];last=np.array([960.,540.]);previous=None
    with av.open(str(root/'source.mp4')) as source:
        for i,f in enumerate(source.decode(video=0)):
            old,new=tracks['old'][i],tracks['family'][i]
            if (old['pts'],old['time_base'])!=(f.pts,[f.time_base.numerator,f.time_base.denominator]) or (new['pts'],new['time_base'])!=(old['pts'],old['time_base']):raise ValueError('Source PTS mismatch')
            cs=old['coarse_candidates'];center=np.asarray(cs[0]['center']) if cs else last
            speed=None
            if previous is not None and cs and previous[2]:speed=float(np.linalg.norm(center-previous[0])/(old['time_s']-previous[1]))
            gray=f.to_ndarray(format='gray');x,y=crop_origin(center,192,[f.width,f.height]);patch=gray[y:y+192,x:x+192]
            focus=float(cv2.Laplacian(patch,cv2.CV_32F).var());difference=None
            if old['center'] and new['center']:difference=float(np.linalg.norm(np.asarray(old['center'])-new['center']))
            ratio=measures[i]['family']['diameter_to_width_ratio']
            features.append(dict(frame=i,time_s=old['time_s'],coarse_center=center.tolist(),coarse_count=len(cs),
                crop_location_source='current_coarse' if cs else 'last_coarse_display_only',focus_proxy=focus,
                apparent_coarse_speed_px_s=speed,method_center_difference_px=difference,family_width_ratio=ratio))
            previous=(center,old['time_s'],bool(cs));last=center
    return paths,tracks,measures,features


def select_samples(features,clip):
    selected=[];reasons={}
    def add(frame,reason,force=False):
        f=features[frame]
        if frame in reasons:reasons[frame].append(reason);return
        if not force and any(abs(f['time_s']-features[j]['time_s'])<.3 for j in selected):return
        selected.append(frame);reasons[frame]=[reason]
    if clip==2:
        add(0,'prior_scale_evidence_pair',True);add(207,'prior_scale_evidence_pair',True)
    if clip==5:add(207,'comparison_video_review_anchor',True)
    if clip==3:add(180,'motion_blur_inspection_anchor',True)
    for low,high in [(400,650),(650,900),(900,1150),(1150,1400),(1400,1710)]:
        pool=[f for f in features if f['coarse_count']==1 and low<=f['coarse_center'][0]<high]
        # Sharpness and apparent coarse stability only prioritize review candidates.
        # Neither score provides a label or a center-accuracy estimate.
        pool.sort(key=lambda f: f['focus_proxy']/(1+(f['apparent_coarse_speed_px_s'] or 0)/100),reverse=True)
        for f in pool:
            before=len(selected);add(f['frame'],f'spatial_bin_{low}_{high}')
            if len(selected)>before or f['frame'] in reasons:break
    categories=[('center_disagreement',lambda f: f['method_center_difference_px'] or -1),
                ('high_apparent_image_motion',lambda f:f['apparent_coarse_speed_px_s'] or -1),
                ('low_scale_candidate',lambda f:-(f['family_width_ratio'] if f['family_width_ratio'] is not None else 10))]
    for reason,key in categories:
        if len(selected)>=8:break
        for f in sorted(features,key=key,reverse=True):
            before=len(selected);add(f['frame'],reason)
            if len(selected)>before:break
    if len(selected)<8:
        for i in np.linspace(0,len(features)-1,24).round().astype(int):
            add(int(i),'time_coverage')
            if len(selected)>=8:break
    return [(i,reasons[i]) for i in sorted(selected)]


def annotated_crop(image,origin,row):
    out=image.copy()
    if row['center']:
        e=row['support_ellipse'] or dict(center=row['center'],diameters=[2*row['support_ring_radius']]*2,angle_deg=0.)
        cv2.ellipse(out,(tuple(np.asarray(e['center'])-origin),tuple(e['diameters']),e['angle_deg']),(0,190,255),1,cv2.LINE_AA)
        cv2.drawMarker(out,tuple(map(round,np.asarray(row['center'])-origin)),(255,220,60),cv2.MARKER_CROSS,12,1)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--measurements',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msyh.ttc'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1);samples=[];inputs=[];cards=[];counts={}
    for clip in [2,3,4,5]:
        paths,tracks,measures,features=read_clip(a.batch,a.measurements,clip);chosen=select_samples(features,clip)
        counts[clip]=len(chosen);source=a.batch/f'clip_{clip}'/'source.mp4';source_sha=sha(source)
        inputs.append(dict(clip=clip,source=str(source),sha256=source_sha,observations={k:dict(path=str(p),sha256=sha(p)) for k,p in paths.items()}))
        by_frame={};clip_cards=[]
        for i,reasons in chosen:
            f=features[i];sample_id=f'C{clip}-F{i:04d}';folder=a.output/'samples'/sample_id;folder.mkdir(parents=True)
            origin=crop_origin(f['coarse_center'],320,[1920,1080]);role='calibration_review' if clip<4 else 'evaluation_review'
            sample=dict(id=sample_id,clip=clip,frame=i,time_s=f['time_s'],role=role,selection_reasons=reasons,source_sha256=source_sha,
                image_size=[1920,1080],crop=dict(origin=origin,size=[320,320]),features=f,
                trough_frame=measures[i]['trough_frame'],observations={k:tracks[k][i] for k in ['old','family']},
                assets={k:f'samples/{sample_id}/{v}' for k,v in dict(raw='raw.png',context='context.jpg',overlay='comparison.jpg',before='before.png',after='after.png').items()},
                neighbor_frames=dict(before=max(0,i-2),after=min(len(features)-1,i+2)))
            # Keep only displayed observation fields, not an algorithm's proposal log.
            fields=['center','support_ellipse','support_ring_radius','center_source','center_quality']
            sample['observations']={k:{name:r[name] for name in fields} for k,r in sample['observations'].items()}
            samples.append(sample)
            for offset,j in [('raw',i),('before',sample['neighbor_frames']['before']),('after',sample['neighbor_frames']['after'])]:
                by_frame.setdefault(j,[]).append((sample,offset))
        with av.open(str(source)) as container:
            for i,frame in enumerate(container.decode(video=0)):
                if i not in by_frame:continue
                image=frame.to_ndarray(format='bgr24')
                for sample,kind in by_frame[i]:
                    x,y=sample['crop']['origin'];patch=image[y:y+320,x:x+320].copy();folder=a.output/'samples'/sample['id']
                    cv2.imwrite(str(folder/(kind+'.png')),patch)
                    if kind!='raw':continue
                    cv2.imwrite(str(folder/'full.png'),image)
                    sample['assets']['full']=f'samples/{sample["id"]}/full.png'
                    context=cv2.resize(image,(960,540));cv2.rectangle(context,(x//2,y//2),((x+320)//2,(y+320)//2),(0,210,255),1)
                    cv2.imwrite(str(folder/'context.jpg'),context)
                    panels=[patch]+[annotated_crop(patch,np.asarray([x,y]),tracks[k][i]) for k in ['old','family']]
                    tile=np.zeros((400,960,3),np.uint8);tile[80:]=np.hstack(panels)
                    pil=Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
                    font=ImageFont.truetype(str(a.font),21)
                    for xx,label in [(8,'原图：无算法标记'),(328,'旧方案：候选'),(648,'边界延续：候选')]:draw.text((xx,48),label,font=font,fill=(240,240,240))
                    draw.text((8,6),f'{sample["id"]}  {sample["time_s"]:.3f}s  '+('建表待审' if clip<4 else '验证待审'),font=font,fill=(255,210,100))
                    tile=cv2.cvtColor(np.asarray(pil),cv2.COLOR_RGB2BGR);cv2.imwrite(str(folder/'comparison.jpg'),tile)
                    clip_cards.append((sample['frame'],tile))
        sheet=np.vstack([v for _,v in sorted(clip_cards)])
        cv2.imwrite(str(a.output/f'clip{clip}_contact.jpg'),sheet)
        print(f'clip {clip}: selected {len(chosen)} unlabeled frames',flush=True)
    split=dict(calibration_clips=[2,3],evaluation_clips=[4,5],split_unit='whole video',targeted_sampling=True,
               not_representative_accuracy_sample=True,no_automatic_ground_truth=True,real_scale_reference_qualified=False)
    pack_id='boundary-review-'+hashlib.sha256(json.dumps([(s['id'],s['source_sha256']) for s in samples]).encode()).hexdigest()[:12]
    pack=dict(format_version=1,pack_id=pack_id,samples=samples,inputs=inputs,split=split)
    (a.output/'samples.json').write_text(json.dumps(pack,indent=2,allow_nan=False)+'\n')
    annotations=dict(format_version=1,pack_id=pack_id,reviewer='',samples=[dict(id=s['id'],reviewed=False,visibility='unreviewed',
        old_identity='unreviewed',family_identity='unreviewed',outer_points_full_px=[],notes='') for s in samples])
    (a.output/'annotations.empty.json').write_text(json.dumps(annotations,indent=2)+'\n')
    template=Path(__file__).with_name('boundary_review.html').read_text(encoding='utf-8')
    (a.output/'review.html').write_text(template.replace('__PACK_JSON__',json.dumps(pack,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')
    shutil.copy2(Path(__file__),a.output/Path(__file__).name)
    summary=dict(pack_id=pack_id,samples=len(samples),per_clip=counts,calibration_samples=sum(s['role']=='calibration_review' for s in samples),
                 evaluation_samples=sum(s['role']=='evaluation_review' for s in samples),reviewed_samples=0,qualified_scale_knots=0,split=split)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
