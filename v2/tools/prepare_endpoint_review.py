"""Eight unlabeled endpoint cases for independent silhouette and shadow review."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from prepare_boundary_review import crop_origin,annotated_crop
from replay_bearing_output import sha
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['batch','baseline-root','trial-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    selected={2:[875,947],3:[199,215],5:[663,670,700,971]};samples=[];inputs=[]
    for clip,ids in selected.items():
        source=a.batch/f'clip_{clip}/source.mp4';source_sha=sha(source)
        baseline=read(a.baseline_root/f'clip{clip}/observations.json');trial=read(a.trial_root/f'clip{clip}/observations.json')
        if read(a.trial_root/f'clip{clip}/summary.json')['source_sha256']!=source_sha:raise ValueError('Trial source mismatch')
        coarse=read(a.batch/f'clip_{clip}/coarse/coarse.json');by=defaultdict(list)
        if coarse['video_sha256']!=source_sha:raise ValueError('Coarse source mismatch')
        for r in coarse['frames']:by[r['frame']].append(r)
        requests=defaultdict(list)
        for i in ids:
            cs=proposals(by[i],[350,420,1370,230])
            if len(cs)!=1:raise ValueError('Selected frame lacks unique coarse location')
            origin=crop_origin(cs[0]['center'],320,[1920,1080]);key=f'E-C{clip}-F{i:04d}'
            folder=a.output/'samples'/key;folder.mkdir(parents=True)
            def observation(row):return dict(center=row['center'],support_ellipse=row['ellipse'],support_ring_radius=None,
                center_source='unqualified_current_image_candidate',center_quality='unreviewed')
            sample=dict(id=key,clip=clip,frame=i,time_s=baseline[i]['time_s'],role='calibration_review' if clip<4 else 'evaluation_review',
                selection_reasons=['endpoint_coverage_or_shadow_risk_targeted'],source_sha256=source_sha,
                image_size=[1920,1080],crop=dict(origin=origin,size=[320,320]),features=dict(coarse_center=cs[0]['center']),
                observations=dict(old=observation(baseline[i]['results']['python']),family=observation(trial[i])),
                assets={k:f'samples/{key}/{v}' for k,v in dict(raw='raw.png',before='before.png',after='after.png',context='context.jpg',overlay='comparison.jpg',full='full.png').items()},
                neighbor_frames=dict(before=max(0,i-2),after=min(len(baseline)-1,i+2)))
            samples.append(sample)
            for kind,j in [('raw',i),('before',sample['neighbor_frames']['before']),('after',sample['neighbor_frames']['after'])]:requests[j].append((sample,kind))
        with av.open(str(source)) as video:
            for i,frame in enumerate(video.decode(video=0)):
                if i not in requests:continue
                image=frame.to_ndarray(format='bgr24')
                for sample,kind in requests[i]:
                    x,y=sample['crop']['origin'];folder=a.output/'samples'/sample['id'];patch=image[y:y+320,x:x+320]
                    cv2.imwrite(str(folder/(kind+'.png')),patch)
                    if kind!='raw':continue
                    if frame.pts!=baseline[i]['pts']:raise ValueError('Review source PTS mismatch')
                    cv2.imwrite(str(folder/'full.png'),image);sample['image_sha256']=sha(folder/'full.png')
                    sample['trough_frame']=detect_trough_strip(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
                    context=cv2.resize(image,(960,540));cv2.rectangle(context,(x//2,y//2),((x+320)//2,(y+320)//2),(0,210,255),1)
                    cv2.imwrite(str(folder/'context.jpg'),context)
                    panels=[patch]+[annotated_crop(patch,np.array([x,y]),sample['observations'][name]) for name in ['old','family']]
                    canvas=Image.new('RGB',(960,380),(17,22,30));canvas.paste(Image.fromarray(cv2.cvtColor(np.hstack(panels),cv2.COLOR_BGR2RGB)),(0,60))
                    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
                    for xx,text in [(6,'原图：先独立判断外缘'),(326,'当前基线：未验收候选'),(646,'相对槽位置试验：未审核')]:draw.text((xx,30),text,font=font,fill=(230,230,230))
                    draw.text((6,2),sample['id'],font=font,fill=(255,200,110));cv2.imwrite(str(folder/'comparison.jpg'),cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
        inputs.append(dict(clip=clip,video=str(source),source_sha256=source_sha))
    pack_id='endpoint-review-'+hashlib.sha256(json.dumps([(s['id'],s['source_sha256']) for s in samples]).encode()).hexdigest()[:12]
    pack=dict(format_version=1,pack_id=pack_id,samples=samples,inputs=inputs,split=dict(calibration_clips=[2,3],evaluation_clips=[5],targeted_sampling=True,no_automatic_ground_truth=True),
        observation_aliases=dict(old='current_frozen_baseline',family='experimental_image_chart_recovery'))
    template=Path(__file__).with_name('boundary_review.html').read_text(encoding='utf-8')
    template=template.replace('旧方案','当前基线').replace('边界延续','相对槽位置试验')
    template=template.replace('__PACK_JSON__',json.dumps(pack,ensure_ascii=False).replace('</','<\\/'))
    (a.output/'review.html').write_text(template,encoding='utf-8')
    (a.output/'samples.json').write_text(json.dumps(pack,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    empty=dict(format_version=1,pack_id=pack_id,reviewer='',samples=[dict(id=s['id'],reviewed=False,visibility='unreviewed',old_identity='unreviewed',family_identity='unreviewed',outer_points_full_px=[],notes='') for s in samples])
    (a.output/'annotations.empty.json').write_text(json.dumps(empty,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(pack_id=pack_id,samples=len(samples),calibration=4,evaluation=4,reviewed=0)),flush=True)


if __name__=='__main__':main()
