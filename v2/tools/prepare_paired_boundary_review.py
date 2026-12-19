"""Prepare paired manual calibration and existing-label YOLO control data.

No synthetic pseudo labels and no truth-assisted detector selection. Camera
bearings are candidate estimates; the approximate 13 cm housing measurement
is kept apart from unknown optical-center distance.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import cv2
import av
import numpy as np
from paired_boundary_calibration import PairGeometry,write_frame_features
from prepare_boundary_review import crop_origin
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip
from scene_coarse_association import filter_to_current_strip
from replay_bearing_output import sha

SELECTED=['C2-F0000','C2-F0578','C2-F0766','C2-F0104','C3-F0051','C3-F0083','E-C3-F0199','E-C3-F0215',
          'C4-F0127','C4-F0148','C4-F0635','C5-F0110','C5-F0801','C5-F0953','E-C5-F0670','P-C5-F0651']


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['batch','calibration-manifest','evaluation-manifest','camera-config','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False)
    camera=read(a.camera_config);geometry=PairGeometry(camera);entries={};source_manifests={}
    for path in [a.calibration_manifest,a.evaluation_manifest]:
        source_manifests[str(path)]=sha(path)
        for s in read(path):entries[s['id']]=dict(s,manifest_path=str(path),manifest_sha256=sha(path))
    context=dict(context_id='cam2-motion-20261118-same-mount-focus-user-confirmed-20261120',
        camera_height_unchanged_user_confirmed=True,focus_unchanged_user_confirmed=True,
        camera_extrinsic_pose_qualified=False,per_frame_trough_pitch_rad=None,
        ball_nominal_diameter_m=.010,ball_diameter_measurement_qualified=False,
        optical_center_to_ball_range_m=None,optical_center_to_ball_z_m=None,distance_qualified=False,
        mounting_note=dict(body_front_to_ball_estimate_m=.13,measurement_reference='camera body front, not optical center',kind='user estimate',date='2026-11-20'),
        illumination_context='unmeasured',optics_state_match_user_reported=True,optics_state_match_independently_verified=False)
    requests=defaultdict(set);samples=[];controls=[];inputs=[]
    for key,s in entries.items():
        if s['manual_fit_valid']:requests[int(re.search(r'C(\d+)-F',key)[1])].add(s['base']['frame'])
    requests[5].add(651)
    indexed={(int(re.search(r'C(\d+)-F',k)[1]),s['base']['frame']):(k,s) for k,s in entries.items()}
    selected={(int(re.search(r'C(\d+)-F',k)[1]),int(k.split('-F')[1])):k for k in SELECTED}
    for clip,ids in sorted(requests.items()):
        video=a.batch/f'clip_{clip}/source.mp4';coarse_path=a.batch/f'clip_{clip}/coarse/coarse.json';coarse=read(coarse_path);video_sha=sha(video)
        if video_sha!=coarse['video_sha256']:raise ValueError('Video/coarse mismatch')
        by=defaultdict(list)
        for r in coarse['frames']:by[r['frame']].append(r)
        last_frame=max(by)
        wanted=set(ids)
        for j in ids:wanted.update([max(0,j-2),min(last_frame,j+2)])
        decoded={}
        with av.open(str(video)) as source:
            for i,f in enumerate(source.decode(video=0)):
                if i in wanted:decoded[i]=(f.to_ndarray(format='bgr24'),f.pts,[f.time_base.numerator,f.time_base.denominator])
        for i in sorted(ids):
            image,pts,tb=decoded[i]
            if list(image.shape[1::-1])!=camera['camera']['image_size']:raise ValueError('Camera image-size mismatch')
            if any((r['pts'],r['time_base'])!=(pts,tb) for r in by[i]):raise ValueError('Coarse/source PTS mismatch')
            existing=indexed.get((clip,i));outer=None
            if existing:
                key,s=existing
                if sha(Path(s['image_path']))!=s['image_sha256'] or not np.array_equal(cv2.imread(s['image_path']),image):raise ValueError('Manual image does not match exact source frame')
                if (s['base']['pts'],s['base']['time_base'])!=(pts,tb):raise ValueError('Manual/source PTS mismatch')
                if s['manual_fit_valid']:outer=dict(ellipse=s['manual_ellipse'],provenance=dict(source='previous user outer-edge annotations',id=key,manifest=s['manifest_path'],manifest_sha256=s['manifest_sha256'],image_sha256=s['image_sha256'],physical_reference_qualified=False))
            raw=proposals(by[i],[350,420,1370,230]);ref=detect_trough_strip(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY));kept,gate=filter_to_current_strip(raw,ref)
            # Do not choose the detection nearest a manual center.
            yolo=kept[0] if len(kept)==1 else None
            selection=dict(method='unique_current_side_pair_candidate_no_manual_target_selection',raw_candidates=len(raw),kept_candidates=len(kept),geometry_unknown=gate['geometry_unknown_candidates'])
            if outer is not None:
                controls.append(dict(id=existing[0],clip=clip,frame=i,role='calibration_review' if clip<4 else 'evaluation_review',source_sha256=video_sha,pts=pts,time_base=tb,
                    outer=outer,outer_features=geometry.ellipse(outer['ellipse']),yolo=yolo,yolo_features=geometry.center(yolo['center']) if yolo else None,
                    yolo_to_outer=geometry.residual(yolo['center'],outer['ellipse']['center']) if yolo else None,
                    selection=selection,context=context,weights_sha256=coarse['weights_sha256']))
            if (clip,i) not in selected:continue
            key=selected[(clip,i)];folder=a.output/'samples'/key;folder.mkdir(parents=True)
            display_center=yolo['center'] if yolo else outer['ellipse']['center'] if outer else [1640,535]
            origin=crop_origin(display_center,240,[1920,1080]);x,y=origin
            cv2.imwrite(str(folder/'raw.png'),image[y:y+240,x:x+240]);cv2.imwrite(str(folder/'full.png'),image)
            for name,j in [('before',max(0,i-2)),('after',min(last_frame,i+2))]:
                other=decoded[j][0];cv2.imwrite(str(folder/(name+'.png')),other[y:y+240,x:x+240])
            context_image=cv2.resize(image,(960,540));cv2.rectangle(context_image,(x//2,y//2),((x+240)//2,(y+240)//2),(40,195,255),1)
            cv2.imwrite(str(folder/'context.jpg'),context_image)
            samples.append(dict(id=key,clip=clip,frame=i,role='calibration_review' if clip<4 else 'evaluation_review',source_sha256=video_sha,
                pts=pts,time_base=tb,time_s=float(pts*tb[0]/tb[1]),image_size=[1920,1080],image_sha256=sha(folder/'full.png'),crop=dict(origin=origin,size=[240,240]),
                existing_outer_reference=outer,yolo=yolo,yolo_features=geometry.center(yolo['center']) if yolo else None,
                existing_outer_features=geometry.ellipse(outer['ellipse']) if outer else None,selection=selection,context=context,
                assets={name:f'samples/{key}/{name}.png' for name in ['raw','before','after','full']}|dict(context=f'samples/{key}/context.jpg')))
        inputs.append(dict(clip=clip,video=str(video),source_sha256=video_sha,coarse=str(coarse_path),coarse_sha256=sha(coarse_path),weights_sha256=coarse['weights_sha256']))
    samples.sort(key=lambda s:SELECTED.index(s['id']))
    content=[(s['id'],s['source_sha256'],s['image_sha256']) for s in samples]
    template=Path(__file__).with_name('paired_boundary_review.html').read_text(encoding='utf-8')
    coordinate_convention='same continuous full-image pixel coordinates as previous review; absolute pixel-center alignment unqualified'
    pack_id='paired-boundary-'+hashlib.sha256(json.dumps([content,geometry.fingerprint,context,coordinate_convention,hashlib.sha256(template.encode()).hexdigest()],sort_keys=True).encode()).hexdigest()[:12]
    pack=dict(format_version=1,pack_id=pack_id,samples=samples,inputs=inputs,context=context,camera_model_fingerprint=geometry.fingerprint,
        camera_config=camera,camera_config_sha256=sha(a.camera_config),source_manifests=source_manifests,
        coordinate_convention=coordinate_convention,
        split=dict(calibration_clips=[2,3],evaluation_clips=[4,5],previously_seen_research_material=True),
        calibration_scope='one reported mount/focus condition; optical distance unknown; no distance dependence identified')
    source_names=['prepare_paired_boundary_review.py','paired_boundary_calibration.py','paired_boundary_review.html']
    pack['algorithm_sha256']={n:sha(Path(__file__).parent/n) for n in source_names}
    (a.output/'sources').mkdir()
    for n in source_names:shutil.copyfile(Path(__file__).parent/n,a.output/'sources'/n)
    (a.output/'review.html').write_text(template.replace('__PACK_JSON__',json.dumps(pack,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf-8')
    (a.output/'samples.json').write_text(json.dumps(pack,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (a.output/'yolo-outer-controls.json').write_text(json.dumps(dict(format_version=1,context=context,camera_model_fingerprint=geometry.fingerprint,records=controls,inputs=inputs),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    empty=dict(format_version=1,pack_id=pack_id,reviewer='',samples=[dict(id=s['id'],reviewed=False,outer_mode='reuse' if s['existing_outer_reference'] else 'manual',pseudo_visibility='uncertain',pseudo_kind='uncertain',outer_points_full_px=[],pseudo_points_full_px=[],notes='') for s in samples])
    (a.output/'annotations.empty.json').write_text(json.dumps(empty,indent=2)+'\n',encoding='utf-8')
    write_frame_features(a.output/'frame-features.csv',pack)
    (a.output/'README.md').write_text('# 伪圆／真实外缘配对标定\n\n用浏览器打开review.html。共16帧，15帧有既有人工外缘可复用；F651需要同时标外缘。先独立点伪圆，分散至少8点；不能确认就选未知或多条竞争边界。填写审核人、记录，再导出JSON。浏览器草稿不会自动成为算法输入。\n\nframe-features.csv含源帧、PTS、YOLO及既有外缘的候选角度。伪圆角需完成标注后计算；光心距离仍未知，13cm只是机身前部至球心估计。\n',encoding='utf-8')
    print(json.dumps(dict(pack_id=pack_id,samples=len(samples),existing_outer_references=sum(s['existing_outer_reference'] is not None for s in samples),control_references=len(controls),usable_yolo_controls=sum(r['yolo'] is not None for r in controls),qualified_angles=0,optical_center_distance_m=None)),flush=True)


if __name__=='__main__':main()
