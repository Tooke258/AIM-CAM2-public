"""Offline multi-proposal support-circle bearing replay. Missing centers stay missing."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np

from pixel_bearing import PixelBearing
from refine_support_circle import refine_support_circle


def inside(point, rect):
    x,y,w,h=rect
    return x<=point[0]<x+w and y<=point[1]<y+h


def proposals(records, band, size_range=(60,130)):
    low,high=map(float,size_range)
    if not 0<low<high:raise ValueError('Invalid coarse size bounds')
    items=[]
    for row in records:
        for c in row['candidates']:
            x,y,z,w=c['box'];center=[(x+z)/2,(y+w)/2]
            if c['confidence']>=.2 and low<=(z-x+w-y)/2<=high and inside(center,band):
                items.append(c | dict(center=center,setting=row['setting']))
    kept=[]
    for c in sorted(items,key=lambda c:-c['confidence']):
        if all(np.linalg.norm(np.array(c['center'])-v['center'])>16 for v in kept):kept.append(c)
    return kept[:8]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--coarse',type=Path,required=True)
    p.add_argument('--camera-config',type=Path,required=True)
    p.add_argument('--track-band',nargs=4,type=int,required=True)
    p.add_argument('--radius-range',nargs=2,type=int,default=[40,62])
    p.add_argument('--tracking',action='store_true',help='Translate previous ring initialization by current coarse displacement')
    p.add_argument('--diagnostics',action='store_true',help='Record detailed refiner rejection stages')
    p.add_argument('--refiner',choices=('circle','circle_balanced','ellipse','hybrid','guarded','family'),default='circle')
    p.add_argument('--scale-reference',type=Path,help='Independent reviewed scale intervals; required gate when supplied')
    p.add_argument('--scale-context',type=Path,help='Actual optics, crop and rail pose context JSON')
    p.add_argument('--trough-roi',nargs=4,type=int,help='White-trough outer-edge search ROI; independent of ball candidates')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.refiner=='ellipse' and a.tracking:p.error('Ellipse experiment currently uses independent current-image acquisition')
    if bool(a.scale_reference)!=bool(a.scale_context):p.error('Scale reference and actual context must be supplied together')
    if (a.scale_reference or a.trough_roi) and a.refiner!='family':p.error('Scale/trough experiment currently requires family refiner')
    scale_reference=scale_context=None
    if a.scale_reference:
        from boundary_scale_reference import BoundaryScaleReference
        scale_reference=BoundaryScaleReference(json.loads(a.scale_reference.read_text()))
        scale_context=json.loads(a.scale_context.read_text())
        if scale_reference.unit=='local_trough_width' and not a.trough_roi:p.error('Normalized scale requires --trough-roi')
    refine=refine_support_circle
    if a.refiner=='circle_balanced':
        from functools import partial
        refine=partial(refine_support_circle,angular_policy='balanced')
    if a.refiner=='ellipse':
        from refine_support_ellipse import refine_support_ellipse
        refine=refine_support_ellipse
    if a.refiner=='hybrid':
        from refine_support_boundary import refine_support_boundary
        refine=refine_support_boundary
    guarded=None
    if a.refiner=='guarded':
        from support_boundary_tracker import GuardedBoundaryTracker
        guarded=GuardedBoundaryTracker(a.track_band,a.radius_range,a.tracking)
    if a.refiner=='family':
        from boundary_family_tracker import BoundaryFamilyTracker
        guarded=BoundaryFamilyTracker(a.track_band,a.radius_range,a.tracking,scale_reference,scale_context,a.trough_roi)
    if not 4<=a.radius_range[0]<a.radius_range[1]:p.error('Invalid radius range')
    a.output.mkdir(parents=True,exist_ok=False)
    data=json.loads(a.coarse.read_text());config=json.loads(a.camera_config.read_text());bearing=PixelBearing(config)
    if hashlib.sha256(a.video.read_bytes()).hexdigest()!=data['video_sha256']:raise ValueError('Coarse/video source mismatch')
    by_frame={}
    for r in data['frames']:by_frame.setdefault(r['frame'],[]).append(r)
    cv2.setNumThreads(1)
    rows=[];thumbnails=[];thumb_ids=set(np.linspace(0,len(by_frame)-1,8).round().astype(int).tolist());previous=None
    output=av.open(str(a.output/'bearing-overlay.mp4'),'w')
    stream=output.add_stream('libx264',rate=30);stream.width=1280;stream.height=720;stream.pix_fmt='yuv420p'
    stream.options={'crf':'20','preset':'fast'};clock=Fraction(1,90000)
    stream.time_base=clock;stream.codec_context.time_base=clock
    try:
        with av.open(str(a.video)) as source:
            for index,frame in enumerate(source.decode(video=0)):
                entries=by_frame[index]
                if entries[0]['pts']!=frame.pts or entries[0]['time_base']!=[frame.time_base.numerator,frame.time_base.denominator]:
                    raise ValueError('PTS mismatch')
                bgr=frame.to_ndarray(format='bgr24');bearing.camera.validate_frame_size(bgr.shape[1::-1])
                gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                candidates=proposals(entries,a.track_band);valid=[];attempts=[];started=time.perf_counter()
                path='acquire'
                guard_result=None
                if guarded:
                    guard_result=guarded.step(gray,candidates);attempts=guard_result['attempts'];path=guard_result['path']
                    if guard_result['fit']:valid=[(guard_result['fit'],guard_result['chosen'])]
                elif a.tracking and previous and candidates:
                    old_fit,old_coarse=previous
                    c=min(candidates,key=lambda c:np.linalg.norm(np.array(c['center'])-old_coarse['center']))
                    delta=np.array(c['center'])-old_coarse['center']
                    if np.linalg.norm(delta)<=160:
                        seed=np.array(old_fit['center'])+delta
                        diagnostic={}
                        kwargs=dict(diagnostics=diagnostic) if a.diagnostics else {}
                        fit,reason=refine(gray,seed,radius_range=a.radius_range,
                            support_ring_radius=old_fit['candidates'][0]['support_ring_radius'],**kwargs)
                        attempts.append(dict(seed=seed.tolist(),reason=reason,mode='continue',diagnostic=diagnostic))
                        if fit and fit['center'] is not None and inside(fit['center'],a.track_band) and np.linalg.norm(np.array(fit['center'])-c['center'])<=12:
                            valid.append((fit,c));path='continue'
                if not valid and not guarded:
                    path='reacquire' if a.tracking and previous else 'acquire'
                    for c in candidates:
                        diagnostic={}
                        kwargs=dict(diagnostics=diagnostic) if a.diagnostics else {}
                        fit,reason=refine(gray,c['center'],radius_range=a.radius_range,**kwargs)
                        attempts.append(dict(seed=c['center'],reason=reason,mode='acquire',diagnostic=diagnostic))
                        if fit and fit['center'] is not None and inside(fit['center'],a.track_band):valid.append((fit,c))
                fine_ms=(time.perf_counter()-started)*1000
                center=None;chosen=None;fit=None;reason='NO COARSE CANDIDATE' if not candidates else 'NO SUPPORTED '+a.refiner.upper()
                if valid:
                    fit,chosen=valid[0];center=fit['center'];reason='SUPPORTED '+a.refiner.upper()
                    if any(np.linalg.norm(np.array(v[0]['center'])-center)>2 for v in valid[1:]):
                        center=None;reason='AMBIGUOUS CENTERS'
                if scale_reference is not None and center is None and candidates:reason='NO SCALE-QUALIFIED BOUNDARY'
                angles=bearing.estimate(center)
                previous=(fit,chosen) if center is not None else None
                coarse_angles=bearing.estimate(candidates[0]['center'] if len(candidates)==1 else None)
                row=dict(frame=index,time_s=entries[0]['time_s'],pts=frame.pts,
                         time_base=entries[0]['time_base'],center=center,center_supported=center is not None,
                         center_source=fit.get('center_source','current_frame_support_'+a.refiner) if center is not None else None,
                         tracking_path=path,coarse_bearing=coarse_angles,
                         fine_reason=reason,coarse_candidates=candidates,attempts=attempts,
                         refinement_ms=fine_ms,support_radius_valid=False,exposure_timestamp_valid=False,
                         support_ring_radius=fit['candidates'][0]['support_ring_radius'] if center is not None else None,
                         support_ellipse=fit.get('ellipse') if center is not None else None,
                         center_quality=fit.get('center_quality','experimental_boundary') if center is not None else None,
                         boundary_status=fit.get('boundary_status','unverified_image_boundary') if center is not None else None,
                         scale_consistent=fit.get('scale_consistent',False) if center is not None else False,
                         scale_check=fit.get('scale_check') if center is not None else None,
                         measurement_valid=False,
                         trough_frame=getattr(guarded,'trough_frame',None),
                         existing_circle_supported=guard_result['existing_circle_supported'] if guard_result else None,
                         recovery_supported=guard_result['recovery_supported'] if guard_result else None,
                         source_changed=guard_result['source_changed'] if guard_result else None,
                         **angles)
                rows.append(row)
                for c in candidates:
                    x,y,z,w=map(round,c['box']);cv2.rectangle(bgr,(x,y),(z,w),(230,130,30),1)
                x,y,w,h=a.track_band;cv2.rectangle(bgr,(x,y),(x+w,y+h),(130,130,130),1)
                cv2.rectangle(bgr,(0,0),(1920,155),(20,20,20),-1)
                cv2.putText(bgr,'ESTIMATED BEARINGS | UNCALIBRATED | no missing-frame fill',(20,40),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,210,255),2,cv2.LINE_AA)
                label=f't={row["time_s"]:.3f}s | frame {index} | {reason}'
                if row['center_quality']=='provisional_recovery':label=f't={row["time_s"]:.3f}s | frame {index} | RECOVERY CANDIDATE'
                if scale_reference is not None:label+=' | SCALE GATE'
                cv2.putText(bgr,label,(20,82),cv2.FONT_HERSHEY_SIMPLEX,.8,(235,235,235),2,cv2.LINE_AA)
                if center is not None:
                    marker=(0,170,255) if row['center_quality']=='provisional_recovery' else (40,255,40)
                    cv2.drawMarker(bgr,tuple(map(round,center)),marker,cv2.MARKER_CROSS,24,2)
                    if row['support_ellipse']:
                        e=row['support_ellipse'];cv2.ellipse(bgr,tuple(map(tuple,[e['center'],e['diameters']]))+(e['angle_deg'],),(0,220,255),1,cv2.LINE_AA)
                    else:cv2.circle(bgr,tuple(map(round,center)),round(row['support_ring_radius']),(0,220,255),1,cv2.LINE_AA)
                    label=f'alpha_x={row["alpha_x_deg"]:+.2f} deg | beta_y={row["beta_y_deg"]:+.2f} deg | off-axis alpha={row["alpha_offaxis_deg"]:.2f} deg'
                elif coarse_angles['estimate_available']:
                    label=f'COARSE ONLY: alpha_x={coarse_angles["alpha_x_deg"]:+.2f} deg | off-axis={coarse_angles["alpha_offaxis_deg"]:.2f} deg'
                else:label='alpha_x=--- | beta_y=--- | off-axis alpha=---'
                cv2.putText(bgr,label,(20,125),cv2.FONT_HERSHEY_SIMPLEX,.85,(235,235,235),2,cv2.LINE_AA)
                if index in thumb_ids:thumbnails.append(cv2.resize(bgr,(640,360)))
                image=av.VideoFrame.from_ndarray(cv2.resize(bgr,(1280,720)),format='bgr24')
                image.time_base=clock;image.pts=round(row['time_s']*90000)
                for packet in stream.encode(image):output.mux(packet)
                if index%150==0:print('Refined',index,'supported',sum(r['center_supported'] for r in rows),flush=True)
        for packet in stream.encode():output.mux(packet)
    finally:output.close()
    if len(rows)!=len(by_frame):raise ValueError('Incomplete replay')
    accepted=[r for r in rows if r['center_supported']]
    longest=run=0
    for r in rows:
        run=0 if r['center_supported'] else run+1;longest=max(longest,run)
    summary=dict(frames=len(rows),supported_center_candidates=len(accepted),angle_estimates=len(accepted),
                 calibrated_angles=sum(r['angle_calibrated_valid'] for r in rows),
                 reasons=dict(Counter(r['fine_reason'] for r in rows)),longest_missing_run_frames=longest,
                 alpha_x_range_deg=[min(r['alpha_x_deg'] for r in accepted),max(r['alpha_x_deg'] for r in accepted)] if accepted else None,
                 offaxis_range_deg=[min(r['alpha_offaxis_deg'] for r in accepted),max(r['alpha_offaxis_deg'] for r in accepted)] if accepted else None,
                 radius_range=a.radius_range,track_band=a.track_band,independent_acquisition=not a.tracking,
                 tracking=a.tracking,coarse_translation_gate_px=160,
                 refiner=a.refiner,detailed_diagnostics=a.diagnostics,
                 scale_reference=str(a.scale_reference) if a.scale_reference else None,
                 scale_context=scale_context,trough_roi=a.trough_roi,
                 scale_consistent_candidates=sum(r['scale_consistent'] for r in rows),
                 physically_valid_measurements=0,
                 existing_circle_observations=sum(r['existing_circle_supported'] is True for r in rows),
                 recovery_observations=sum(r['recovery_supported'] is True for r in rows),
                 circle_initialization='template_translation_then_current_ellipse' if a.refiner=='family' else 'previous_center_then_coarse_translation' if guarded else 'coarse_translation',
                 existing_circle_radius_range=[40,62] if a.refiner=='guarded' else None,
                 center_sources=dict(Counter(r['center_source'] for r in rows if r['center_supported'])),
                 coarse_only_angle_estimates=sum(not r['center_supported'] and r['coarse_bearing']['estimate_available'] for r in rows),
                 model=config,source_sha256=data['video_sha256'],no_absolute_angle_truth=True,
                 refinement_p95_ms=float(np.quantile([r['refinement_ms'] for r in rows],.95)),
                 device='PC CPU refinement, CUDA detector in separate pass',online_latency_measured=False,
                 timestamp_reference='MP4 video PTS, not sensor exposure',overlay_has_source_audio=False)
    (a.output/'bearing.json').write_text(json.dumps(dict(summary=summary,frames=rows),indent=2,allow_nan=False)+'\n')
    with (a.output/'bearing.csv').open('w',newline='') as f:
        fields=['frame','time_s','pts','time_base_num','time_base_den','center_supported','center_x','center_y',
                'alpha_x_deg','beta_y_deg','alpha_offaxis_deg','angle_calibrated_valid','fine_reason',
                'support_radius_valid','exposure_timestamp_valid','tracking_path',
                'coarse_alpha_x_deg','coarse_beta_y_deg','coarse_alpha_offaxis_deg',
                'center_source','center_quality','existing_circle_supported','recovery_supported','source_changed',
                'scale_consistent','measurement_valid']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            writer.writerow({k:r[k] for k in fields if k in r}|dict(time_base_num=r['time_base'][0],time_base_den=r['time_base'][1],center_x=r['center'][0] if r['center'] else None,center_y=r['center'][1] if r['center'] else None,
                coarse_alpha_x_deg=r['coarse_bearing']['alpha_x_deg'],coarse_beta_y_deg=r['coarse_bearing']['beta_y_deg'],coarse_alpha_offaxis_deg=r['coarse_bearing']['alpha_offaxis_deg']))
    if thumbnails:cv2.imwrite(str(a.output/'review-contact.jpg'),np.vstack([np.hstack(thumbnails[i:i+2]) for i in range(0,len(thumbnails),2)]))
    print(json.dumps({k:v for k,v in summary.items() if k!='model'}),flush=True)


if __name__=='__main__':
    main()
