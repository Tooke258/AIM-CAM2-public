"""Offline chronological replay of frozen scale search with new independent trough curves."""
import argparse
from collections import Counter
import hashlib
from functools import partial
import json
from pathlib import Path
import time
import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from render_boundary_comparisons import Video
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip
from trough_width_reference import local_trough_width
from scale_guided_boundary import refine_scale_guided
from observation_association import associate_candidates
from tracking_cpu_native import NativeTrackingCircle,NativeTrackingFrame


def curves(image,frame,color):
    if not frame.get('valid'):return
    intervals=frame.get('x_support_intervals',[frame['x_coverage']])
    for lo,hi in intervals:
        xx=np.linspace(lo,hi,140)
        for key in ['top','bottom']:
            points=np.column_stack((xx,np.polyval(frame[key]['coefficients'],xx))).round().astype(np.int32)
            cv2.polylines(image,[points],False,color,2,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',type=Path,required=True);p.add_argument('--coarse',type=Path,required=True)
    p.add_argument('--old-measurements',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--associate-coarse',action='store_true');p.add_argument('--adaptive-radius',action='store_true')
    p.add_argument('--circle-gradient',choices=['absolute','outward'],default='absolute',help='Outward is experimental; keep baseline absolute unless explicitly comparing')
    p.add_argument('--seed-policy',choices=['coarse','image_lattice'],default='coarse',help='Fixed image lattice is experimental')
    native_args=p.add_mutually_exclusive_group()
    native_args.add_argument('--native-circle-library',type=Path,help='Explicit CPU circle backend; ellipse/gates remain Python')
    native_args.add_argument('--native-search-library',type=Path,help='Full circle/ellipse multi-seed CPU search, one native call')
    p.add_argument('--native-dll-dir',type=Path,action='append',default=[])
    p.add_argument('--coarse-size-range',nargs=2,type=float,default=[60,130]);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    data=json.loads(a.coarse.read_text(encoding='utf-8'));model=json.loads(a.model.read_text(encoding='utf-8'));old=json.loads(a.old_measurements.read_text(encoding='utf-8'))
    circle_refiner=NativeTrackingCircle(a.native_circle_library,a.native_dll_dir) if a.native_circle_library else None
    search_refiner=NativeTrackingFrame(a.native_search_library,a.native_dll_dir) if a.native_search_library else partial(refine_scale_guided,circle_refiner=circle_refiner)
    native_backend=search_refiner if a.native_search_library else circle_refiner
    old_references=[row.get('trough_frame',row.get('reference')) for row in old]
    if any(ref is None for ref in old_references):raise ValueError('Overlay observations lack a trough reference')
    video_sha=hashlib.sha256(a.video.read_bytes()).hexdigest()
    if video_sha!=data['video_sha256']:raise ValueError('Source/coarse SHA mismatch')
    by={}
    for r in data['frames']:by.setdefault(r['frame'],[]).append(r)
    canvas=Image.new('RGB',(1920,1080),(17,22,30));draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',25)
    draw.text((20,5),'槽体参考改进 · 全片离线回放',font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',32),fill=(240,240,240))
    for pos,text in [((1310,8),'按原录像时间播放；非实时运算录屏'),((1310,65),'当前帧原图＋试验候选'),((1310,635),'本帧状态'),((1310,717),'局部槽宽 / px'),((1310,797),'候选长短轴 / px'),((1310,877),'参考提取＋搜索耗时 / ms'),((1310,974),'绿：新槽边   橙：旧槽边'),((1310,1016),'青：候选；未完成物理标定')]:draw.text(pos,text,font=font,fill=(230,230,230))
    base=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR);badges={};rows=[];last=np.array([960.,540.]);writer=Video(a.output/'replay.mp4')
    reason_text={'provisional_current_boundary':'试验候选：身份尚待复核','trough_width_unavailable':'槽宽缺测：不输出位置','no_scale_supported_current_boundary':'当前边缘未通过','ambiguous_scale_supported_boundaries':'边界歧义：拒绝输出','no_unique_coarse_candidate':'粗检为空或不唯一','unsupported_scale_for_refiner':'尺度超出细化支持范围',
                 'no_coarse_candidate':'粗检缺失','unresolved_coarse_association':'粗框关联未解：拒绝输出','no_supported_coarse_association':'多粗框均未通过','multiple_supported_objects':'多个独立对象：拒绝输出'}
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            entries=by[i]
            if entries[0]['pts']!=f.pts or entries[0]['time_base']!=[f.time_base.numerator,f.time_base.denominator]:raise ValueError('PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);cs=proposals(entries,[350,420,1370,230],a.coarse_size_range);start=time.perf_counter()
            reference=detect_trough_strip(gray);fit=None;diagnostic=dict(reason='no_unique_coarse_candidate')
            if a.associate_coarse:
                if cs:last=np.asarray(cs[0]['center'])
                fit,diagnostic=associate_candidates(gray,cs,reference,model,adaptive_radius=a.adaptive_radius,
                    refiner=partial(search_refiner,circle_gradient=a.circle_gradient,seed_policy=a.seed_policy))
            elif len(cs)==1:
                last=np.asarray(cs[0]['center']);width=local_trough_width(reference,last)
                hint=width*float(np.sqrt(np.prod(model['normalized_diameter_median'])))/2 if width is not None else None
                if not a.adaptive_radius and hint is not None and not 32<=hint<=62:diagnostic=dict(reason='unsupported_scale_for_refiner')
                else:fit,diagnostic=search_refiner(gray,last,reference,model,adaptive_radius=a.adaptive_radius,circle_gradient=a.circle_gradient,seed_policy=a.seed_policy)
            elapsed=(time.perf_counter()-start)*1000
            row=dict(frame=i,time_s=entries[0]['time_s'],pts=f.pts,time_base=entries[0]['time_base'],reference=reference,
                center=fit['center'] if fit else None,ellipse=fit['ellipse'] if fit else None,reason=diagnostic['reason'],core_processing_ms=elapsed,
                geometry_family=fit['geometry_family'] if fit else None,measurement_valid=False,
                coarse_association=diagnostic.get('coarse_attempts'))
            rows.append(row);marked=image.copy();curves(marked,old_references[i],(0,170,255));curves(marked,reference,(80,255,80))
            if fit:
                e=fit['ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(255,220,40),2,cv2.LINE_AA)
                cv2.drawMarker(marked,tuple(map(round,fit['center'])),(255,220,40),cv2.MARKER_CROSS,20,2)
            out=base.copy();out[60:780,:1280]=cv2.resize(marked,(1280,720));out[780:1080,126:1154]=cv2.resize(marked[330:750,300:1740],(1028,300))
            cx,cy=np.clip(np.rint(last).astype(int),[112,112],[1807,967]);out[110:590,1310:1790]=cv2.resize(marked[cy-112:cy+112,cx-112:cx+112],(480,480))
            reason=row['reason']
            if reason not in badges:
                badge=Image.new('RGB',(600,45),(17,22,30));ImageDraw.Draw(badge).text((0,0),reason_text[reason],font=font,fill=(255,205,110));badges[reason]=cv2.cvtColor(np.asarray(badge),cv2.COLOR_RGB2BGR)
            out[670:715,1310:1910]=badges[reason]
            width=local_trough_width(reference,fit['center'] if fit else last)
            for y,text in [(770,'---' if width is None else f'{width:.2f}'),(850,'---' if not fit else ' / '.join(f'{v:.1f}' for v in sorted(fit['ellipse']['diameters'],reverse=True))),(930,f'{elapsed:.1f}')]:cv2.putText(out,text,(1310,y),cv2.FONT_HERSHEY_SIMPLEX,1.05,(235,235,235),2,cv2.LINE_AA)
            cv2.putText(out,f'frame {i} | source PTS {row["time_s"]:.3f}s',(770,41),cv2.FONT_HERSHEY_SIMPLEX,.72,(235,235,235),1,cv2.LINE_AA)
            writer.push(out,row['time_s'],'full_source_clip')
            if i in [0,110,207,441,953]:cv2.imwrite(str(a.output/f'frame_{i:04d}.jpg'),out)
            if i%100==0:print('replayed',i,'candidates',sum(r['center'] is not None for r in rows),flush=True)
    if len(rows)!=len(by) or len(rows)!=len(old):raise ValueError('Incomplete chronological replay')
    verified=writer.close();summary=dict(frames=len(rows),candidate_frames=sum(r['center'] is not None for r in rows),
        independent_reference_frames=sum(r['reference']['valid'] for r in rows),reasons=dict(Counter(r['reason'] for r in rows)),
        core_p95_ms=float(np.quantile([r['core_processing_ms'] for r in rows],.95)),timing_scope='CPU reference plus scale-guided search; excludes camera, transport, decode, cached detector inference and encoding',
        source_sha256=video_sha,model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),full_video_accuracy_unknown=True,
        measurement_valid=False,source_exposure_timestamps_available=False,export=verified,
        associate_coarse=a.associate_coarse,adaptive_radius=a.adaptive_radius,coarse_size_range=a.coarse_size_range,circle_gradient=a.circle_gradient,seed_policy=a.seed_policy,
        native_circle_backend=bool(circle_refiner),native_search_backend=bool(a.native_search_library),
        native_opencv=native_backend.opencv_version if native_backend else None,
        native_library_sha256=hashlib.sha256((a.native_search_library or a.native_circle_library).read_bytes()).hexdigest() if native_backend else None,
        overlay_reference_sha256=hashlib.sha256(a.old_measurements.read_bytes()).hexdigest())
    (a.output/'observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
