"""Render frozen tracking observations as an explicitly assumed angle reference."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bearing_output import BearingOutput
from render_boundary_comparisons import Video
from replay_bearing_output import sha, timestamp


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load_rows(rows, variant):
    normalized=[]
    for row in rows:
        result=row['results'][variant] if 'results' in row else row
        normalized.append(dict(frame=row['frame'], pts=row['pts'], time_base=row['time_base'],
            center=result['center'], reason=result['reason'], ellipse=result.get('ellipse'),
            prediction_used=result.get('prediction_used', False)))
    if [r['frame'] for r in normalized]!=list(range(len(normalized))):
        raise ValueError('Complete chronological source observations required')
    return normalized


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','observations-dir','camera-config','output-config','assumptions','output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--variant', choices=['python','native_frame'], default='python')
    p.add_argument('--label', default='CAM2')
    p.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    a=p.parse_args()
    cv2.setNumThreads(1)
    rows=load_rows(read(a.observations_dir/'observations.json'), a.variant)
    upstream=read(a.observations_dir/'summary.json')
    source_sha=sha(a.video)
    if len(rows)!=upstream['frames'] or not rows or source_sha!=upstream['source_sha256']:
        raise ValueError('Source hash or observation frame count differs')
    camera=read(a.camera_config); assumptions=read(a.assumptions)
    if assumptions.get('reference_only') is not True or assumptions.get('installation_verified') is not False:
        raise ValueError('This renderer requires explicitly unverified reference assumptions')
    clock=dict(clock_id='video_pts:'+source_sha, timestamp_reference='video_pts', exposure_timestamp_valid=False)
    with av.open(str(a.video)) as source:
        size=[source.streams.video[0].width,source.streams.video[0].height]
    producer=BearingOutput(camera,read(a.output_config),clock,size)
    packets=[]; diagnostics=[]; reference=[]
    for row in rows:
        supported=row['center'] is not None and row['reason']=='provisional_current_boundary'
        packet,debug=producer.process(row['frame'],timestamp(row),row['center'],supported,row['prediction_used'])
        packets.append(packet)
        diagnostics.append(dict(frame_id=row['frame'],source_pts=row['pts'],source_time_base=row['time_base'],
                                upstream_reason=row['reason'],ellipse=row['ellipse'],**debug))
        reference.append(dict(**packet,time_s=packet['timestamp_ns']/1e9,alpha_deg=debug['alpha_deg'],
            center_x_px=row['center'][0] if supported else None,center_y_px=row['center'][1] if supported else None,
            estimate_available=packet['alpha_rad'] is not None,upstream_reason=row['reason']))
    # Numeric estimates are allowed for reference, but must not gain qualification.
    if any(v['angle_valid'] for v in packets):raise ValueError('Reference unexpectedly became qualified')
    available=np.array([v['alpha_rad'] is not None for v in packets])
    if not available.any():raise ValueError('No angles available to render')
    deg=np.array([math.degrees(v['alpha_rad']) if v['alpha_rad'] is not None else np.nan for v in packets])
    times=np.array([v['timestamp_ns']/1e9 for v in packets])
    limit=max(5.,5*math.ceil(float(np.nanmax(np.abs(deg)))/5))
    a.output.mkdir(parents=True,exist_ok=False)
    dump(a.output/'camera-config.json',camera)
    dump(a.output/'output-config.json',read(a.output_config))
    dump(a.output/'assumptions.json',assumptions)
    dump(a.output/'bearing-output.json',dict(session=producer.session(),reference_assumptions=assumptions,frames=packets))
    dump(a.output/'diagnostics.json',diagnostics)
    for name, values in [('bearing-output.csv',packets),('reference.csv',reference)]:
        with (a.output/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    image=Image.new('RGB',(1920,1080),(17,22,30));draw=ImageDraw.Draw(image)
    font=lambda n:ImageFont.truetype(str(a.font),n)
    def text(x,y,value,n=24,color=(225,232,242)):
        draw.text((x,y),value,font=font(n),fill=color)
    text(24,8,'钢球视线角 α · 冻结跟踪基线参考',34)
    text(24,58,'假定：相机垂直向下、槽水平；画面右正，光轴为零',25)
    text(1320,12,a.label,28)
    text(1320,58,'离线原速回放 · 非实时性能测量',22)
    text(1330,110,'有符号平面视线角 α',28)
    text(1330,215,'主输出 rad / 辅助显示 °',23)
    text(1330,310,'球心与当前轮廓 · 原图局部放大',24)
    text(1330,785,'青：本帧候选球心及轮廓',23)
    text(1330,822,'橙：候选内参主点（光轴）',23)
    text(1330,870,'候选内参；绝对角度尚未验收',23,color=(255,200,110))
    text(1330,907,'失锁不保持、不平滑、不预测补帧',23)
    text(1330,944,'时钟：录像 PTS，非曝光时间戳',23)
    text(1330,981,'angle_valid = false',24,color=(255,200,110))
    text(24,830,'α / ° · 全片参考曲线，红线为当前时刻；缺测留空',23)
    base=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
    x0,y0,gw,gh=80,890,1200,150
    def point(t,d):return (round(x0+(t-times[0])/(times[-1]-times[0])*gw),round(y0+gh/2-d/limit*gh/2))
    for value in [-limit,0,limit]:
        yy=point(times[0],value)[1]
        cv2.line(base,(x0,yy),(x0+gw,yy),(65,72,85),1)
        cv2.putText(base,f'{value:+.0f}',(23,yy+7),cv2.FONT_HERSHEY_SIMPLEX,.65,(210,220,230),1,cv2.LINE_AA)
    for i in range(1,len(rows)):
        if available[i-1] and available[i]:
            cv2.line(base,point(times[i-1],deg[i-1]),point(times[i],deg[i]),(210,200,75),1,cv2.LINE_AA)
    for value in np.linspace(times[0],times[-1],5):
        xx=point(value,0)[0]
        cv2.putText(base,f'{value:.1f}s',(xx-20,1068),cv2.FONT_HERSHEY_SIMPLEX,.5,(185,195,205),1,cv2.LINE_AA)
    badges={}
    reason_names={'provisional_current_boundary':'本帧有角度参考（未验收）',
        'trough_width_unavailable':'缺测：槽宽参考不可用','no_unique_coarse_candidate':'缺测：粗检缺失或不唯一',
        'no_scale_supported_current_boundary':'缺测：当前球缘未通过','ambiguous_scale_supported_boundaries':'缺测：球缘候选有歧义'}
    writer=Video(a.output/'angle-reference.mp4')
    image_points=[]; ray_points=[]; count=0
    with av.open(str(a.video)) as source:
        for i,frame in enumerate(source.decode(video=0)):
            if i>=len(rows):raise ValueError('Extra source frame')
            row=rows[i];packet=packets[i];debug=diagnostics[i]
            if frame.pts!=row['pts'] or [frame.time_base.numerator,frame.time_base.denominator]!=row['time_base']:
                raise ValueError('Source observation PTS differs')
            raw=frame.to_ndarray(format='bgr24');marked=raw.copy();out=base.copy()
            principal=tuple(np.rint(producer.bearing.camera.k[:2,2]).astype(int))
            cv2.drawMarker(marked,principal,(40,190,255),cv2.MARKER_CROSS,24,2)
            if packet['alpha_rad'] is not None:
                center=np.array(row['center']);loc=tuple(np.rint(center).astype(int))
                cv2.drawMarker(marked,loc,(255,220,60),cv2.MARKER_CROSS,18,2)
                e=row['ellipse']
                if e is not None:
                    cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(255,220,60),2,cv2.LINE_AA)
                cx,cy=np.clip(np.rint(center).astype(int),[110,110],np.array(size)-111)
                out[365:765,1330:1730]=cv2.resize(marked[cy-110:cy+110,cx-110:cx+110],(400,400))
                ray_points.append(debug['ray_camera']);image_points.append(center)
            else:
                cv2.putText(out,'NO CURRENT CENTER',(1340,545),cv2.FONT_HERSHEY_SIMPLEX,.8,(160,170,190),2,cv2.LINE_AA)
            out[100:820,24:1304]=cv2.resize(marked,(1280,720))
            for y,value,scale in [(205,'--- rad' if not available[i] else f'{packet["alpha_rad"]:+.6f} rad',1.15),
                                  (290,'--- deg' if not available[i] else f'{deg[i]:+.3f} deg',1.15)]:
                cv2.putText(out,value,(1330,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,220,60),2,cv2.LINE_AA)
            reason=row['reason']
            if reason not in badges:
                badge=Image.new('RGB',(565,35),(17,22,30))
                ImageDraw.Draw(badge).text((0,0),reason_names.get(reason,reason),font=font(23),fill=(255,200,110))
                badges[reason]=cv2.cvtColor(np.asarray(badge),cv2.COLOR_RGB2BGR)
            out[1025:1060,1330:1895]=badges[reason]
            cv2.putText(out,f'{a.label} | frame {i:04d} | PTS {times[i]:.3f}s',(42,798),cv2.FONT_HERSHEY_SIMPLEX,.7,(245,245,245),2,cv2.LINE_AA)
            xx=point(times[i],0)[0];cv2.line(out,(xx,y0),(xx,y0+gh),(80,80,250),2)
            if available[i]:cv2.circle(out,point(times[i],deg[i]),4,(255,230,80),-1)
            writer.push(out,float(Fraction(frame.pts)*frame.time_base),'full_source_clip')
            if i in {0,len(rows)//4,len(rows)//2,3*len(rows)//4,len(rows)-1}:
                cv2.imwrite(str(a.output/f'frame_{i:04d}.jpg'),out)
            count+=1
            if count%200==0:print(a.label,'rendered',count,flush=True)
    if count!=len(rows):raise ValueError('Incomplete source video')
    export=writer.close()
    # Independently check rays by forward projection through the recorded lens model.
    projected,_=cv2.projectPoints(np.asarray(ray_points),np.zeros(3),np.zeros(3),producer.bearing.camera.k,producer.bearing.camera.d)
    max_roundtrip=float(np.max(np.linalg.norm(projected.reshape(-1,2)-np.asarray(image_points),axis=1)))
    if max_roundtrip>1e-5:raise ValueError('Ray/pixel forward projection mismatch')
    summary=dict(frames=count,angle_estimates=int(available.sum()),missing_angles=int((~available).sum()),
        estimate_fraction=float(available.mean()),qualified_angles=0,
        alpha_deg_min=float(np.nanmin(deg)),alpha_deg_max=float(np.nanmax(deg)),
        tracking_reasons=dict(Counter(r['reason'] for r in rows)),source_sha256=source_sha,
        baseline_observation_variant=a.variant,coordinates_not_refitted=True,predictions_inserted=False,
        temporal_smoothing=False,angle_axis='camera XZ; right positive; not unsigned total offaxis',
        source_exposure_timestamps_available=False,old_video_optics_match_verified=False,
        installation_verified=False,physical_angle_accuracy_known=False,ray_pixel_roundtrip_max_px=max_roundtrip,
        assumptions=assumptions,export=export,
        input_sha256={str(path):sha(path) for path in [a.video,a.observations_dir/'observations.json',a.observations_dir/'summary.json',a.camera_config,a.output_config,a.assumptions]},
        code_sha256={name:sha(Path(__file__).parent/name) for name in ['render_bearing_reference.py','bearing_output.py','pixel_bearing.py','rail_spatial.py','render_boundary_comparisons.py','replay_bearing_output.py']})
    dump(a.output/'summary.json',summary)
    print(json.dumps({key:summary[key] for key in ['frames','angle_estimates','missing_angles','alpha_deg_min','alpha_deg_max','ray_pixel_roundtrip_max_px']}),flush=True)


if __name__=='__main__':main()
