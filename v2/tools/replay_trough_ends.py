"""Full-source endcap audit over frozen baseline curves; no ball tracking changes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import av
import cv2
import numpy as np
from trough_end_reference import detect_trough_ends,image_strip_coordinate
from render_boundary_comparisons import Video


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_reference(image,strip,ends):
    marked=image.copy()
    if not strip.get('valid'):return marked
    xx=np.linspace(*strip['x_coverage'],180)
    for key in ['top','bottom']:
        cv2.polylines(marked,[np.column_stack((xx,np.polyval(strip[key]['coefficients'],xx))).round().astype(np.int32)],False,(255,200,60),2,cv2.LINE_AA)
    for key in ['left','right']:
        end=ends.get(key,{})
        if not end.get('valid'):continue
        f=np.linspace(0,1,25);xx=np.polyval(end['x_by_strip_fraction'],f)
        yy=(1-f)*np.polyval(strip['top']['coefficients'],xx)+f*np.polyval(strip['bottom']['coefficients'],xx)
        cv2.polylines(marked,[np.column_stack((xx,yy)).round().astype(np.int32)],False,(50,255,80),3,cv2.LINE_AA)
    return marked


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['video','baseline-dir','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    baseline_path=a.baseline_dir/'observations.json';summary_path=a.baseline_dir/'summary.json'
    baseline=json.loads(baseline_path.read_text(encoding='utf-8'));old_summary=json.loads(summary_path.read_text(encoding='utf-8'))
    if sha(a.video)!=old_summary['source_sha256']:raise ValueError('Video/baseline SHA mismatch')
    writer=Video(a.output/'replay.mp4');rows=[]
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            old=baseline[i]
            if old['frame']!=i or old['pts']!=f.pts or old['time_base']!=[f.time_base.numerator,f.time_base.denominator]:raise ValueError('Source PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);strip=old['reference']
            started=time.perf_counter();ends=detect_trough_ends(gray,strip);elapsed=(time.perf_counter()-started)*1000
            q=image_strip_coordinate(strip,ends,old['center']) if old['center'] is not None else dict(valid=False,reason='no_baseline_center',metric_valid=False)
            row=dict(frame=i,pts=f.pts,time_base=old['time_base'],time_s=old['time_s'],center=old['center'],
                     baseline_reason=old['reason'],end_reference=ends,image_coordinate=q,endcap_processing_ms=elapsed)
            rows.append(row);marked=draw_reference(image,strip,ends)
            if old['center'] is not None:
                e=old['ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,190,255),2,cv2.LINE_AA)
                cv2.drawMarker(marked,tuple(map(round,old['center'])),(0,190,255),cv2.MARKER_CROSS,16,2)
            # Raw scene and enlarged fixed strip share the same source frame.
            out=np.full((1080,1920,3),20,np.uint8)
            out[60:708,:1152]=cv2.resize(marked,(1152,648))
            out[715:1065,60:1260]=cv2.resize(marked[330:750,300:1740],(1200,350))
            lines=[f'Frame {i} | PTS {old["time_s"]:.3f} s','Green: endcap proposals','Blue: frozen side curves',
                   'Orange: unchanged ball baseline',ends['reason'],
                   f'q_image: {q["q_image"]:.5f}' if q['valid'] else 'q_image: unavailable',
                   f'End search: {elapsed:.2f} ms','NOT metric / NOT relative pitch','Source-time replay, not live',
                   'No ball inputs to end detector']
            for n,line in enumerate(lines):cv2.putText(out,line,(1280,100+n*62),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1,cv2.LINE_AA)
            cv2.putText(out,'Independent trough end reference | frozen scale-guided ball baseline',(20,39),cv2.FONT_HERSHEY_SIMPLEX,.85,(230,230,230),1,cv2.LINE_AA)
            writer.push(out,old['time_s'],'full_source_clip')
            if i in [0,207,441,647,710,953]:cv2.imwrite(str(a.output/f'frame-{i:04d}.jpg'),out)
            if i%200==0:print('replayed',i,'end pairs',sum(r['end_reference']['valid'] for r in rows),flush=True)
    if len(rows)!=len(baseline):raise ValueError('Incomplete replay')
    verified=writer.close()
    step=[]
    for first,second in zip(rows,rows[1:]):
        if first['end_reference']['valid'] and second['end_reference']['valid']:
            step.append(max(abs(first['end_reference'][key]['center_x']-second['end_reference'][key]['center_x']) for key in ['left','right']))
    summary=dict(frames=len(rows),end_pair_candidate_frames=sum(r['end_reference']['valid'] for r in rows),
        frozen_ball_candidate_frames=sum(r['center'] is not None for r in rows),image_coordinate_frames=sum(r['image_coordinate']['valid'] for r in rows),
        reasons=dict(Counter(r['end_reference']['reason'] for r in rows)),
        endpoint_failure_reasons=dict(Counter(r['end_reference'].get(k,{}).get('reason','not_searched') for r in rows for k in ['left','right'] if not r['end_reference'].get(k,{}).get('valid'))),
        endcap_processing_p95_ms=float(np.quantile([r['endcap_processing_ms'] for r in rows],.95)),
        timing_scope='CPU endcap search only; frozen side curves; excludes decode, image conversion, detector, side extraction and video encoding',
        adjacent_max_endpoint_step_p95_px=float(np.quantile(step,.95)) if step else None,
        adjacent_max_endpoint_step_max_px=max(step) if step else None,
        step_is_not_accuracy_or_stationary_jitter=True,endpoint_identity_qualified=False,metric_valid=False,
        no_ball_inputs_used=True,baseline_centers_unchanged=all(a['center']==b['center'] for a,b in zip(rows,baseline)),
        source_sha256=old_summary['source_sha256'],baseline_sha256=sha(baseline_path),export=verified,
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['trough_end_reference.py','replay_trough_ends.py']})
    for name,data in [('observations.json',rows),('summary.json',summary)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
