"""Render rejected research results with full status and sparse manual references.

This module does no inference. Manual references are shown only on labeled
frames; no interpolation or future labels feed into the recorded tracking.
"""
import argparse
import json
from pathlib import Path
import re
import av
import cv2
import numpy as np
from tracking_status_dashboard import StatusDashboard
from render_boundary_comparisons import Video
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['video','upstream','trial','manifest','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--clip-id',type=int,required=True);a=p.parse_args();cv2.setNumThreads(1)
    base=read(a.upstream/'observations.json');rows=read(a.trial/'observations.json');summary=read(a.trial/'summary.json')
    if sha(a.video)!=summary['source_sha256'] or len(base)!=len(rows):raise ValueError('Source mismatch')
    labels={}
    for s in read(a.manifest):
        m=re.fullmatch(r'(?:E-)?C(\d+)-F(\d+)',s['id'])
        if m and int(m[1])==a.clip_id and s['manual_fit_valid']:labels[int(m[2])]=s
    a.output.mkdir(parents=True,exist_ok=False);dashboard=StatusDashboard(base,rows);writer=Video(a.output/'rejected-research-status.mp4');count=0
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            if (i,f.pts,[f.time_base.numerator,f.time_base.denominator])!=(rows[i]['frame'],rows[i]['pts'],rows[i]['time_base']):raise ValueError('Source PTS mismatch')
            image=f.to_ndarray(format='bgr24');manual=labels.get(i)
            if manual:
                e=manual['manual_ellipse'];cv2.ellipse(image,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(255,200,70),2,cv2.LINE_AA)
                cv2.drawMarker(image,tuple(map(round,e['center'])),(255,200,70),cv2.MARKER_CROSS,22,2)
            canvas=dashboard.render(image,i);cv2.rectangle(canvas,(0,0),(1920,62),(22,22,36),-1)
            dashboard.text(canvas,f'REJECTED EXPERIMENT | Clip {a.clip_id} F{i:04d} | {rows[i]["time_s"]:.3f}s | more candidates != verified centers',24,35,.77,(90,100,255))
            if manual:
                error=float(np.linalg.norm(np.asarray(rows[i]['center'])-manual['manual_ellipse']['center'])) if rows[i]['center'] is not None else None
                cv2.rectangle(canvas,(980,535),(1919,620),(27,23,19),-1)
                dashboard.text(canvas,'CYAN: manual reference (this frame only)',980,563,.65,(255,200,70))
                dashboard.text(canvas,f'Trial-to-manual center delta: {error:.3f} px' if error is not None else 'No trial center on this labeled frame',980,595,.65,(90,100,255))
                cv2.imwrite(str(a.output/f'manual-F{i:04d}.jpg'),canvas)
            elif i==651:
                dashboard.text(canvas,'No manual reference on F651; correctness remains unverified.',980,625,.51,(90,100,255))
                cv2.imwrite(str(a.output/'status-F0651.jpg'),canvas)
            writer.push(canvas,rows[i]['time_s'],'full_source_clip');count+=1
    if count!=len(rows):raise ValueError('Incomplete rendering')
    result=dict(export=writer.close(),frames=count,source_sha256=summary['source_sha256'],research_not_adopted=True,manual_labels_used_at_inference=False,manual_reference_frames=sorted(labels),
        input_sha256={str(q):sha(q) for q in [a.video,a.upstream/'observations.json',a.trial/'observations.json',a.manifest]},
        algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['render_recovery_audit.py','tracking_status_dashboard.py']})
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(result['export']),flush=True)


if __name__=='__main__':main()
