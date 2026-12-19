"""Render frozen indirect observations without repeating or changing inference."""
import argparse
import json
from pathlib import Path
import av
import cv2
from replay_pseudo_mapping import MappingDashboard
from render_boundary_comparisons import Video
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['video','upstream','run','pairs','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1);read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    base=read(a.upstream/'observations.json');rows=read(a.run/'observations.json');summary=read(a.run/'summary.json')
    if sha(a.video)!=summary['source_sha256'] or len(base)!=len(rows):raise ValueError('Source mismatch')
    manual={r['frame']:r for r in read(a.pairs)['records'] if r['clip']==5 and r['pair_available']}
    a.output.mkdir(parents=True,exist_ok=False);dashboard=MappingDashboard(base,rows);writer=Video(a.output/'pseudo-mapping-status.mp4');count=0
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            if (i,f.pts,[f.time_base.numerator,f.time_base.denominator])!=(rows[i]['frame'],rows[i]['pts'],rows[i]['time_base']):raise ValueError('Source PTS mismatch')
            canvas=dashboard.render_frame(f.to_ndarray(format='bgr24'),i,manual.get(i));writer.push(canvas,rows[i]['time_s'],'full_source_clip');count+=1
            if i in [0,651,670,801,953]:cv2.imwrite(str(a.output/f'status-F{i:04d}.jpg'),canvas)
    if count!=len(rows):raise ValueError('Incomplete render')
    result=dict(export=writer.close(),inference_unchanged=True,measurement_valid=False,angle_valid=False,
        input_sha256={str(q):sha(q) for q in [a.video,a.upstream/'observations.json',a.run/'observations.json',a.pairs]},
        algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['render_pseudo_mapping_audit.py','replay_pseudo_mapping.py','tracking_status_dashboard.py']})
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result['export']),flush=True)


if __name__=='__main__':main()
