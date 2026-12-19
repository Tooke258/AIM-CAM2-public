"""Focused current-image association audit; added observations are not accuracy labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import av
import cv2
import numpy as np
from observation_association import associate_candidates
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['video','coarse','model','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    coarse=json.loads(a.coarse.read_text(encoding='utf-8'));model=json.loads(a.model.read_text(encoding='utf-8'))
    if sha(a.video)!=coarse['video_sha256']:raise ValueError('Source/coarse SHA mismatch')
    by={}
    for r in coarse['frames']:by.setdefault(r['frame'],[]).append(r)
    target={i:proposals(rows,[350,420,1370,230]) for i,rows in by.items()}
    target={i:cs for i,cs in target.items() if len(cs)>1};rows=[];panels=[]
    with av.open(str(a.video)) as source:
        decoded=0
        for i,f in enumerate(source.decode(video=0)):
            decoded+=1
            entries=by[i]
            if entries[0]['pts']!=f.pts or entries[0]['time_base']!=[f.time_base.numerator,f.time_base.denominator]:raise ValueError('PTS mismatch')
            if i not in target:continue
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            reference=detect_trough_strip(gray)
            fit,debug=associate_candidates(gray,target[i],reference,model)
            rows.append(dict(frame=i,time_s=entries[0]['time_s'],coarse_candidates=target[i],diagnostic=debug,
                             center=fit['center'] if fit else None,ellipse=fit['ellipse'] if fit else None))
            if fit:
                cx,cy=np.rint(fit['center']).astype(int)
                for marked in [False,True]:
                    display=image.copy()
                    if marked:
                        e=fit['ellipse'];cv2.ellipse(display,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,255,255),1,cv2.LINE_AA)
                        cv2.drawMarker(display,(cx,cy),(0,255,255),cv2.MARKER_CROSS,10,1)
                    crop=display[max(0,cy-90):cy+90,max(0,cx-90):cx+90]
                    tile=cv2.resize(crop,(240,240));cv2.putText(tile,f'F{i} '+('fit' if marked else 'raw'),(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1,cv2.LINE_AA)
                    panels.append(tile)
            if len(rows)%25==0:print('audited',len(rows),'of',len(target),flush=True)
    if decoded!=len(by) or len(rows)!=len(target):raise ValueError('Incomplete audit')
    sheets=[]
    for start in range(0,len(panels),24):
        canvas=np.full((4*240,6*240,3),20,np.uint8)
        for n,tile in enumerate(panels[start:start+24]):canvas[(n//6)*240:(n//6+1)*240,(n%6)*240:(n%6+1)*240]=tile
        name=f'added-observations-{start//24+1:02d}.jpg';cv2.imwrite(str(a.output/name),canvas);sheets.append(name)
    summary=dict(decoded_frames=decoded,multiple_coarse_frames=len(rows),added_candidate_frames=sum(r['center'] is not None for r in rows),
        reasons=dict(Counter(r['diagnostic']['reason'] for r in rows)),
        source_sha256=coarse['video_sha256'],model_sha256=sha(a.model),coarse_sha256=sha(a.coarse),
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['observation_association.py','scale_guided_boundary.py','trough_strip_reference.py','track_video_bearing.py']},
        adaptive_radius=False,coarse_size_range=[60,130],measurement_valid=False,added_candidate_identity_unverified=True,
        no_predictions_inserted=True,contact_sheets=sheets)
    (a.output/'observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
