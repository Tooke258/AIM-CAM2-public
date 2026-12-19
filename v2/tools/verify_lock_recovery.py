"""Check frozen recovery artifacts and render all newly recovered candidates."""
import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np
from replay_bearing_output import sha


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['run','upstream','video','manifest']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();rows=read(a.run/'observations.json');base=read(a.upstream/'observations.json');summary=read(a.run/'summary.json')
    if sha(a.video)!=summary['source_sha256']:raise ValueError('Source mismatch')
    for path,digest in summary['algorithm_sha256'].items():
        if sha(Path(__file__).parent/path)!=digest:raise ValueError('Source changed after run')
    for old,new in zip(base,rows):
        if old['center'] is not None:
            for k in ['center','ellipse','reason']:
                if old[k]!=new[k]:raise ValueError('Baseline modified')
        lock=new['lock']
        if lock['state'] in ['COARSE','ACQUIRING','COAST','LOST'] and lock['precise_center'] is not None:raise ValueError('Non-fine state leaked fine output')
        if lock['state'] in ['COAST','LOST'] and lock['target_locked']:raise ValueError('Prediction counted as current lock')
        if lock['angle_valid'] or new['measurement_valid']:raise ValueError('Unqualified measurement')
    added=set(summary['new_fine_frames']);tiles=[];source_pts=[]
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            source_pts.append([f.pts,[f.time_base.numerator,f.time_base.denominator]])
            if i not in added:continue
            image=f.to_ndarray(format='bgr24');e=rows[i]['ellipse'];cx,cy=np.clip(np.rint(e['center']).astype(int),[100,100],np.array(image.shape[1::-1])-101)
            marked=image.copy();cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(100,220,100),1,cv2.LINE_AA)
            pair=np.hstack([cv2.resize(v[cy-100:cy+100,cx-100:cx+100],(256,256)) for v in [image,marked]])
            cv2.rectangle(pair,(0,0),(512,34),(25,25,25),-1)
            cv2.putText(pair,f'F{i:04d} RAW | CURRENT-EDGE RECOVERY (unreviewed)',(5,22),cv2.FONT_HERSHEY_SIMPLEX,.44,(235,235,235),1,cv2.LINE_AA)
            tiles.append(pair)
    if len(source_pts)!=len(rows) or any([r['pts'],r['time_base']]!=clock for r,clock in zip(rows,source_pts)):raise ValueError('Source clock mismatch')
    for offset in range(0,len(tiles),5):cv2.imwrite(str(a.run/f'new-fine-contact-{offset//5+1:02d}.jpg'),np.vstack(tiles[offset:offset+5]))
    manual=[]
    for s in read(a.manifest):
        if not s['manual_fit_valid'] or not (s['id'].startswith('C5-') or s['id'].startswith('E-C5-')):continue
        i=s['base']['frame'];row=rows[i];truth=np.asarray(s['manual_ellipse']['center'])
        difference=lambda c:float(np.linalg.norm(np.asarray(c)-truth)) if c is not None else None
        manual.append(dict(id=s['id'],frame=i,fine_difference_px=difference(row['center']),coarse_difference_px=difference(row['lock']['coarse_center'])))
    bridges=[]
    for i in sorted(added):
        if i>0 and i+1<len(rows) and base[i-1]['center'] is not None and base[i+1]['center'] is not None:
            fraction=(rows[i]['time_s']-rows[i-1]['time_s'])/(rows[i+1]['time_s']-rows[i-1]['time_s'])
            interpolated=np.asarray(base[i-1]['center'])*(1-fraction)+np.asarray(base[i+1]['center'])*fraction
            bridges.append(dict(frame=i,linear_time_interpolation_residual_px=float(np.linalg.norm(np.asarray(rows[i]['center'])-interpolated))))
    result=dict(frames=len(rows),preserved_all_existing_fine=True,source_frame_count_and_pts_verified=True,algorithm_hashes_verified=True,non_fine_states_do_not_export_precise_center=True,
        manual_comparisons=manual,new_fine_three_frame_residuals=bridges,temporal_residual_includes_true_acceleration=True,
        precise_accuracy_and_correct_identity_rate_unknown=True,qualified_angles=0)
    (a.run/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
