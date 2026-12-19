"""Evaluate frozen replay candidates against existing manual image references."""
import argparse
import json
from pathlib import Path
import re
import cv2
import numpy as np
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);runs={k:read(Path(v)/'observations.json') for k,v in read(a.runs).items()};rows=[];tiles=[]
    for s in read(a.manifest):
        match=re.fullmatch(r'(?:E-)?C(\d+)-F(\d+)',s['id'])
        if not match or match[1] not in runs or not s['manual_fit_valid']:continue
        if sha(Path(s['image_path']))!=s['image_sha256']:raise ValueError('Manual-reference image mismatch')
        row=runs[match[1]][int(match[2])];truth=np.asarray(s['manual_ellipse']['center'])
        distance=lambda c:float(np.linalg.norm(np.asarray(c)-truth)) if c is not None else None
        old=s['base']['center'];new=row['center']
        record=dict(id=s['id'],base_difference_px=distance(old),trial_difference_px=distance(new),coarse_difference_px=distance(row['lock']['coarse_center']),newly_available=old is None and new is not None,source=row.get('tracking_source'))
        rows.append(record)
        if record['newly_available']:
            image=cv2.imread(s['image_path']);cx,cy=np.rint(truth).astype(int);panels=[]
            for name,e,color in [('RAW',None,(255,255,255)),('MANUAL',s['manual_ellipse'],(255,200,70)),('TRIAL',row['ellipse'],(100,220,100))]:
                im=image.copy()
                if e:cv2.ellipse(im,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),color,1,cv2.LINE_AA)
                tile=cv2.resize(im[cy-100:cy+100,cx-100:cx+100],(300,300));cv2.rectangle(tile,(0,0),(300,54),(20,20,20),-1)
                cv2.putText(tile,s['id']+' '+name,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,235,235),1,cv2.LINE_AA)
                if name=='TRIAL':cv2.putText(tile,f'center delta {record["trial_difference_px"]:.3f}px',(5,44),cv2.FONT_HERSHEY_SIMPLEX,.5,(90,100,250),1,cv2.LINE_AA)
                panels.append(tile)
            joined=np.hstack(panels);cv2.imwrite(str(a.output/(s['id']+'.jpg')),joined);tiles.append(joined)
    if tiles:cv2.imwrite(str(a.output/'new-manual-reference-contact.jpg'),np.vstack(tiles))
    stats=lambda values:dict(n=len(values),mean=float(np.mean(values)),p95=float(np.quantile(values,.95)),max=float(np.max(values))) if values else dict(n=0)
    common=[r for r in rows if r['base_difference_px'] is not None and r['trial_difference_px'] is not None]
    newly=[r for r in rows if r['newly_available']]
    summary=dict(clear_manual_references=len(rows),newly_observed_references=len(newly),new_reference_difference_px=stats([r['trial_difference_px'] for r in newly]),
        common_base_difference_px=stats([r['base_difference_px'] for r in common]),common_trial_difference_px=stats([r['trial_difference_px'] for r in common]),
        comparisons=rows,manual_labels_used_at_inference=False,physical_accuracy_unknown=True,input_sha256={str(q):sha(q) for q in [a.manifest,a.runs]})
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
