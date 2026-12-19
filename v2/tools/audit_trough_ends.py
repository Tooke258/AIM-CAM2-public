"""Independent endcap candidates on saved review images; no tracking gates change."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def mark(image,strip,ends,label):
    marked=image.copy()
    if strip.get('valid'):
        xx=np.linspace(*strip['x_coverage'],180)
        for key in ['top','bottom']:
            points=np.column_stack((xx,np.polyval(strip[key]['coefficients'],xx))).round().astype(np.int32)
            cv2.polylines(marked,[points],False,(255,200,50),2,cv2.LINE_AA)
        for key in ['left','right']:
            end=ends.get(key,{})
            if not end.get('valid'):continue
            fraction=np.linspace(0,1,25);xx=np.polyval(end['x_by_strip_fraction'],fraction)
            yy=(1-fraction)*np.polyval(strip['top']['coefficients'],xx)+fraction*np.polyval(strip['bottom']['coefficients'],xx)
            cv2.polylines(marked,[np.column_stack((xx,yy)).round().astype(np.int32)],False,(30,255,80),3,cv2.LINE_AA)
    crop=cv2.resize(marked[330:750,300:1740],(720,210))
    out=np.full((245,720,3),22,np.uint8);out[35:]=crop
    cv2.putText(out,label+' '+ends['reason'],(5,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1,cv2.LINE_AA)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pack',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    pack=json.loads(a.pack.read_text(encoding='utf-8'));rows=[];tiles=[]
    for sample in pack['samples']:
        path=Path(sample['assets']['full']);image=cv2.imread(str(path))
        if image is None or [image.shape[1],image.shape[0]]!=sample['image_size']:raise ValueError('Missing or mismatched full image')
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);start=time.perf_counter()
        strip=detect_trough_strip(gray);ends=detect_trough_ends(gray,strip);elapsed=(time.perf_counter()-start)*1000
        rows.append(dict(id=sample['id'],role=sample['role'],source_sha256=sample['source_sha256'],image_sha256=sha(path),
            reference=strip,end_reference=ends,reference_and_end_ms=elapsed))
        tile=mark(image,strip,ends,sample['id']);tiles.append(tile);cv2.imwrite(str(a.output/(sample['id']+'.jpg')),tile)
    sheets=[]
    for start in range(0,len(tiles),8):
        canvas=np.full((4*245,2*720,3),22,np.uint8)
        for n,tile in enumerate(tiles[start:start+8]):canvas[n//2*245:(n//2+1)*245,n%2*720:(n%2+1)*720]=tile
        name=f'contact-{start//8+1:02d}.jpg';cv2.imwrite(str(a.output/name),canvas);sheets.append(name)
    summary=dict(samples=len(rows),side_reference_frames=sum(r['reference']['valid'] for r in rows),
        roles=dict(Counter(r['role'] for r in rows)),
        end_pair_candidate_frames=sum(r['end_reference']['valid'] for r in rows),
        reasons=dict(Counter(r['end_reference']['reason'] for r in rows)),
        endpoint_failure_reasons=dict(Counter(r['end_reference'].get(k,{}).get('reason','not_searched') for r in rows for k in ['left','right'] if not r['end_reference'].get(k,{}).get('valid'))),
        reference_and_end_p95_ms=float(np.quantile([r['reference_and_end_ms'] for r in rows],.95)),
        metric_valid=False,endpoint_identity_qualified=False,no_ball_inputs_used=True,tracking_unchanged=True,
        pack_sha256=sha(a.pack),contact_sheets=sheets,
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['trough_end_reference.py','trough_strip_reference.py','audit_trough_ends.py']})
    for name,data in [('observations.json',rows),('summary.json',summary)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
