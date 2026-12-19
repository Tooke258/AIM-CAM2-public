"""Refresh independent trough geometry on calibration or evaluation review frames."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from trough_strip_reference import detect_trough_strip,DEFAULT_ROI
from trough_width_reference import local_trough_width,cross_track_diameter_ratio


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pack',type=Path,required=True);p.add_argument('--fits',type=Path,required=True)
    p.add_argument('--split',choices=['calibration','evaluation'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    pack=json.loads(a.pack.read_text(encoding='utf-8'));fits=json.loads(a.fits.read_text(encoding='utf-8'));records={r['id']:r for r in fits['records']}
    selected=[s for s in pack['samples'] if s['role']==a.split+'_review'];rows=[];tiles=[];newpack=deepcopy(pack);by={s['id']:s for s in newpack['samples']}
    for s in newpack['samples']:
        for key,value in s['assets'].items():s['assets'][key]=str((a.pack.parent/value).resolve())
    for s in selected:
        image=cv2.imread(str(a.pack.parent/s['assets']['full']));gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        start=time.perf_counter();frame=detect_trough_strip(gray);ms=(time.perf_counter()-start)*1000;by[s['id']]['trough_frame']=frame
        # Absolute paths keep original unmodified image assets usable from a new manifest.
        for key,value in by[s['id']]['assets'].items():by[s['id']]['assets'][key]=str((a.pack.parent/value).resolve())
        r=records[s['id']];center=r['ellipse']['center'] if r['fit_valid'] else s['features']['coarse_center']
        old_width=local_trough_width(s['trough_frame'],center);new_width=local_trough_width(frame,center)
        rows.append(dict(id=s['id'],manual_fit_valid=r['fit_valid'],old_width_px=old_width,new_width_px=new_width,processing_ms=ms,
            reason=frame['reason'],new_width_at_coarse_px=local_trough_width(frame,s['features']['coarse_center'])))
        for f,color in [(s['trough_frame'],(0,170,255)),(frame,(80,255,80))]:
            if f['valid']:
                lo,hi=f['x_coverage'];xx=np.linspace(lo,hi,180)
                for key in ['top','bottom']:
                    points=np.column_stack((xx,np.polyval(f[key]['coefficients'],xx))).round().astype(np.int32)
                    cv2.polylines(image,[points],False,color,2,cv2.LINE_AA)
        cv2.drawMarker(image,tuple(map(round,center)),(255,220,40),cv2.MARKER_CROSS,15,2)
        tile=cv2.resize(image[290:800,280:1820],(1155,383));pil=Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
        text=s['id']+f'  旧宽={old_width if old_width is not None else "缺测"}  新宽={new_width if new_width is not None else "缺测"}'
        draw.rectangle((0,0,1155,32),fill=(15,20,25));draw.text((8,2),text,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19),fill=(245,245,245))
        tile=cv2.cvtColor(np.asarray(pil),cv2.COLOR_RGB2BGR);tiles.append(tile);cv2.imwrite(str(a.output/(s['id']+'.jpg')),tile)
        print(s['id'],old_width,new_width,frame['reason'],flush=True)
    newfits=deepcopy(fits);newfits['calibration_candidates']=[]
    for r in newfits['records']:
        s=by[r['id']]
        if r['role']!=a.split+'_review':continue
        if not r['fit_valid']:continue
        width=local_trough_width(s['trough_frame'],r['ellipse']['center']);r['local_trough_width_px']=width
        for key in ['diameter_to_width_ratios','cross_track_diameter_ratio']:r.pop(key,None)
        r['scale_table_candidate']=r['role']=='calibration_review' and width is not None
        if width is not None:
            r['diameter_to_width_ratios']=(np.sort(r['ellipse']['diameters'])/width).tolist();r['cross_track_diameter_ratio']=cross_track_diameter_ratio(s['trough_frame'],r['ellipse'])
    newfits['calibration_candidates']=[r.copy() for r in newfits['records'] if r['role']=='calibration_review' and r['fit_valid'] and r['local_trough_width_px'] is not None]
    summary=dict(split=a.split,samples=len(rows),old_width_available=sum(r['old_width_px'] is not None for r in rows),new_width_available=sum(r['new_width_px'] is not None for r in rows),
        new_clear_width_available=sum(r['new_width_px'] is not None and r['manual_fit_valid'] for r in rows),roi=list(DEFAULT_ROI),processing_p95_ms=float(np.quantile([r['processing_ms'] for r in rows],.95)),
        independent_of_ball=True,real_scale_reference_qualified=False,detector_sha256=hashlib.sha256(Path(__file__).with_name('trough_strip_reference.py').read_bytes()).hexdigest())
    for name,data in [('pack.json',newpack),('fits.json',newfits),('observations.json',rows),('summary.json',summary)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    cv2.imwrite(str(a.output/'contact.jpg'),np.vstack(tiles));print(json.dumps(summary))


if __name__=='__main__':main()
