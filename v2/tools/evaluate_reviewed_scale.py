"""Freeze calibration-only scale model and test provisional search on review crops."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scale_guided_boundary import make_provisional_model,scale_compatible,refine_scale_guided


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pack',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--fits',type=Path,required=True);p.add_argument('--split',choices=['calibration','evaluation'],required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True);cv2.setNumThreads(1)
    pack=json.loads(a.pack.read_text(encoding='utf-8'));fits=json.loads(a.fits.read_text(encoding='utf-8'));annotations=json.loads(a.annotations.read_text(encoding='utf-8'));by_fit={r['id']:r for r in fits['records']};by_ann={r['id']:r for r in annotations['samples']}
    if a.split=='calibration':
        model=make_provisional_model(fits)
        with a.model.open('x',encoding='utf-8') as f:json.dump(model,f,indent=2)
    else:model=json.loads(a.model.read_text(encoding='utf-8'))
    rows=[];contact=[]
    for s in pack['samples']:
        if s['role']!=a.split+'_review':continue
        f=by_fit[s['id']];ann=by_ann[s['id']];image=cv2.imread(str(a.pack.parent/s['assets']['full']));gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        fit,diagnostic=refine_scale_guided(gray,s['features']['coarse_center'],s['trough_frame'],model)
        row=dict(id=s['id'],role=s['role'],visibility=ann['visibility'],manual_fit_valid=f['fit_valid'],methods={},guided=fit,guided_diagnostic=diagnostic)
        for name in ['old','family']:
            old=s['observations'][name];e=old['support_ellipse'] or (dict(center=old['center'],diameters=[2*old['support_ring_radius']]*2,angle_deg=0.) if old['center'] else None)
            check=scale_compatible(e,s['trough_frame'],model) if e else dict(consistent=False,reason='no_candidate')
            delta=float(np.linalg.norm(np.asarray(old['center'])-f['ellipse']['center'])) if old['center'] and f['fit_valid'] else None
            row['methods'][name]=dict(identity=ann[name+'_identity'],center=old['center'],scale_check=check,manual_center_difference_px=delta)
        row['guided_manual_center_difference_px']=float(np.linalg.norm(np.asarray(fit['center'])-f['ellipse']['center'])) if fit and f['fit_valid'] else None
        x,y=s['crop']['origin'];panels=[]
        models=[f.get('ellipse'),s['observations']['old']['support_ellipse'] or (dict(center=s['observations']['old']['center'],diameters=[2*s['observations']['old']['support_ring_radius']]*2,angle_deg=0.) if s['observations']['old']['center'] else None),fit.get('ellipse') if fit else None]
        for e,color in zip(models,[(0,255,0),(0,190,255),(255,220,60)]):
            patch=image[y:y+320,x:x+320].copy()
            if e:cv2.ellipse(patch,(tuple(np.asarray(e['center'])-[x,y]),tuple(e['diameters']),e['angle_deg']),color,1,cv2.LINE_AA)
            panels.append(patch)
        tile=np.zeros((360,960,3),np.uint8);tile[40:]=np.hstack(panels);cv2.putText(tile,s['id']+' | manual points fit / old / scale-guided provisional',(8,27),cv2.FONT_HERSHEY_SIMPLEX,.57,(235,235,235),1,cv2.LINE_AA)
        cv2.imwrite(str(a.output/(s['id']+'.jpg')),tile);contact.append(tile);rows.append(row)
        print(s['id'],diagnostic['reason'],row['guided_manual_center_difference_px'],flush=True)
    (a.output/'observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    cv2.imwrite(str(a.output/'contact.jpg'),np.vstack(contact))
    summary=dict(samples=len(rows),guided_outputs=sum(r['guided'] is not None for r in rows),clear_manual_reference=sum(r['manual_fit_valid'] for r in rows),
        paired_clear=sum(r['guided_manual_center_difference_px'] is not None for r in rows),model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        real_scale_reference_qualified=False,measurement_valid=False,targeted_review_sample_not_video_accuracy=True,
        source_sha256=hashlib.sha256(Path(__file__).with_name('scale_guided_boundary.py').read_bytes()).hexdigest())
    errors=[r['guided_manual_center_difference_px'] for r in rows if r['guided_manual_center_difference_px'] is not None]
    if errors:summary['manual_center_difference_median_p95_px']=np.quantile(errors,[.5,.95]).tolist()
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))


if __name__=='__main__':main()
