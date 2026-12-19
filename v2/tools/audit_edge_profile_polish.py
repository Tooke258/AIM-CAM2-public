"""Paired frozen post-refinement audit, with labels used only after inference."""
import argparse
import json
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from edge_profile_polish import ProfileRidge
from profile_polish_pipeline import guarded_profile_polish
from replay_bearing_output import sha


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','profile-model','scale-model','coverage-model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--profile-scope',type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    samples=read(a.manifest);regressor=ProfileRidge.load(a.profile_model);scale=read(a.scale_model);coverage=read(a.coverage_model)
    scope=read(a.profile_scope) if a.profile_scope else None
    a.output.mkdir(parents=True,exist_ok=False);rows=[];tiles=[]
    for sample in samples:
        path=Path(sample['image_path'])
        if sha(path)!=sample['image_sha256']:raise ValueError('Image differs from frozen manifest')
        image=cv2.imread(str(path));gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        output,detail=guarded_profile_polish(gray,sample['base'],sample['coarse_center'],scale,coverage,regressor,scope)
        row=dict(id=sample['id'],role=sample['role'],base=sample['base'],output=output,detail=detail,
            manual_fit_valid=sample['manual_fit_valid'],base_difference_px=None,output_difference_px=None)
        if sample['manual_fit_valid'] and sample['base']['center'] is not None:
            manual=np.asarray(sample['manual_ellipse']['center'])
            row['base_difference_px']=float(np.linalg.norm(np.asarray(sample['base']['center'])-manual))
            row['output_difference_px']=float(np.linalg.norm(np.asarray(output['center'])-manual))
        rows.append(row)
        target=sample['base']['center'] or sample['coarse_center']
        if target is None:continue
        cx,cy=np.clip(np.rint(target).astype(int),[100,100],np.array(image.shape[1::-1])-101);panels=[]
        for name,e in [('RAW',None),('MANUAL',sample['manual_ellipse'] if sample['manual_fit_valid'] else None),('BASE',sample['base'].get('ellipse')),('PROFILE',output.get('ellipse'))]:
            marked=image.copy()
            if e:cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(80,240,90) if name=='MANUAL' else (255,220,60),1,cv2.LINE_AA)
            tile=cv2.resize(marked[cy-100:cy+100,cx-100:cx+100],(240,240));cv2.rectangle(tile,(0,0),(240,42),(17,22,30),-1)
            cv2.putText(tile,sample['id']+' '+name,(4,18),cv2.FONT_HERSHEY_SIMPLEX,.4,(235,235,235),1,cv2.LINE_AA)
            delta=row['base_difference_px'] if name=='BASE' else row['output_difference_px'] if name=='PROFILE' else None
            if delta is not None:cv2.putText(tile,f'manual center delta {delta:.3f}px',(4,36),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,220,60),1,cv2.LINE_AA)
            panels.append(tile)
        joined=np.hstack(panels);cv2.imwrite(str(a.output/(sample['id']+'.jpg')),joined);tiles.append(joined)
    for start in range(0,len(tiles),4):cv2.imwrite(str(a.output/f'contact-{start//4+1:02d}.jpg'),np.vstack(tiles[start:start+4]))
    paired=[r for r in rows if r['base_difference_px'] is not None]
    stats=lambda values:dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.quantile(values,.95)),max=float(np.max(values)),n=len(values)) if values else dict(n=0)
    summary=dict(samples=len(rows),paired_clear_samples=len(paired),outputs_before=sum(r['base']['center'] is not None for r in rows),outputs_after=sum(r['output']['center'] is not None for r in rows),
        profile_applied=sum(r['detail']['applied'] for r in rows),base_difference_px=stats([r['base_difference_px'] for r in paired]),output_difference_px=stats([r['output_difference_px'] for r in paired]),
        per_case_reasons=dict(Counter(r['detail']['reason'] for r in rows)),manual_labels_used_at_inference=False,physical_accuracy_known=False,
        input_sha256={str(path):sha(path) for path in [a.manifest,a.profile_model,a.scale_model,a.coverage_model]+([a.profile_scope] if a.profile_scope else [])},
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['edge_profile_polish.py','profile_polish_pipeline.py','audit_edge_profile_polish.py']})
    for name,value in [('observations.json',rows),('summary.json',summary)]: (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['input_sha256','algorithm_sha256']}),flush=True)


if __name__=='__main__':main()
