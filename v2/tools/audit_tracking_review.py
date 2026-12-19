"""Compare fixed tracking variants against held-out manual pixels and seed jitter."""
import argparse
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
from audit_tracking_polarity import geometry, sha, stats
from scale_guided_boundary import refine_scale_guided
from trough_strip_reference import detect_trough_strip


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['pack','manual-fits','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compare-to',choices=['outward','lattice'],default='outward')
    a=p.parse_args();cv2.setNumThreads(1)
    pack=json.loads(a.pack.read_text());fits=json.loads(a.manual_fits.read_text());model=json.loads(a.model.read_text())
    if pack['pack_id']!=fits['pack_id']:raise ValueError('Manual review belongs to another pack')
    manual={row['id']:row for row in fits['records']}
    samples=[row for row in pack['samples'] if row['role']=='evaluation_review']
    if set(row['id'] for row in samples)&set(model['calibration_ids']):raise ValueError('Evaluation leaked into scale table')
    a.output.mkdir(parents=True,exist_ok=False)
    records=[];panels=[];image_hashes={}
    for sample in samples:
        path=a.pack.parent/sample['assets']['full'];image=cv2.imread(str(path));image_hashes[sample['id']]=sha(path)
        if image is None or list(image.shape[1::-1])!=sample['image_size']:raise ValueError('Review image mode mismatch')
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);reference=detect_trough_strip(gray)
        point=manual[sample['id']];seed=np.asarray(sample['features']['coarse_center'],float)
        row=dict(id=sample['id'],role=sample['role'],manual_fit_valid=point['fit_valid'],models={},measurement_valid=False)
        for name in ['optimized',a.compare_to]:
            options=dict(circle_gradient='outward') if name=='outward' else (dict(seed_policy='image_lattice') if name=='lattice' else {})
            fit,diag=refine_scale_guided(gray,seed,reference,model,**options)
            result=geometry(fit,diag)
            result['manual_center_difference_px']=float(np.linalg.norm(np.asarray(fit['center'])-point['ellipse']['center'])) if fit and point['fit_valid'] else None
            if point['fit_valid']:
                centers=[]
                for dx in [-2.,0.,2.]:
                    for dy in [-2.,0.,2.]:
                        jittered,_=refine_scale_guided(gray,seed+[dx,dy],reference,model,**options)
                        if jittered:centers.append(jittered['center'])
                result['coarse_seed_sensitivity']=dict(attempted=9,accepted=len(centers),
                    max_pairwise_center_spread_px=max(float(np.linalg.norm(np.asarray(c)-d)) for c in centers for d in centers) if centers else None,
                    interpretation='Same image, perturbed detector seed; not physical center accuracy or temporal jitter')
            row['models'][name]=result
        records.append(row)
        target=point['ellipse']['center'] if point['fit_valid'] else seed
        cx,cy=np.rint(target).astype(int);x0,y0=max(0,cx-90),max(0,cy-90)
        tiles=[]
        for name in ['raw','manual','optimized',a.compare_to]:
            marked=image.copy()
            e=(point.get('ellipse') if point['fit_valid'] else None) if name=='manual' else row['models'].get(name,{}).get('ellipse')
            if e:
                cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,255,0) if name=='manual' else (0,255,255),1,cv2.LINE_AA)
                cv2.drawMarker(marked,tuple(map(round,e['center'])),(0,255,255),cv2.MARKER_CROSS,10,1)
            tile=cv2.resize(marked[y0:cy+90,x0:cx+90],(240,240))
            cv2.rectangle(tile,(0,0),(239,43),(15,15,15),-1)
            cv2.putText(tile,sample['id']+' '+name,(3,17),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
            if name in row['models']:
                diff=row['models'][name]['manual_center_difference_px']
                label='MISSING' if row['models'][name]['center'] is None else ('no clear reference' if diff is None else f'manual delta {diff:.2f}px')
                cv2.putText(tile,label,(3,35),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1,cv2.LINE_AA)
            tiles.append(tile)
        panels.append(np.hstack(tiles))
    common=[row for row in records if all(row['models'][name]['manual_center_difference_px'] is not None for name in ['optimized',a.compare_to])]
    summary=dict(samples=len(records),clear_manual_references=sum(row['manual_fit_valid'] for row in records),
        common_clear_samples=len(common),common_clear_ids=[row['id'] for row in common],methods={},
        targeted_review_not_video_accuracy=True,manual_points_are_not_physical_truth=True,measurement_valid=False,
        source_sha256={str(path):sha(path) for path in [a.pack,a.manual_fits,a.model]},review_image_sha256=image_hashes,
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['audit_tracking_review.py','refine_support_circle.py','refine_support_ellipse.py','scale_guided_boundary.py']})
    for name in ['optimized',a.compare_to]:
        errors=[row['models'][name]['manual_center_difference_px'] for row in records if row['models'][name]['manual_center_difference_px'] is not None]
        common_errors=[row['models'][name]['manual_center_difference_px'] for row in common]
        summary['methods'][name]=dict(candidates=sum(row['models'][name]['center'] is not None for row in records),
            reasons=dict(Counter(row['models'][name]['reason'] for row in records)),
            manual_center_difference_px=stats(errors),common_manual_center_difference_px=stats(common_errors),
            coarse_seed_sensitivity={row['id']:row['models'][name]['coarse_seed_sensitivity'] for row in records if row['manual_fit_valid']})
    for start in range(0,len(panels),4):cv2.imwrite(str(a.output/f'review-{start//4+1:02d}.jpg'),np.vstack(panels[start:start+4]))
    for name,data in [('summary.json',summary),('observations.json',records)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in summary.items() if key not in ['methods','source_sha256','review_image_sha256','algorithm_sha256']},indent=2))
    for name in summary['methods']:
        print(name,json.dumps({key:value for key,value in summary['methods'][name].items() if key!='coarse_seed_sensitivity'}))


if __name__=='__main__':main()
