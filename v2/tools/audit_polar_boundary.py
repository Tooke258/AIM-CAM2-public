"""Grouped manual-reference audit; labels never enter polar acquisition."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from polar_boundary_proposals import refine_polar_boundary
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage
from replay_bearing_output import sha


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['manifest','scale-model','coverage-model','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--method',choices=['polar','weak'],default='polar')
    a=p.parse_args();cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False)
    refine=refine_polar_boundary
    if a.method=='weak':
        from weak_boundary_recovery import refine_weak_boundary
        refine=refine_weak_boundary
    samples=read(a.manifest);scale=read(a.scale_model);coverage=read(a.coverage_model);rows=[];tiles=[]
    for s in samples:
        if sha(Path(s['image_path']))!=s['image_sha256']:raise ValueError('Image hash mismatch')
        image=cv2.imread(s['image_path']);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);ref=detect_trough_strip(gray)
        ends=detect_trough_ends(gray,ref);cov=ImageChartFrameCoverage(coverage,ends) if ends['valid'] else None
        fit,detail=refine(gray,s['coarse_center'],ref,scale,cov) if s['coarse_center'] is not None else (None,dict(reason='no_coarse',attempts=[]))
        difference=lambda c:float(np.linalg.norm(np.asarray(c)-s['manual_ellipse']['center'])) if c is not None and s['manual_fit_valid'] else None
        row=dict(id=s['id'],role=s['role'],manual_fit_valid=s['manual_fit_valid'],base_center=s['base']['center'],base_difference_px=difference(s['base']['center']),
            center=fit['center'] if fit else None,ellipse=fit['ellipse'] if fit else None,output_difference_px=difference(fit['center']) if fit else None,detail=detail)
        rows.append(row);print(s['id'],detail['reason'],row['output_difference_px'],flush=True)
        seed=s['coarse_center']
        if seed is not None:
            cx,cy=np.clip(np.rint(seed).astype(int),[100,100],np.array(image.shape[1::-1])-101);panels=[]
            for name,e,color in [('RAW',None,(255,255,255)),('MANUAL',s['manual_ellipse'] if s['manual_fit_valid'] else None,(200,160,90)),('POLAR',row['ellipse'],(100,220,100))]:
                im=image.copy()
                if e:cv2.ellipse(im,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),color,1,cv2.LINE_AA)
                tile=cv2.resize(im[cy-100:cy+100,cx-100:cx+100],(240,240));cv2.rectangle(tile,(0,0),(240,28),(20,20,20),-1)
                cv2.putText(tile,s['id']+' '+name,(4,20),cv2.FONT_HERSHEY_SIMPLEX,.4,(235,235,235),1,cv2.LINE_AA);panels.append(tile)
            tiles.append(np.hstack(panels))
    for j in range(0,len(tiles),4):cv2.imwrite(str(a.output/f'contact-{j//4+1:02d}.jpg'),np.vstack(tiles[j:j+4]))
    paired=[r for r in rows if r['base_difference_px'] is not None and r['output_difference_px'] is not None]
    stats=lambda v:dict(n=len(v),mean=float(np.mean(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)
    summary=dict(method=a.method,samples=len(rows),baseline_available=sum(r['base_center'] is not None for r in rows),polar_available=sum(r['center'] is not None for r in rows),
        newly_available=[r['id'] for r in rows if r['base_center'] is None and r['center'] is not None],lost=[r['id'] for r in rows if r['base_center'] is not None and r['center'] is None],
        paired_base_difference_px=stats([r['base_difference_px'] for r in paired]),paired_polar_difference_px=stats([r['output_difference_px'] for r in paired]),
        all_clear_polar_difference_px=stats([r['output_difference_px'] for r in rows if r['output_difference_px'] is not None]),manual_labels_used_at_inference=False,
        input_sha256={str(q):sha(q) for q in [a.manifest,a.scale_model,a.coverage_model]},algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['audit_polar_boundary.py','polar_boundary_proposals.py','weak_boundary_recovery.py','scale_guided_boundary.py','refine_support_circle.py','refine_support_ellipse.py']})
    for n,v in [('observations.json',rows),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
