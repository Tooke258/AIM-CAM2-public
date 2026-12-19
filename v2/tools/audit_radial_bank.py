"""Frozen-manifest radial-bank audit; annotations are evaluated after inference."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from radial_boundary_bank import refine_radial_bank
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage
from replay_bearing_output import sha


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','scale-model','coverage-model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--perturb',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    a.output.mkdir(parents=True,exist_ok=False);rows=[];scale=read(a.scale_model);coverage=read(a.coverage_model)
    for sample in read(a.manifest):
        if sha(Path(sample['image_path']))!=sample['image_sha256']:raise ValueError('Image hash mismatch')
        image=cv2.imread(sample['image_path']);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        ref=detect_trough_strip(gray);ends=detect_trough_ends(gray,ref)
        cov=ImageChartFrameCoverage(coverage,ends) if ends['valid'] else None
        variants=[]
        if sample['coarse_center'] is not None:
            for dx,dy in ([(0,0),(-2,0),(2,0),(0,-2),(0,2)] if a.perturb else [(0,0)]):
                fit,detail=refine_radial_bank(gray,np.asarray(sample['coarse_center'])+[dx,dy],ref,scale,coverage_reference=cov)
                variants.append(dict(offset=[dx,dy],center=fit['center'] if fit else None,ellipse=fit['ellipse'] if fit else None,reason=detail['reason'],milliseconds=detail['milliseconds'],detail=detail))
        primary=variants[0] if variants else dict(center=None,ellipse=None,reason='no_coarse_candidate')
        baseline=sample['base'];manual=sample.get('manual_ellipse');clear=sample.get('manual_fit_valid',False)
        error=lambda c:float(np.linalg.norm(np.asarray(c)-manual['center'])) if c is not None and clear else None
        row=dict(id=sample['id'],role=sample['role'],base_center=baseline['center'],base_difference_px=error(baseline['center']),output=primary,output_difference_px=error(primary['center']),variants=variants)
        rows.append(row)
        print(sample['id'],primary['reason'],row['output_difference_px'],flush=True)
    paired=[r for r in rows if r['base_difference_px'] is not None and r['output_difference_px'] is not None]
    stats=lambda v:dict(n=len(v),mean=float(np.mean(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)
    summary=dict(samples=len(rows),base_available=sum(r['base_center'] is not None for r in rows),bank_available=sum(r['output']['center'] is not None for r in rows),paired_base_difference_px=stats([r['base_difference_px'] for r in paired]),paired_bank_difference_px=stats([r['output_difference_px'] for r in paired]),manual_labels_used_at_inference=False,input_sha256={str(p):sha(p) for p in [a.manifest,a.scale_model,a.coverage_model]},algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ['radial_boundary_bank.py','audit_radial_bank.py']})
    for n,v in [('observations.json',rows),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
