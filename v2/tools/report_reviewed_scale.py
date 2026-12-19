"""Summarize human annotation ingestion and a frozen provisional scale experiment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from refine_support_ellipse import model,ellipse_residual


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--pack',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);pack=read(a.pack);samples={s['id']:s for s in pack['samples']};ann=read(a.study/'annotations.user.json');labels={r['id']:r for r in ann['samples']}
    fits=read(a.study/'manual-fits.json');manual={r['id']:r for r in fits['records']};evaluation=read(a.study/'evaluation-frozen/observations.json');ev={r['id']:r for r in evaluation}
    freeze=read(a.study/'freeze.json')
    for r in freeze['sources']:
        if hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Frozen implementation changed')
    summary=dict(reviewed_samples=sum(r['reviewed'] for r in ann['samples']),total_manual_points=sum(len(r['outer_points_full_px']) for r in ann['samples']),
        visibility=dict(Counter(r['visibility'] for r in ann['samples'])),manual_fits=sum(r['fit_valid'] for r in fits['records']),
        calibration_candidates=len(fits['calibration_candidates']),evaluation_samples=len(evaluation),
        evaluation_clear=sum(r['manual_fit_valid'] for r in evaluation),frozen_sources_verified=True,
        real_scale_reference_qualified=False,measurement_valid=False,targeted_audit_not_video_accuracy=True,methods={})
    summary['guided_reasons']=dict(Counter(r['guided_diagnostic']['reason'] for r in evaluation));summary['guided_outputs']=sum(r['guided'] is not None for r in evaluation)
    errors=[r['guided_manual_center_difference_px'] for r in evaluation if r['guided_manual_center_difference_px'] is not None]
    summary['guided_manual_center_difference_median_p95_px']=np.quantile(errors,[.5,.95]).tolist()
    summary['guided_refinement_p95_ms']=float(np.quantile([r['guided_diagnostic']['milliseconds'] for r in evaluation],.95))
    for name in ['old','family']:
        clear=[r for r in evaluation if r['manual_fit_valid']];common=[r for r in clear if r['guided_manual_center_difference_px'] is not None and r['methods'][name]['manual_center_difference_px'] is not None]
        summary['methods'][name]=dict(clear_user_identity_counts=dict(Counter(r['methods'][name]['identity'] for r in clear)),
            clear_scale_reasons=dict(Counter(r['methods'][name]['scale_check']['reason'] for r in clear)),
            common_with_guided=len(common),
            common_manual_center_difference_p95_px=float(np.quantile([r['methods'][name]['manual_center_difference_px'] for r in common],.95)),
            guided_on_same_common_p95_px=float(np.quantile([r['guided_manual_center_difference_px'] for r in common],.95)),
            user_true_outer_scale_rejected=[r['id'] for r in clear if r['methods'][name]['identity']=='true_outer' and r['methods'][name]['scale_check']['reason']=='scale_mismatch'])
    summary['new_manual_point_boundary_distance_p95_px']={}
    for r in evaluation:
        if r['guided'] is not None and r['manual_fit_valid']:
            e=r['guided']['ellipse'];state=model((tuple(e['center']),tuple(e['diameters']),e['angle_deg']))
            summary['new_manual_point_boundary_distance_p95_px'][r['id']]=float(np.quantile(ellipse_residual(np.asarray(labels[r['id']]['outer_points_full_px']),state),.95))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    tiles=[];font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    for key in ['C2-F0207','C4-F0199','C4-F0574','C5-F0207']:
        s=samples[key];f=manual[key];experiment=ev.get(key)
        if experiment is None:
            experiment=next(r for r in read(a.study/'calibration-circle-first/observations.json') if r['id']==key)
        image=cv2.imread(str(a.pack.parent/s['assets']['raw']));origin=np.asarray(s['crop']['origin']);panels=[]
        models=[f.get('ellipse')]
        for name in ['old','family']:
            r=s['observations'][name];models.append(r['support_ellipse'] or (dict(center=r['center'],diameters=[2*r['support_ring_radius']]*2,angle_deg=0.) if r['center'] else None))
        models.append(experiment['guided']['ellipse'] if experiment['guided'] else None)
        for i,(e,color) in enumerate(zip(models,[(50,230,50),(0,190,255),(210,90,210),(255,220,60)])):
            patch=image.copy()
            if e:
                cv2.ellipse(patch,(tuple(np.asarray(e['center'])-origin),tuple(e['diameters']),e['angle_deg']),color,1,cv2.LINE_AA)
                cv2.drawMarker(patch,tuple(map(round,np.asarray(e['center'])-origin)),color,cv2.MARKER_CROSS,10,1)
            if i==0:
                for point in labels[key]['outer_points_full_px']:cv2.circle(patch,tuple(map(round,np.asarray(point)-origin)),1,(255,220,60),-1)
            panels.append(patch)
        tile=np.zeros((390,1280,3),np.uint8);tile[70:]=np.hstack(panels);pil=Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
        draw.text((8,5),key+'  '+('建表侧试验' if s['role']=='calibration_review' else '留出样本检查')+'；所有拟合均未取得物理测量资格',font=font,fill=(235,235,235))
        for x,text in zip([8,328,648,968],['人工点拟合：像素参考','旧方案候选','边界延续候选','尺度引导：试验候选']):draw.text((x,37),text,font=font,fill=(255,210,110))
        tile=cv2.cvtColor(np.asarray(pil),cv2.COLOR_RGB2BGR);cv2.imwrite(str(a.output/(key+'.jpg')),tile);tiles.append(tile)
    cv2.imwrite(str(a.output/'manual-versus-guided.jpg'),np.vstack(tiles));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
