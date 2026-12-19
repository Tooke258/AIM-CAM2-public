"""Audit full two-seed chronological replay against frozen v4, including labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from benchmark_local_gates import labels,read,write,stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    repo=Path(__file__).resolve().parents[2];manual=labels(repo,a.base);audits=[];clips={}
    for clip in [2,3,5]:
        old=read(a.base/f'cam2-outer-first-20261120-v4/clip{clip}/observations.json');new=read(a.replay/f'clip{clip}/observations.json');assert len(old)==len(new)
        changes=[];lost=[];new_outputs=[];outer_to_pseudo=[]
        for i,(b,r) in enumerate(zip(old,new)):
            assert b['pts']==r['pts'] and b['time_base']==r['time_base']
            assert not any(r[k] for k in ['measurement_valid','angle_valid','prediction_used'])
            if r['source'].startswith('OUTER_'):assert 'pseudo' not in r['attempts']
            if b['center'] is not None and r['center'] is None:lost.append(i)
            if b['center'] is None and r['center'] is not None:new_outputs.append(i)
            if b['source'].startswith('OUTER_') and r['source']=='PSEUDO_MAPPED':outer_to_pseudo.append(i)
            if b['center'] is not None and r['center'] is not None:
                delta=float(np.linalg.norm(np.asarray(b['center'])-r['center']))
                if delta>1e-8:changes.append(dict(frame=i,before=b['source'],after=r['source'],center_delta_px=delta))
            if (clip,i) in manual:
                l=manual[(clip,i)];truth=np.asarray(l['ellipse']['center'])
                audits.append(dict(id=l['id'],role=l['role'],clip=clip,frame=i,before=b['source'],after=r['source'],baseline_error_px=float(np.linalg.norm(np.asarray(b['center'])-truth)) if b['center'] is not None else None,candidate_error_px=float(np.linalg.norm(np.asarray(r['center'])-truth)) if r['center'] is not None else None))
        clips[str(clip)]=dict(frames=len(new),sources_before=dict(Counter(r['source'] for r in old)),sources_after=dict(Counter(r['source'] for r in new)),full_calls_before=sum('full' in r['attempts'] for r in old),full_calls_after=sum('full' in r['attempts'] for r in new),lost=lost,new_outputs=new_outputs,outer_to_pseudo=outer_to_pseudo,changed_centers=len(changes),center_delta_px=stats([c['center_delta_px'] for c in changes]),largest_changes=sorted(changes,key=lambda c:-c['center_delta_px'])[:12])
    roles={}
    for role in ['calibration_review','evaluation_review']:
        selected=[r for r in audits if r['role']==role];common=[r for r in selected if r['baseline_error_px'] is not None and r['candidate_error_px'] is not None]
        roles[role]=dict(labels=len(selected),before_outputs=sum(r['baseline_error_px'] is not None for r in selected),after_outputs=sum(r['candidate_error_px'] is not None for r in selected),common=len(common),before_error_px=stats([r['baseline_error_px'] for r in common]),after_error_px=stats([r['candidate_error_px'] for r in common]),max_error_increase_px=max((r['candidate_error_px']-r['baseline_error_px'] for r in common),default=None))
    write(a.output,dict(scope='Complete chronological replay, frozen cached coarse detections; real gray trough reference; reused historical manual labels, no fresh generalization test',clips=clips,manual=audits,roles=roles,adopted=False,physical_qualified=False))
    print(json.dumps(dict(clips=clips,roles=roles),indent=2))

if __name__=='__main__':main()
