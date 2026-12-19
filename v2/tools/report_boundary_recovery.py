"""Archive guarded-boundary evidence; distinguish existing observations and recovery proposals."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil

import av
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion-root',type=Path,required=True)
    p.add_argument('--study-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    m,s,dest=a.motion_root,a.study_root,a.output
    old=json.loads((m/'bearing-tracking/bearing.json').read_text())
    current=json.loads((m/'boundary-guarded-validated/bearing.json').read_text())
    diagnostics=json.loads((m/'circle-diagnostics/bearing.json').read_text())
    if any(x['center']!=y['center'] for x,y in zip(old['frames'],diagnostics['frames'])):
        raise RuntimeError('Diagnostics changed the circle baseline')
    rows=current['frames'];t=np.array([r['time_s'] for r in rows]);state=np.array([
        3 if r['existing_circle_supported'] else 2 if r['recovery_supported'] else 1 if r['coarse_bearing']['estimate_available'] else 0 for r in rows])
    old_alpha=np.array([r['alpha_x_deg'] if r['center_supported'] else np.nan for r in old['frames']])
    alpha=np.array([r['alpha_x_deg'] if r['center_supported'] else np.nan for r in rows])
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,gridspec_kw={'height_ratios':[3,1]})
    axes[0].plot(t,old_alpha,'.',color='#b7bdc5',markersize=3,label='Previous circle output')
    axes[0].plot(t,np.where(state==3,alpha,np.nan),'.-',color='#16865b',markersize=3,linewidth=.8,label='Existing circle channel')
    axes[0].plot(t,np.where(state==2,alpha,np.nan),'.',color='#db8b1a',markersize=3,label='Provisional recovery candidate')
    axes[0].set_ylabel('Illustrative signed horizontal angle (deg)');axes[0].legend(loc='lower right')
    colors=np.array(['#c43c3c','#9ba5b3','#db8b1a','#16865b'])
    axes[1].scatter(t,state,c=colors[state],s=7);axes[1].set_yticks(range(4),['Missing','Coarse only','Recovery','Circle'])
    axes[1].set_ylim(-.4,3.4);axes[1].set_xlabel('Original MP4 presentation time (s)')
    for ax in axes:ax.grid(alpha=.2);ax.set_xlim(t[0],t[-1])
    fig.suptitle('Guarded recovery on the same development clip | uncalibrated angle model\nMore image-supported candidates do not establish better absolute center accuracy',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.91));fig.savefig(dest/'guarded-timeline.png',dpi=160);fig.savefig(dest/'guarded-timeline.svg');plt.close(fig)
    # Keep a compact observation trace; full diagnostic logs remain in the output workspace.
    compact=[]
    for r in rows:
        compact.append({k:v for k,v in r.items() if k not in ('attempts','coarse_candidates')})
    (dest/'guarded-observations.json').write_text(json.dumps(dict(summary=current['summary'],frames=compact),indent=2)+'\n')
    shutil.copy2(m/'boundary-guarded-validated/bearing.csv',dest/'guarded-observations.csv')
    shutil.copy2(m/'boundary-guarded-validated/review-contact.jpg',dest/'review-contact.jpg')
    for folder in ['static-guarded-final-pc','static-guarded-final-cam2']:
        (dest/folder).mkdir()
        for f in (s/folder).glob('*.json'):shutil.copy2(f,dest/folder/f.name)
    for name in ['board-tests.log','board-validation.json','patches-pc.json','patches-cam2.json','board-session.json']:
        shutil.copy2(s/name,dest/name)
    shutil.copy2(m/'boundary-validation-final.json',dest/'validation-pc.json')
    (dest/'patches').mkdir()
    for f in (s/'patches').iterdir():shutil.copy2(f,dest/'patches'/f.name)
    # Preserve the unsuccessful direct-replacement experiment, rather than hiding its regression.
    (dest/'direct-replacement-static').mkdir()
    for name in ['locked','before','swapped']:
        shutil.copy2(s/(name+'-hybrid.json'),dest/'direct-replacement-static'/(name+'.json'))
    proposal_counts=Counter();frame_counts=Counter()
    for r in diagnostics['frames']:
        if r['center_supported']:continue
        stages=[]
        for attempt in r['attempts']:
            for q in attempt['diagnostic'].get('proposals',[]):
                proposal_counts[q['stage']]+=1
                if q['stage']!='outside_seed_search':stages.append(q['stage'])
        frame_counts.update(set(stages))
    a_ids={r['frame'] for r in old['frames'] if r['center_supported']};b_ids={r['frame'] for r in rows if r['center_supported']}
    distances=[math.dist(old['frames'][i]['center'],rows[i]['center']) for i in sorted(a_ids&b_ids)]
    pc=json.loads((s/'patches-pc.json').read_text());board=json.loads((s/'patches-cam2.json').read_text())
    paired=[math.dist(x['center'],y['center']) for x,y in zip(pc['frames'],board['frames']) if x['center'] and y['center']]
    overlay=m/'boundary-guarded-validated/bearing-overlay.mp4';pts=[]
    with av.open(str(overlay)) as c:
        for frame in c.decode(video=0):pts.append(float(frame.pts*frame.time_base))
    if len(pts)!=len(rows):raise RuntimeError('Overlay frame count mismatch')
    pts_error=float(np.max(np.abs(np.array(pts)-t)))
    if pts_error>1/90000:raise RuntimeError('Overlay changed presentation timing')
    raw=[]
    for file in [m/'source.mp4',m/'bearing-tracking/bearing.json',m/'circle-diagnostics/bearing.json',m/'boundary-hybrid-final/bearing.json',m/'boundary-guarded-validated/bearing.json',overlay]:
        raw.append(dict(path=str(file),bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    sources={};repo=Path(__file__).parents[2]
    names=['refine_support_circle.py','refine_support_ellipse.py','refine_support_boundary.py','support_boundary_tracker.py',
           'track_video_bearing.py','benchmark_guarded_static.py','benchmark_support_targets.py','benchmark_support_circle.py',
           'validate_support_boundary.py','replay_boundary_patches.py','report_boundary_recovery.py','pixel_bearing.py','rail_spatial.py']
    for relative in ['v2/tools/'+n for n in names]+['v2/tests/test_support_boundary.py','v2/configs/cam2-bearing-hfov86p7-1080p-assumed.json']:
        file=repo/relative;target=dest/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,target)
        sources[relative]=hashlib.sha256(file.read_bytes()).hexdigest()
    summary=dict(previous=old['summary'],guarded=current['summary'],
        overlap=dict(common=len(a_ids&b_ids),newly_supported=len(b_ids-a_ids),not_retained=len(a_ids-b_ids),
            common_center_difference_p95_px=float(np.quantile(distances,.95)),difference_is_not_truth_error=True),
        circle_diagnostic_proposal_counts=dict(proposal_counts),circle_diagnostic_frame_counts=dict(frame_counts),
        diagnostic_frame_counts_overlap=True,source_switches=sum(r['source_changed'] is True for r in rows),
        patch_portability=dict(pc_supported=pc['summary']['supported'],cam2_supported=board['summary']['supported'],
            common=len(paired),maximum_common_center_difference_px=max(paired),
            rejected_on_cam2=[x['frame'] for x,y in zip(pc['frames'],board['frames']) if x['center'] and not y['center']],
            pc_p95_ms=pc['summary']['processing_p95_ms'],cam2_p95_ms=board['summary']['processing_p95_ms']),
        maximum_overlay_pts_error_s=pts_error,tests_pc=11,tests_cam2=11,
        raw_outputs=raw,source_sha256=sources,installed_application_modified=False,
        qualification='Same-clip development results and old static replay. Recovery is provisional; no real absolute center accuracy, new independent motion validation or full-device FPS claim.')
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(previous=old['summary']['supported_center_candidates'],new=current['summary']['supported_center_candidates'],
        existing=current['summary']['existing_circle_observations'],recovery=current['summary']['recovery_observations'],
        overlap=summary['overlap'],patch_portability=summary['patch_portability'])),flush=True)


if __name__=='__main__':main()
