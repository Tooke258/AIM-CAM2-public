"""Archive angle candidates and render a PTS-based figure with quality states."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-folder',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    root=a.source_folder
    primary=json.loads((root/'bearing-tracking/bearing.json').read_text())
    data=primary['frames'];t=np.array([r['time_s'] for r in data])
    fine=np.array([r['alpha_x_deg'] if r['alpha_x_deg'] is not None else np.nan for r in data])
    coarse=np.array([r['coarse_bearing']['alpha_x_deg'] if r['coarse_bearing']['estimate_available'] else np.nan for r in data])
    offaxis=np.array([r['alpha_offaxis_deg'] if r['alpha_offaxis_deg'] is not None else np.nan for r in data])
    vertical=np.array([r['beta_y_deg'] if r['beta_y_deg'] is not None else np.nan for r in data])
    state=np.array([2 if r['center_supported'] else 1 if r['coarse_bearing']['estimate_available'] else 0 for r in data])
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,gridspec_kw={'height_ratios':[3,2,1]})
    axes[0].plot(t,coarse,'.',color='#b6bdc8',markersize=3,label='YOLO box angle (coarse estimate)')
    axes[0].plot(t,fine,'o-',color='#16865b',markersize=2,linewidth=.8,label='Current-image support-circle angle')
    axes[0].axhline(0,color='#333333',linewidth=.6);axes[0].set_ylabel('Signed horizontal angle (deg)');axes[0].legend(loc='upper right')
    axes[1].plot(t,offaxis,'.-',color='#8259b8',markersize=2,linewidth=.8,label='Total off-axis angle alpha (unsigned)')
    axes[1].plot(t,vertical,'.-',color='#256bb3',markersize=2,linewidth=.8,label='Signed vertical angle beta_y')
    axes[1].set_ylabel('Angle (deg)');axes[1].legend(loc='upper right')
    axes[2].scatter(t,state,c=np.array(['#c13e3e','#bd8526','#16865b'])[state],s=7)
    axes[2].set_yticks([0,1,2],['Missing','Coarse only','Refined']);axes[2].set_ylim(-.4,2.4);axes[2].set_xlabel('MP4 presentation time (s)')
    for ax in axes:ax.grid(alpha=.2);ax.set_xlim(t[0],t[-1])
    fig.suptitle('Illustrative bearings: assumed H-FOV 86.7 deg, square pixels, distortion ignored\nUncalibrated; gaps are retained; no absolute angle truth',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(a.output/'bearing-timeline.png',dpi=160);fig.savefig(a.output/'bearing-timeline.svg');plt.close(fig)
    summaries={}
    for name in ['bearing-baseline','bearing-tracking','bearing-radius32']:
        d=json.loads((root/name/'bearing.json').read_text());summaries[name]=d['summary']
        dest=a.output/name;dest.mkdir()
        for f in ['bearing.json','bearing.csv']:shutil.copy2(root/name/f,dest/f)
    for name in ['source.json','video-inspection.json','python-continuation-synthetic.json','bearing-tests-cam2.log']:
        shutil.copy2(root/name,a.output/name)
    shutil.copy2(root/'bearing-tracking/review-contact.jpg',a.output/'review-contact.jpg')
    shutil.copy2(root/'bearing-coarse/coarse.json',a.output/'coarse.json')
    pts=[]
    with av.open(str(root/'bearing-tracking/bearing-overlay.mp4')) as c:
        for frame in c.decode(video=0):pts.append(float(frame.pts*frame.time_base))
    if len(pts)!=len(data):raise RuntimeError('Overlay frame count mismatch')
    time_error=float(np.max(np.abs(np.array(pts)-t)))
    if time_error>1/90000:raise RuntimeError('Overlay lost source presentation timing')
    delta=np.diff(t);both=np.isfinite(fine)&np.isfinite(coarse)
    sources={}
    for name in ['prepare_video_coarse.py','pixel_bearing.py','track_video_bearing.py','refine_support_circle.py',
                 'rail_spatial.py','validate_support_circle.py','report_video_bearing.py']:
        file=Path(__file__).with_name(name);dest=a.output/'sources'/name;dest.parent.mkdir(exist_ok=True)
        shutil.copy2(file,dest);sources[name]=hashlib.sha256(file.read_bytes()).hexdigest()
    test=Path(__file__).parents[1]/'tests/test_pixel_bearing.py';shutil.copy2(test,a.output/'sources/test_pixel_bearing.py')
    summary=dict(methods=summaries,fine_count=int(np.count_nonzero(state==2)),coarse_only_count=int(np.count_nonzero(state==1)),missing_count=int(np.count_nonzero(state==0)),
        maximum_overlay_pts_error_s=time_error,
        source_interval_ms=dict(minimum=float(delta.min()*1000),median=float(np.median(delta)*1000),p95=float(np.quantile(delta,.95)*1000),maximum=float(delta.max()*1000)),
        common_fine_coarse_frames=int(np.count_nonzero(both)),
        fine_coarse_horizontal_difference_p95_deg=float(np.quantile(np.abs(fine[both]-coarse[both]),.95)),
        fine_coarse_difference_is_not_ground_truth_error=True,source_sha256=sources,
        primary_overlay=str(root/'bearing-tracking/bearing-overlay.mp4'),
        qualification='Exploratory replay of one clip; candidate coverage is not correct tracking rate. No real calibration, no absolute angular accuracy, no online latency claim.')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['methods','source_sha256']}),flush=True)


if __name__=='__main__':main()
