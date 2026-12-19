"""Full-sequence outer-first state, call scheduling, trajectory and local view."""
import argparse
import json
from pathlib import Path
import re
import av
import cv2
import numpy as np
from render_boundary_comparisons import Video
from replay_bearing_output import sha

COLORS=dict(OUTER_LOCAL=(100,230,120),OUTER_FULL=(255,180,75),OUTER_LIMITED=(220,220,60),OUTER_RECOVERY=(160,220,80),PSEUDO_MAPPED=(230,135,230),COARSE_ONLY=(45,190,255),NO_OBSERVATION=(70,70,220))
def text(im,s,x,y,size=.55,color=(235,235,235)):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def read(p):return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['video','replay','pairs','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clip',type=int,required=True);a=p.parse_args();rows=read(a.replay/'observations.json');summary=read(a.replay/'summary.json');cv2.setNumThreads(1)
    if sha(a.video)!=summary['source_sha256']:raise ValueError('Source mismatch')
    a.output.mkdir(parents=True,exist_ok=False);manual={};root=Path(__file__).resolve().parents[1]
    for file in [root/'docs/data/cam2-reviewed-scale-20261119/manual-fits.json',root/'docs/data/cam2-endpoint-reviewed-20261119/manual-fits.json']:
        for label in read(file)['records']:
            m=re.search(r'C([0-9]+)-F([0-9]+)',label['id'])
            if m and label['fit_valid'] and int(m[1])==a.clip:manual[int(m[2])]=label['ellipse']
    for r in read(a.pairs)['records']:
        if r['clip']==a.clip and r['pair_available']:manual[r['frame']]=r['outer_ellipse']
    times=np.array([r['time_s'] for r in rows]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    canvas=np.full((1080,1920,3),24,np.uint8)
    for label,y in [('Final source',665),('Full control',703),('Pseudo evaluated',741)]:text(canvas,label,22,y+22)
    for i,row in enumerate(rows):
        x1=xs[i+1] if i+1<len(rows) else 1880
        for y,color in [(677,COLORS[row['source']]),(715,(160,160,160) if row['control_fit'] else (65,60,70)),(753,(220,130,220) if 'pseudo' in row['attempts'] else (48,48,48))]:cv2.line(canvas,(xs[i],y),(x1,y),color,23)
    text(canvas,'Local green | Full blue | Limited cyan | Recovery lime | Pseudo purple | Coarse amber',22,637,.65)
    text(canvas,'Source bars / trajectories cover the full clip. Timing is PC replay, not CAM2 FPS. All measurement flags false.',22,1065,.58)
    for dim,label,y0,y1 in [(0,'Center X / px',804,899),(1,'Center Y / px',928,1021)]:
        values=[point[dim] for r in rows for point in [r['center'],r['control_fit']['center'] if r['control_fit'] else None] if point is not None];lo,hi=min(values),max(values);pad=max(4,.08*(hi-lo));lo-=pad;hi+=pad
        text(canvas,label,22,y0+26);text(canvas,f'{lo:.1f}..{hi:.1f}',22,y0+50,.45);cv2.rectangle(canvas,(240,y0),(1880,y1),(75,75,75),1)
        for i,r in enumerate(rows):
            for point,color in [(r['control_fit']['center'] if r['control_fit'] else None,(135,135,135)),(r['center'],COLORS[r['source']])]:
                if point is not None:cv2.circle(canvas,(xs[i],round(y1-(point[dim]-lo)/(hi-lo)*(y1-y0))),1,color,-1)
    writer=Video(a.output/'outer-first-status.mp4')
    with av.open(str(a.video)) as source:
        for i,frame in enumerate(source.decode(video=0)):
            row=rows[i]
            if (frame.pts,[frame.time_base.numerator,frame.time_base.denominator])!=(row['pts'],row['time_base']):raise ValueError('PTS mismatch')
            image=frame.to_ndarray(format='bgr24');marked=image.copy();view=canvas.copy();color=COLORS[row['source']];fit=row['fit'];control=row['control_fit']
            text(view,f'RESEARCH outer-first | C{a.clip} F{i:04d} | {row["time_s"]:.3f}s | {row["source"]}',22,36,.82,color)
            for e,c in [(control['ellipse'] if control else None,(150,150,150)),(fit.get('ellipse') if fit else None,color),(fit.get('observed_pseudo_ellipse') if fit else None,(45,180,255)),(manual.get(i),(255,225,70))]:
                if e:cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),c,2,cv2.LINE_AA)
            if row['center'] is not None:cv2.drawMarker(marked,tuple(map(round,row['center'])),color,cv2.MARKER_CROSS,18,2)
            view[70:610,:960]=cv2.resize(marked,(960,540));target=row['chosen_coarse'];center=target['center'] if target else row['center'] if row['center'] is not None else [960,540]
            cx,cy=np.clip(np.rint(center).astype(int),[110,110],np.array(image.shape[1::-1])-111);view[90:530,980:1420]=cv2.resize(marked[cy-110:cy+110,cx-110:cx+110],(440,440))
            scope=row['attempts'].get('full',{}).get('search_scope','full' if 'full' in row['attempts'] else 'none')
            values=[f'Source: {row["source"]}',f'Search scope: {scope}',f'Pseudo evaluated: {"pseudo" in row["attempts"]}',f'CPU w/ref: {row["times_ms"]["cpu_total_ms"]:.2f}ms',f'Local: {row["times_ms"]["local_ms"]:.2f}ms',f'Outer search: {row["times_ms"]["full_ms"]:.2f}ms',f'Outer recovery: {row["times_ms"].get("recovery_ms",0):.2f}ms',f'Pseudo: {row["times_ms"]["pseudo_ms"]:.2f}ms','Reference control is NOT truth']
            for j,value in enumerate(values):text(view,value,1440,115+j*34,.48,color if j==0 else (235,235,235))
            if i in manual and row['center'] is not None:
                delta=np.linalg.norm(np.asarray(row['center'])-manual[i]['center']);text(view,f'Manual image-center delta: {delta:.3f}px',980,565,.53,(255,225,70))
            else:text(view,'Manual truth shown only on labeled frames.',980,565,.53)
            if fit and fit.get('geometry_family')=='mapped_internal_reflection':text(view,f'Mapping extrapolation: {fit["mapping_outside_empirical_box"]}',980,596,.54,(230,135,230))
            elif row['center'] is not None and control:
                delta=np.linalg.norm(np.asarray(row['center'])-control['center']);text(view,f'Current-to-control delta: {delta:.3f}px (not accuracy)',980,596,.5)
            x=xs[i];cv2.line(view,(x,650),(x,1030),(245,245,245),2)
            writer.push(view,row['time_s'],'full_source_clip')
            if i in [51,113,156,199,215,380,598,651,670,801,838,947,953]:cv2.imwrite(str(a.output/f'F{i:04d}.jpg'),view)
    report=writer.close();(a.output/'export.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
