"""Research-only pseudo mapping fallback, direct baseline observations untouched.

Mapped image centers are indirect estimates, with empirical extrapolation
reported separately. They are never relabeled as observed sphere outer edges.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import av
import cv2
import numpy as np
from paired_boundary_calibration import PairGeometry
from pseudo_boundary_detector import detect_pseudo_boundary
from fit_pseudo_outer_mapping import predict_mapping
from trough_strip_reference import detect_trough_strip
from tracking_status_dashboard import StatusDashboard,longest_false_run
import tracking_status_dashboard as dashboard_module
from render_boundary_comparisons import Video
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


class MappingDashboard(StatusDashboard):
    def __init__(self,base,rows):
        # Rendering palette only; the tracker and business packets are untouched.
        dashboard_module.COLORS.update(MAPPED=(240,200,90),MAPPED_EXTRAP=(220,150,245))
        super().__init__(base,rows)
        cv2.rectangle(self.canvas,(0,630),(1919,680),(27,23,19),-1)
        self.text(self.canvas,'Green direct | Magenta indirect mapped point | Amber coarse | Mapping remains unqualified',24,657,.68)
        for label,y in [('Baseline direct',695),('Direct + mapped',733)]:
            cv2.rectangle(self.canvas,(0,y),(219,y+28),(27,23,19),-1);self.text(self.canvas,label,20,y+22,.59)
        for i,row in enumerate(rows):
            if row.get('indirect_mapping_used'):
                end=self.xs[i+1] if i+1<self.n else 1880
                cv2.rectangle(self.canvas,(self.xs[i],733),(max(self.xs[i],end),759),(220,150,245),-1)
        for dim,y0,y1 in [(0,825,900),(1,930,1005)]:
            values=[c[dim] for r in rows for c in [r['lock']['coarse_center'],r['center']] if c is not None]
            lo,hi=(min(values),max(values)) if values else (0.,1.)
            pad=max(5.,.1*(hi-lo));lo-=pad;hi+=pad
            for i,row in enumerate(rows):
                if row.get('indirect_mapping_used'):
                    y=round(y1-(row['center'][dim]-lo)/(hi-lo)*(y1-y0))
                    cv2.circle(self.canvas,(self.xs[i],y),1,(220,150,245),-1)
        cv2.rectangle(self.canvas,(0,1040),(1919,1079),(27,23,19),-1)
        self.text(self.canvas,'ORANGE ellipse: observed pseudo | MAGENTA cross: mapped image reference | CYAN: sparse manual reference',24,1063,.64)

    def render_frame(self,image,i,manual=None):
        row=self.rows[i];marked=image.copy();pseudo=row.get('pseudo_observation_ellipse')
        if pseudo:cv2.ellipse(marked,(tuple(pseudo['center']),tuple(pseudo['diameters']),pseudo['angle_deg']),(40,190,255),2,cv2.LINE_AA)
        if manual:
            e=manual['outer_ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(255,220,80),2,cv2.LINE_AA)
        canvas=super().render(marked,i);cv2.rectangle(canvas,(0,0),(1919,62),(28,24,35),-1)
        suffix='NOT a direct outer-edge observation' if row.get('indirect_mapping_used') else 'baseline direct candidate preserved' if row['center'] is not None else 'no outer-center candidate'
        self.text(canvas,f'RESEARCH ONLY | F{i:04d} | {row["time_s"]:.3f}s | {row["lock"]["state"]} | {suffix}',24,36,.73,(220,170,245))
        cv2.rectangle(canvas,(1430,85),(1919,530),(27,23,19),-1)
        values=[f'State: {row["lock"]["state"]}',f'Raw detector: {row["raw_coarse_count"]} -> {row["kept_coarse_count"]}',
            f'Baseline direct: {int(self.base[i]["center"] is not None)}',f'Available center: {int(row["center"] is not None)}',
            f'Current target: {int(row["lock"]["current_target_observed"])}',f'Available-center gap: {row["fine_missing_run"]}',
            f'Target gap: {row["target_missing_run"]}',f'Indirect estimate used: {int(row.get("indirect_mapping_used",False))}']
        for j,value in enumerate(values):self.text(canvas,value,1440,105+j*35,.49)
        for j in range(0,len(row['recovery_reason']),42):self.text(canvas,row['recovery_reason'][j:j+42],1440,415+(j//42)*25,.43)
        corrected=row.get('mapped_candidate_center')
        if corrected is not None:
            cv2.drawMarker(canvas,(round(corrected[0]/2),70+round(corrected[1]/2)),(220,150,245),cv2.MARKER_CROSS,16,2)
            target=row['lock']['coarse_center'] or row['center'];cx,cy=np.clip(np.rint(target).astype(int),[110,110],np.array(image.shape[1::-1])-111)
            zoom=(round(980+2*(corrected[0]-cx+110)),round(90+2*(corrected[1]-cy+110)))
            cv2.drawMarker(canvas,zoom,(220,150,245),cv2.MARKER_CROSS,23,2)
        cv2.rectangle(canvas,(980,535),(1919,628),(27,23,19),-1)
        self.text(canvas,f'Pseudo available: {int(pseudo is not None)} | mapping extrapolation: {row.get("mapping_outside_empirical_box")}',980,563,.56)
        if manual and corrected is not None:
            error=np.linalg.norm(np.asarray(corrected)-manual['outer_ellipse']['center'])
            self.text(canvas,f'Mapped-to-manual image center delta: {error:.3f} px (this labeled frame only)',980,595,.56,(255,220,80))
        else:self.text(canvas,'No manual reference interpolated; qualified angle_valid remains false.',980,595,.56)
        return canvas


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['video','upstream','detector','mapping','camera-config','pairs','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--render',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    base=read(a.upstream/'observations.json');meta=read(a.upstream/'summary.json');envelope=read(a.detector);mapping=read(a.mapping);geometry=PairGeometry(read(a.camera_config))
    if sha(a.video)!=meta['source_sha256'] or geometry.fingerprint!=mapping['camera_model_fingerprint']:raise ValueError('Source/model mismatch')
    a.output.mkdir(parents=True,exist_ok=False);source_names=['replay_pseudo_mapping.py','pseudo_boundary_detector.py','fit_pseudo_outer_mapping.py','paired_boundary_calibration.py','refine_support_ellipse.py','tracking_status_dashboard.py']
    frozen={n:sha(Path(__file__).parent/n) for n in source_names};(a.output/'sources').mkdir()
    for n in source_names:shutil.copyfile(Path(__file__).parent/n,a.output/'sources'/n)
    (a.output/'frozen-before-run.json').write_text(json.dumps(dict(algorithm_sha256=frozen,detector_sha256=sha(a.detector),mapping_sha256=sha(a.mapping)),indent=2)+'\n')
    rows=[];audit=[];gap=0
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            old=base[i]
            if (i,f.pts,[f.time_base.numerator,f.time_base.denominator])!=(old['frame'],old['pts'],old['time_base']):raise ValueError('Source PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);reference=detect_trough_strip(gray);coarse=old['chosen_coarse']
            fit,detail=detect_pseudo_boundary(gray,coarse,reference,envelope) if coarse else (None,dict(reason='no_current_associated_detection'))
            corrected=None;outside=None;pseudo=None
            if fit:
                pseudo=fit['ellipse'];feature=geometry.ellipse(pseudo);xy=np.asarray(feature['normalized_xy']);bounds=np.asarray(mapping['normalized_xy_bounds']);radius=feature['angular_radius_proxy_rad']
                outside=not bool(np.all(xy>=bounds[:,0]) and np.all(xy<=bounds[:,1]) and mapping['angular_radius_proxy_bounds_rad'][0]<=radius<=mapping['angular_radius_proxy_bounds_rad'][1])
                corrected=geometry.bearing.camera.project([*predict_mapping(mapping,xy),1.]).tolist()
            row=deepcopy(old);used=old['center'] is None and corrected is not None
            if used:
                row.update(center=corrected,ellipse=None,geometry_family='indirect_mapped_pseudo',reason='research_pseudo_mapping_extrapolation' if outside else 'research_pseudo_mapping_in_box',
                    tracking_source='experimental_indirect_pseudo_mapping',measurement_valid=False,prediction_used=False)
                row['lock'].update(state='MAPPED_EXTRAP' if outside else 'MAPPED',precise_center_available=False,precise_center=None)
            row.update(pseudo_observation_ellipse=pseudo,mapped_candidate_center=corrected,mapping_outside_empirical_box=outside,indirect_mapping_used=used,outer_boundary_observed=False if used else old['center'] is not None,
                recovery_reason=detail['reason'])
            gap=0 if row['center'] is not None else gap+1;row['fine_missing_run']=gap
            rows.append(row);audit.append(dict(frame=i,pseudo=detail))
            if i%200==0:print('pseudo mapping',i,'indirect',sum(r['indirect_mapping_used'] for r in rows),flush=True)
    if len(rows)!=len(base):raise ValueError('Incomplete replay')
    if frozen!={n:sha(Path(__file__).parent/n) for n in source_names}:raise ValueError('Source changed during replay')
    changed=[i for i,(old,row) in enumerate(zip(base,rows)) if old['center'] is not None and any(old[k]!=row[k] for k in ['center','ellipse','reason'])]
    summary=dict(frames=len(rows),source_sha256=meta['source_sha256'],baseline_direct_candidates=sum(r['center'] is not None for r in base),current_pseudo_candidates=sum(r['pseudo_observation_ellipse'] is not None for r in rows),
        added_indirect_candidates=sum(r['indirect_mapping_used'] for r in rows),added_indirect_in_box=sum(r['indirect_mapping_used'] and not r['mapping_outside_empirical_box'] for r in rows),
        added_indirect_extrapolation=sum(r['indirect_mapping_used'] and r['mapping_outside_empirical_box'] for r in rows),combined_research_centers=sum(r['center'] is not None for r in rows),changed_existing_direct_frames=changed,
        longest_baseline_direct_gap=longest_false_run([r['center'] is not None for r in base]),longest_combined_research_gap=longest_false_run([r['center'] is not None for r in rows]),
        states=dict(Counter(r['lock']['state'] for r in rows)),adopted=False,measurement_valid=False,angle_valid=False,
        input_sha256={str(q):sha(q) for q in [a.video,a.upstream/'observations.json',a.detector,a.mapping,a.camera_config]},algorithm_sha256=frozen)
    for n,v in [('observations.json',rows),('pseudo-audit.json',audit),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    # Sparse manual labels enter only the render/accuracy audit, after inference.
    manual={r['frame']:r for r in read(a.pairs)['records'] if r['clip']==5 and r['pair_available']}
    summary['sparse_manual_checks']=[dict(frame=i,corrected_center=row['mapped_candidate_center'],manual_difference_px=float(np.linalg.norm(np.asarray(row['mapped_candidate_center'])-manual[i]['outer_ellipse']['center'])) if row['mapped_candidate_center'] is not None else None) for i,row in enumerate(rows) if i in manual]
    if a.render:
        dashboard=MappingDashboard(base,rows);writer=Video(a.output/'pseudo-mapping-status.mp4')
        with av.open(str(a.video)) as source:
            for i,f in enumerate(source.decode(video=0)):
                if (f.pts,[f.time_base.numerator,f.time_base.denominator])!=(rows[i]['pts'],rows[i]['time_base']):raise ValueError('Render PTS mismatch')
                canvas=dashboard.render_frame(f.to_ndarray(format='bgr24'),i,manual.get(i));writer.push(canvas,rows[i]['time_s'],'full_source_clip')
                if i in [647,651,670,801,953]:cv2.imwrite(str(a.output/f'status-F{i:04d}.jpg'),canvas)
        summary['export']=writer.close()
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in summary.items() if k not in ['input_sha256','algorithm_sha256','export']}),flush=True)
    if changed:raise ValueError('Existing direct measurements changed')


if __name__=='__main__':main()
