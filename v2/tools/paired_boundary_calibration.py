"""Manual pseudo/outer pairing and observable bearing features, research only.

Manual image ellipse centers are not certified 3D sphere-center projections.
Range and camera-Z depth are distinct optional context fields. No unknown
distance is inferred from a housing measurement or silently filled with 0.13 m.
"""
import hashlib
import csv
from fractions import Fraction
import json
import math
import cv2
import numpy as np
from pixel_bearing import PixelBearing
from refine_support_ellipse import model,rectangle,ellipse_residual


class PairGeometry:
    def __init__(self,config):
        self.config=config;self.bearing=PixelBearing(config)
        c=config['camera'];self.fingerprint=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    def center(self,point):
        estimate=self.bearing.estimate(point)
        if not estimate['estimate_available']:return dict(available=False,reason=estimate['reason'])
        ray=np.asarray(estimate['ray_camera'])
        return dict(available=True,pixel=list(map(float,point)),normalized_xy=(ray[:2]/ray[2]).tolist(),ray_camera=ray.tolist(),
            alpha_x_rad=math.atan2(float(ray[0]),float(ray[2])),beta_y_rad=math.atan2(float(ray[1]),float(ray[2])),
            offaxis_rad=math.atan2(float(np.linalg.norm(ray[:2])),float(ray[2])),camera_model_fingerprint=self.fingerprint,
            angle_valid=False,reason='candidate_ray_through_image_reference_center')

    def ellipse(self,e,batch_rays=False):
        out=self.center(e['center'])
        if not out['available']:return out
        a,b=np.asarray(e['diameters'],float)/2;angle=math.radians(e['angle_deg']);co,si=math.cos(angle),math.sin(angle)
        theta=np.arange(32)*(2*math.pi/32);u,v=np.cos(theta),np.sin(theta);cx,cy=e['center']
        points=np.c_[cx+a*u*co-b*v*si,cy+a*u*si+b*v*co]
        rays=self.bearing.camera.rays(points) if batch_rays else np.array([self.bearing.camera.ray(p) for p in points]);center_ray=np.asarray(out['ray_camera'])
        angular=np.arccos(np.clip(rays@center_ray,-1,1))
        return dict(out,diameters_px=list(map(float,e['diameters'])),angular_radius_proxy_rad=float(np.median(angular)),
            radius_interpretation='median_boundary_ray_angle_about_image_ellipse_center_not_sphere_cone_axis',
            estimated_metric_distance_m=None)

    def residual(self,observed,outer):
        a=self.center(observed);b=self.center(outer)
        if not a['available'] or not b['available']:return dict(available=False)
        uv=np.asarray(a['normalized_xy']);difference=np.asarray(b['normalized_xy'])-uv;r=np.linalg.norm(uv)
        radial=uv/r if r>1e-12 else None
        return dict(available=True,delta_pixel=(np.asarray(outer)-observed).tolist(),
            delta_normalized_xy=difference.tolist(),delta_alpha_x_rad=b['alpha_x_rad']-a['alpha_x_rad'],
            delta_beta_y_rad=b['beta_y_rad']-a['beta_y_rad'],
            radial_delta_normalized=float(difference@radial) if radial is not None else None,
            tangential_delta_normalized=float(difference@np.array([-radial[1],radial[0]])) if radial is not None else None,
            physical_accuracy_qualified=False)


def fit_manual_ellipse(points,crop,image_size):
    p=np.asarray(points,float)
    if p.size==0:return None,dict(reason='fewer_than_eight_points')
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():raise ValueError('Finite Nx2 manual points required')
    if len(p)<8:return None,dict(reason='fewer_than_eight_points')
    origin=np.asarray(crop['origin']);extent=origin+np.asarray(crop['size'])
    if np.any(p<origin) or np.any(p>=extent) or np.any(p<0) or np.any(p>=image_size):raise ValueError('Manual point outside raw crop')
    if len(np.unique(p,axis=0))<8:return None,dict(reason='insufficient_distinct_points')
    try:state=model(cv2.fitEllipseAMS(p.astype(np.float32).reshape(-1,1,2)))
    except cv2.error:return None,dict(reason='ellipse_fit_failed')
    if not np.isfinite(state).all() or min(state[2:4])<2 or 2*max(state[2:4])>max(crop['size']) or np.any(state[:2]<origin) or np.any(state[:2]>=extent):return None,dict(reason='invalid_fit_geometry')
    angles=np.sort(np.mod(np.arctan2(p[:,1]-state[1],p[:,0]-state[0]),2*math.pi))
    gap=float(np.degrees(np.diff(np.r_[angles,angles[0]+2*math.pi]).max()))
    if gap>120:return None,dict(reason='insufficient_angular_coverage',maximum_gap_deg=gap)
    return rectangle(state),dict(reason='manual_points_only',point_residual_p95_px=float(np.quantile(ellipse_residual(p,state),.95)),maximum_gap_deg=gap,physical_accuracy_qualified=False)


def process_annotations(pack,annotations,camera_config):
    if annotations.get('format_version')!=1 or annotations.get('pack_id')!=pack['pack_id']:raise ValueError('Pair annotation pack mismatch')
    geometry=PairGeometry(camera_config)
    if geometry.fingerprint!=pack['camera_model_fingerprint']:raise ValueError('Camera model changed since pack creation')
    samples={s['id']:s for s in pack['samples']};seen=set();rows=[]
    for r in annotations['samples']:
        key=r['id']
        if key not in samples or key in seen:raise ValueError('Unknown or duplicate sample ID')
        seen.add(key);s=samples[key]
        row=dict(id=key,clip=s['clip'],frame=s['frame'],role=s['role'],pair_available=False,measurement_valid=False)
        if type(r.get('reviewed')) is not bool:raise ValueError('Explicit reviewed flag required')
        if not r['reviewed']:rows.append(dict(row,reason='unreviewed'));continue
        reviewer=r.get('reviewer',annotations.get('reviewer',''))
        if not isinstance(reviewer,str) or not reviewer.strip():raise ValueError('Reviewed label requires reviewer')
        row.update(reviewer=reviewer.strip(),reviewed_at=r.get('reviewed_at'),image_sha256=s['image_sha256'],source_sha256=s['source_sha256'],pts=s['pts'],time_base=s['time_base'],context=s['context'])
        if r.get('outer_mode')=='reuse':
            e=s.get('existing_outer_reference')
            if e is None:raise ValueError('Cannot reuse a missing outer annotation')
            outer=e['ellipse'];outer_detail=dict(reason='reused_previous_manual_reference',provenance=e['provenance'])
        elif r.get('outer_mode')=='manual':outer,outer_detail=fit_manual_ellipse(r.get('outer_points_full_px',[]),s['crop'],s['image_size'])
        elif r.get('outer_mode')=='uncertain':outer=None;outer_detail=dict(reason='outer_identity_uncertain')
        else:raise ValueError('Unknown outer annotation mode')
        row.update(outer_ellipse=outer,outer_detail=outer_detail)
        if outer is not None:
            row['outer_features']=geometry.ellipse(outer)
            if s.get('yolo') is not None:row['yolo_to_outer']=geometry.residual(s['yolo']['center'],outer['center'])
        visibility=r.get('pseudo_visibility');kind=r.get('pseudo_kind')
        if visibility not in ['clear','partial','none','multiple','uncertain']:raise ValueError('Explicit pseudo visibility required')
        if kind not in ['internal_reflection','shadow','mixed','other','uncertain']:raise ValueError('Explicit pseudo identity required')
        row.update(pseudo_visibility=visibility,pseudo_kind=kind)
        if visibility!='clear' or kind=='uncertain':rows.append(dict(row,reason='pseudo_not_independently_identified'));continue
        pseudo,detail=fit_manual_ellipse(r.get('pseudo_points_full_px',[]),s['crop'],s['image_size'])
        row.update(pseudo_ellipse=pseudo,pseudo_detail=detail)
        if pseudo is not None:
            row['pseudo_features']=geometry.ellipse(pseudo)
            if s.get('yolo') is not None:row['yolo_to_pseudo']=geometry.residual(s['yolo']['center'],pseudo['center'])
        if outer is None or pseudo is None:rows.append(dict(row,reason='incomplete_manual_pair'));continue
        row.update(pair_available=True,reason='manual_pair_image_reference_only',pseudo_to_outer=geometry.residual(pseudo['center'],outer['center']))
        rows.append(row)
    return dict(format_version=1,pack_id=pack['pack_id'],records=rows,missing_ids=sorted(set(samples)-seen),
        calibration_pair_ids=[r['id'] for r in rows if r['pair_available'] and r['role']=='calibration_review'],
        evaluation_pair_ids=[r['id'] for r in rows if r['pair_available'] and r['role']=='evaluation_review'],
        camera_model_fingerprint=geometry.fingerprint,physical_accuracy_qualified=False,distance_dependence_identified=False)


def write_frame_features(path,pack,processed=None):
    """CSV is a frame-indexed research table, not the qualified angle packet."""
    by={r['id']:r for r in processed['records']} if processed else {}
    fields=['id','role','clip','frame','pts','time_base_num','time_base_den','video_timestamp_ns','timestamp_reference','camera_model_fingerprint','context_id',
        'yolo_setting','yolo_alpha_x_rad','yolo_beta_y_rad','yolo_offaxis_rad','outer_alpha_x_rad','outer_beta_y_rad','outer_offaxis_rad','outer_angular_radius_proxy_rad',
        'pseudo_alpha_x_rad','pseudo_beta_y_rad','pseudo_offaxis_rad','pseudo_angular_radius_proxy_rad','pseudo_kind','pair_available',
        'optical_center_to_ball_range_m','optical_center_to_ball_z_m','body_front_to_ball_estimate_m','distance_qualified','angle_valid']
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for s in pack['samples']:
            r=by.get(s['id'],{});yolo=s.get('yolo_features') or {};outer=r.get('outer_features',s.get('existing_outer_features')) or {};pseudo=r.get('pseudo_features') or {}
            # Reviewed uncertainty must not silently fall back to an old reference.
            if r.get('reason')!='unreviewed' and 'outer_ellipse' in r and r['outer_ellipse'] is None:outer={}
            row=dict(id=s['id'],role=s['role'],clip=s['clip'],frame=s['frame'],pts=s['pts'],time_base_num=s['time_base'][0],time_base_den=s['time_base'][1],
                video_timestamp_ns=round(Fraction(s['pts']*s['time_base'][0],s['time_base'][1])*10**9),timestamp_reference='video_pts_not_exposure',
                camera_model_fingerprint=pack['camera_model_fingerprint'],context_id=s['context']['context_id'],yolo_setting=s['yolo']['setting'] if s.get('yolo') else None,
                pseudo_kind=r.get('pseudo_kind'),pair_available=r.get('pair_available',False),optical_center_to_ball_range_m=s['context']['optical_center_to_ball_range_m'],
                optical_center_to_ball_z_m=s['context']['optical_center_to_ball_z_m'],body_front_to_ball_estimate_m=s['context']['mounting_note']['body_front_to_ball_estimate_m'],distance_qualified=False,angle_valid=False)
            for prefix,features in [('yolo',yolo),('outer',outer),('pseudo',pseudo)]:
                for key in ['alpha_x_rad','beta_y_rad','offaxis_rad']:row[prefix+'_'+key]=features.get(key)
                if prefix!='yolo':row[prefix+'_angular_radius_proxy_rad']=features.get('angular_radius_proxy_rad')
            writer.writerow(row)
