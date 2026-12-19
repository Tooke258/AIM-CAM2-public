"""Offline diagnostics. Truth is used only here; no measurements are fed back to tracking."""
import csv
import math
from pathlib import Path

import numpy as np
from evaluate_tracking import describe


def projection(c,k,r):
    inv=np.linalg.inv(k);q=inv.T@(np.eye(3)*(c@c-r*r)-np.outer(c,c))@inv
    a=q[:2,:2];b=q[:2,2];h=-np.linalg.solve(a,b)
    shape=np.linalg.inv(a)*(b@np.linalg.solve(a,b)-q[2,2])
    return (k@c)[:2]/c[2],h,np.linalg.det(shape)**.25


def residual_jacobian(points,c,k,r):
    inv=np.linalg.inv(k);rays=np.column_stack([points,np.ones(len(points))])@inv.T
    rr=np.sum(rays*rays,axis=1);cr=rays@c;cc=c@c-r*r
    br=rays*cc-cr[:,None]*c
    gradient=2*np.hypot(br@inv[:,0],br@inv[:,1]);gradient=np.maximum(gradient,1e-15)
    residual=(cc*rr-cr*cr)/gradient
    jacobian=2*(rr[:,None]*c-cr[:,None]*rays)/gradient[:,None]
    return residual,jacobian


def frame_fit(points,center,radius,k,r,minimum_arc=200):
    """Data-only XYZ fit, no temporal prior; uses production-selected edges and seed."""
    if len(points)<20 or not radius>2:return None
    c=np.linalg.inv(k)@np.array([*center,1.])*math.sqrt(k[0,0]*k[1,1])*r/radius
    def cost(e):
        a=np.abs(e);return float(np.sum(np.where(a<=.8,.5*a*a,.8*(a-.4))))
    for _ in range(15):
        e,j=residual_jacobian(points,c,k,r);weight=np.minimum(1.,.8/np.maximum(1e-9,np.abs(e)))
        step=np.linalg.lstsq(j.T@(weight[:,None]*j),-j.T@(weight*e),rcond=None)[0]
        if not np.all(np.isfinite(step)):return None
        previous=cost(e);accepted=False
        for scale in [1.,.5,.25,.125,.0625]:
            trial=c+step*scale
            if trial[2]<=r*1.01:continue
            if cost(residual_jacobian(points,trial,k,r)[0])<=previous+1e-12:
                c=trial;accepted=True;break
        if not accepted or np.linalg.norm(step*scale)<1e-8:break
    e,j=residual_jacobian(points,c,k,r);keep=np.abs(e)<=1.2
    if sum(keep)<20:return None
    _,h,_=projection(c,k,r)
    angle=np.sort(np.arctan2(points[keep,1]-h[1],points[keep,0]-h[0]))
    span=360-np.max(np.diff(np.r_[angle,angle[0]+2*np.pi]))*180/np.pi
    rms=float(np.sqrt(np.mean(e[keep]**2)));eigen=np.linalg.eigvalsh(j[keep].T@j[keep])
    condition=float(eigen[-1]/max(1e-12,eigen[0]))
    accepted=bool(span>=minimum_arc and rms<=.65 and sum(keep)>=.75*len(points) and condition<=1e6)
    return dict(center=c,accepted=accepted,rms=rms,span=float(span),condition=condition)


def backward_derivatives(positions,dt):
    p=np.asarray(positions)
    return (3*p[-1]-4*p[-2]+p[-3])/(2*dt),(2*p[-1]-5*p[-2]+4*p[-3]-p[-4])/(dt*dt)


def evaluate(run,truth,profile,max_timestamp_error_s=1e-6):
    run=Path(run);rows=list(csv.DictReader((run/'sphere_track.csv').open()))
    diagnostics=list(csv.DictReader((run/'sphere_diagnostics.csv').open()))
    assert len(rows)==len(truth)==len(diagnostics)
    grouped=[[] for _ in rows]
    for e in csv.DictReader((run/'sphere_edges.csv').open()):grouped[int(e['frame'])].append([float(e['x']),float(e['y'])])
    a=profile['assumed_intrinsics'];k=np.array([[a['fx_px'],0,a['cx_px']],[0,a['fy_px'],a['cy_px']],[0,0,1.]])
    radius=profile['ball_diameter_m']/2
    keys=['template_peak_px','used_template_peak_px','prior_center_px','edge_absolute_truth_residual_px',
        'frame_only_position_m','posterior_position_m','posterior_center_px','valid_all_visibility_position_m',
        'frame_only_velocity_m_s','posterior_velocity_matched_m_s','frame_only_acceleration_m_s2',
        'posterior_acceleration_matched_m_s2','posterior_velocity_m_s','posterior_acceleration_m_s2',
        'next_position_m','next_position_without_extrapolation_m','position_nees']
    values={k:[] for k in keys};raw=[None]*len(rows);raw_valid=[False]*len(rows)
    counts=dict(frames=len(rows),full_frames=0,full_accepted=0,full_accurate_2mm=0,full_frame_only_accepted=0,
        hidden_frames=0,hidden_accepted=0,partial_frames=0,partial_accepted=0,valid_frames=0,
        high_score_peaks=0,high_score_wrong_peaks=0)
    signed_edges=[];center_errors=[];stage_rows=[];nees_inside=0
    for i,(row,d,g) in enumerate(zip(rows,diagnostics,truth)):
        assert int(row['frame'])==int(d['frame'])==g['frame']==i
        assert abs(float(row['time_s'])-g['time_s'])<=max_timestamp_error_s
        c=np.array([g[f'camera_{axis}_m'] for axis in 'xyz']);true_pixel,true_ellipse,_=projection(c,k,radius)
        estimate=np.array([float(row[f'camera_{axis}_m']) for axis in 'xyz']);error=float(np.linalg.norm(estimate-c))
        full=g['visible']==1 and g['partial']==0;accepted=row['accepted']=='1';valid=row['state_valid']=='1'
        counts['full_frames']+=full;counts['full_accepted']+=full and accepted
        counts['full_accurate_2mm']+=full and accepted and error<=.002
        counts['hidden_frames']+=not g['visible'];counts['hidden_accepted']+=not g['visible'] and accepted
        counts['partial_frames']+=g['partial'];counts['partial_accepted']+=g['partial']==1 and accepted
        counts['valid_frames']+=valid
        peak=np.array([float(d['template_x']),float(d['template_y'])]);peak_error=float(np.linalg.norm(peak-true_ellipse))
        if full:
            values['template_peak_px'].append(peak_error)
            if d['template_used']=='1':values['used_template_peak_px'].append(peak_error)
            values['prior_center_px'].append(math.hypot(float(d['prior_center_x'])-true_pixel[0],float(d['prior_center_y'])-true_pixel[1]))
            if float(d['template_score'])>.9:
                counts['high_score_peaks']+=1;counts['high_score_wrong_peaks']+=peak_error>5
        if valid and i>=30:values['valid_all_visibility_position_m'].append(error)
        points=np.array(grouped[i]).reshape(-1,2)
        fit=frame_fit(points,[float(d['edge_search_x']),float(d['edge_search_y'])],float(d['prior_radius_px']),k,radius,profile['minimum_arc_degrees'])
        if fit:raw[i]=fit['center'];raw_valid[i]=fit['accepted'] and full
        if full:
            if len(points):
                residual,_=residual_jacobian(points,c,k,radius)
                values['edge_absolute_truth_residual_px'].extend(abs(residual));signed_edges.extend(residual)
            if raw_valid[i]:
                counts['full_frame_only_accepted']+=1
                values['frame_only_position_m'].append(float(np.linalg.norm(raw[i]-c)))
            if accepted:
                values['posterior_position_m'].append(error)
                diff=np.array([float(row['center_x']),float(row['center_y'])])-true_pixel
                values['posterior_center_px'].append(float(np.linalg.norm(diff)));center_errors.append(diff)
        if valid and full and i>=30:
            for token,suffix,name in [('v','m_s','velocity_m_s'),('a','m_s2','acceleration_m_s2')]:
                predicted=np.array([float(row[f'camera_{token}{axis}_{suffix}']) for axis in 'xyz'])
                actual=np.array([g[f'camera_{token}{axis}_{suffix}'] for axis in 'xyz'])
                if g['derivative_valid']:values['posterior_'+name].append(float(np.linalg.norm(predicted-actual)))
            if row['prediction_valid']=='1':
                nc=np.array([g[f'next_camera_{axis}_m'] for axis in 'xyz'])
                pc=np.array([float(row[f'next_camera_{axis}_m']) for axis in 'xyz'])
                values['next_position_m'].append(float(np.linalg.norm(pc-nc)))
                values['next_position_without_extrapolation_m'].append(float(np.linalg.norm(estimate-nc)))
            cov=np.array([[float(d['p_xx']),float(d['p_xy']),float(d['p_xz'])],
                [float(d['p_xy']),float(d['p_yy']),float(d['p_yz'])],[float(d['p_xz']),float(d['p_yz']),float(d['p_zz'])]])
            if np.linalg.eigvalsh(cov)[0]>0:
                nees=float((estimate-c)@np.linalg.solve(cov,estimate-c));values['position_nees'].append(nees);nees_inside+=nees<=7.814727903
            if i>=3 and all(raw_valid[i-3:i+1]) and all(t['derivative_valid'] for t in truth[i-3:i+1]):
                rv,ra=backward_derivatives(raw[i-3:i+1],g['time_s']-truth[i-1]['time_s'])
                for rvalue,token,suffix,name in [(rv,'v','m_s','velocity_m_s'),(ra,'a','m_s2','acceleration_m_s2')]:
                    actual=np.array([g[f'camera_{token}{axis}_{suffix}'] for axis in 'xyz'])
                    filtered=np.array([float(row[f'camera_{token}{axis}_{suffix}']) for axis in 'xyz'])
                    values['frame_only_'+name].append(float(np.linalg.norm(rvalue-actual)))
                    values['posterior_'+name.split('_')[0]+'_matched_'+suffix].append(float(np.linalg.norm(filtered-actual)))
        stage_rows.append(dict(frame=i,complete=int(full),production_accepted=int(accepted),state_valid=int(valid),
            template_peak_error_px=peak_error,posterior_position_error_m=error,
            frame_only_accepted=int(bool(fit and fit['accepted'])),
            frame_only_position_error_m=float(np.linalg.norm(raw[i]-c)) if fit else '',
            frame_only_rms_px=fit['rms'] if fit else ''))
    with (run/'stage_errors.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stage_rows[0]));w.writeheader();w.writerows(stage_rows)
    recovery=[]
    for i in range(1,len(truth)-4):
        if not truth[i]['visible'] or truth[i-1]['visible']:continue
        found=None
        for first in range(i,len(truth)-4):
            if all(stage_rows[j]['complete'] and stage_rows[j]['production_accepted'] and stage_rows[j]['posterior_position_error_m']<=.002 for j in range(first,first+5)):
                found=truth[first]['time_s']-truth[i]['time_s'];break
        recovery.append(dict(first_visible_frame=i,recovery_delay_s=found))
    result=dict(**counts,full_observation_rate=counts['full_accepted']/max(1,counts['full_frames']),
        maximum_reference_time_error_s=max(abs(float(r['time_s'])-g['time_s']) for r,g in zip(rows,truth)),
        full_accurate_rate_2mm=counts['full_accurate_2mm']/max(1,counts['full_frames']),
        valid_rate=counts['valid_frames']/len(rows),recovery=recovery,
        edge_signed_mean_px=float(np.mean(signed_edges)) if signed_edges else None,
        center_signed_mean_xy_px=np.mean(center_errors,axis=0).tolist() if center_errors else None,
        empirical_position_ellipsoid_95_coverage=nees_inside/len(values['position_nees']) if values['position_nees'] else None,
        **{k:describe(v) for k,v in values.items()})
    return result
