"""Independent, installation-specific silhouette scale intervals on a fixed rail.

Pass/fail compatibility is not a calibrated probability or proof of identity.
No online update from tracker outputs is permitted by this interface.
"""
import bisect
from copy import deepcopy
import numpy as np


CONTEXT_KEYS=('image_size','coordinate_space','optics_state_id','rail_pose_id','sensor_roi_px')


class BoundaryScaleReference:
    def __init__(self,config):
        config=deepcopy(config)
        if config.get('format_version')!=1:raise ValueError('Unsupported scale reference version')
        self.config=config;self.context=config['context'];self.knots=config['knots']
        flags=config['qualification']
        for key in ('outer_boundary_reviewed','independent_of_tracker','interpolation_validated'):
            if type(flags.get(key)) is not bool:raise ValueError('Scale qualification flags must be explicit booleans')
        self.unit=config.get('scale_unit','pixels')
        if self.unit not in ('pixels','local_trough_width'):raise ValueError('Unknown scale unit')
        self.qualified=all(flags[k] for k in ('outer_boundary_reviewed','independent_of_tracker','interpolation_validated'))
        if self.unit=='local_trough_width':
            if type(flags.get('trough_edge_pair_reviewed')) is not bool:raise ValueError('Trough edge review flag is required')
            self.qualified=self.qualified and flags['trough_edge_pair_reviewed']
        self.interval_keys=('minor_diameter_px','major_diameter_px') if self.unit=='pixels' else ('minor_diameter_ratio','major_diameter_ratio')
        if not self.qualified:return
        if any(key not in self.context or self.context[key] is None for key in CONTEXT_KEYS):
            raise ValueError('Qualified reference requires complete capture context')
        if self.context['coordinate_space']!='delivered_raw_pixels':raise ValueError('Expected delivered raw pixels')
        size=self.context['image_size'];roi=self.context['sensor_roi_px']
        if len(size)!=2 or any(type(v) is not int or v<=0 for v in size):raise ValueError('Invalid image size')
        if len(roi)!=4 or any(type(v) is not int for v in roi) or min(roi[:2])<0 or min(roi[2:])<=0:raise ValueError('Invalid sensor ROI')
        if any(not isinstance(self.context[k],str) or not self.context[k] for k in ('optics_state_id','rail_pose_id')):
            raise ValueError('Optics and rail pose IDs must be explicit')
        rail=config['rail_image'];self.origin=np.asarray(rail['origin_px'],float);axis=np.asarray(rail['direction'],float)
        self.corridor=np.asarray(rail['perpendicular_interval_px'],float)
        if self.origin.shape!=(2,) or axis.shape!=(2,) or not np.isfinite(np.r_[self.origin,axis]).all() or np.linalg.norm(axis)<1e-12:
            raise ValueError('Invalid rail image coordinates')
        self.axis=axis/np.linalg.norm(axis);self.normal=np.array([-self.axis[1],self.axis[0]])
        if self.corridor.shape!=(2,) or not np.isfinite(self.corridor).all() or self.corridor[0]>self.corridor[1]:raise ValueError('Invalid rail corridor')
        self.max_gap=config['max_interpolation_gap_px']
        if not np.isfinite(self.max_gap) or self.max_gap<=0:raise ValueError('Interpolation gap must be positive')
        if len(self.knots)<2:raise ValueError('At least two reviewed scale knots are required')
        self.q=[]
        for knot in self.knots:
            q=knot['q_px']
            if not np.isfinite(q) or (self.q and q<=self.q[-1]):raise ValueError('Scale knots must strictly increase')
            self.q.append(float(q))
            for key in self.interval_keys:
                interval=np.asarray(knot[key],float)
                if interval.shape!=(2,) or not np.isfinite(interval).all() or not 0<interval[0]<=interval[1]:raise ValueError('Invalid scale interval')
            if not isinstance(knot.get('evidence'),str) or not knot['evidence'].strip():raise ValueError('Every scale knot needs independent evidence provenance')

    def evaluate(self,ellipse,context,trough_frame=None):
        result=dict(reference_id=self.config['reference_id'],consistent=False,reference_qualified=self.qualified,
                    probability=None,measurement_valid=False)
        if not self.qualified:return result|dict(reason='unqualified_scale_reference')
        if context is None or any(context.get(k)!=self.context[k] for k in CONTEXT_KEYS):
            return result|dict(reason='scale_context_mismatch')
        try:center=np.asarray(ellipse['center'],float);diameters=np.sort(np.asarray(ellipse['diameters'],float))
        except (KeyError,TypeError,ValueError):return result|dict(reason='invalid_candidate_ellipse')
        if center.shape!=(2,) or diameters.shape!=(2,) or not np.isfinite(np.r_[center,diameters]).all() or min(diameters)<=0:
            return result|dict(reason='invalid_candidate_ellipse')
        if self.unit=='local_trough_width':
            if trough_frame is None or not trough_frame.get('valid') or trough_frame.get('edge_pair_id')!=self.config['edge_pair_id']:
                return result|dict(reason='no_supported_trough_width')
            from trough_width_reference import local_trough_width
            width=local_trough_width(trough_frame,center)
            if width is None:return result|dict(reason='outside_trough_edge_coverage')
            diameters=diameters/width
            result.update(local_trough_width_px=width,scale_unit=self.unit)
        q=float((center-self.origin)@self.axis);perp=float((center-self.origin)@self.normal)
        result.update(q_px=q,perpendicular_px=perp,observed_scale=diameters.tolist(),scale_unit=self.unit)
        if not self.corridor[0]<=perp<=self.corridor[1]:return result|dict(reason='outside_reference_corridor')
        if not self.q[0]<=q<=self.q[-1]:return result|dict(reason='outside_scale_coverage')
        j=bisect.bisect_left(self.q,q)
        if j<len(self.q) and q==self.q[j]:a=b=self.knots[j];weight=0.
        else:
            a,b=self.knots[j-1:j+1]
            if b['q_px']-a['q_px']>self.max_gap:return result|dict(reason='unvalidated_interpolation_gap')
            weight=(q-a['q_px'])/(b['q_px']-a['q_px'])
        bounds=np.array([(1-weight)*np.asarray(a[k])+weight*np.asarray(b[k]) for k in self.interval_keys])
        match=bool(np.all(diameters>=bounds[:,0]) and np.all(diameters<=bounds[:,1]))
        return result|dict(consistent=match,reason='scale_consistent' if match else 'scale_mismatch',
            expected_scale_intervals=bounds.tolist(),ratio_to_interval_midpoint=(diameters/bounds.mean(axis=1)).tolist(),
            evidence=[a['evidence']] if a is b else [a['evidence'],b['evidence']])
