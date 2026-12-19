"""Frozen reviewed scale envelopes indexed by along-rail position and relative pitch.

This table verifies a candidate; it never learns from tracker output or proves
ball identity. Interpolation needs a reviewed four-corner cell; no extrapolation.
"""
from copy import deepcopy
import numpy as np
from trough_width_reference import local_trough_width


CONTEXT_KEYS=('image_size','coordinate_space','optics_state_id','geometry_id','sensor_roi_px')
FLAGS=('outer_boundary_reviewed','independent_of_tracker','interpolation_validated',
       'trough_edge_pair_reviewed','pose_coverage_validated')


class DynamicScaleReference:
    def __init__(self,config):
        self.config=deepcopy(config);c=self.config
        if c.get('format_version')!=1 or c.get('kind')!='position_pitch_scale_grid':
            raise ValueError('Unsupported dynamic scale reference')
        if type(c.get('synthetic_only')) is not bool:raise ValueError('Explicit synthetic_only required')
        if any(type(c['qualification'].get(k)) is not bool for k in FLAGS):
            raise ValueError('Explicit scale qualification flags required')
        self.computable=all(c['qualification'][k] for k in FLAGS)
        self.qualified=self.computable and not c['synthetic_only']
        if not self.computable:return
        self.context=c['context']
        if any(self.context.get(k) is None for k in CONTEXT_KEYS):raise ValueError('Complete scale context required')
        if self.context['coordinate_space']!='delivered_raw_pixels':raise ValueError('Expected delivered raw pixels')
        size=self.context['image_size'];roi=self.context['sensor_roi_px']
        if len(size)!=2 or any(type(v) is not int or v<=0 for v in size):raise ValueError('Invalid image size')
        if len(roi)!=4 or any(type(v) is not int for v in roi) or min(roi[:2])<0 or min(roi[2:])<=0:
            raise ValueError('Invalid sensor ROI')
        if any(not isinstance(self.context[k],str) or not self.context[k] for k in ('geometry_id','optics_state_id')):
            raise ValueError('Explicit optics and geometry IDs required')
        self.s=np.asarray(c['s_m'],float);self.pitch=np.asarray(c['pitch_rad'],float)
        for axis in [self.s,self.pitch]:
            if axis.ndim!=1 or len(axis)<2 or not np.isfinite(axis).all() or np.any(np.diff(axis)<=0):
                raise ValueError('Strictly increasing scale axes required')
        self.bounds=np.asarray(c['diameter_ratio_intervals'],float)
        if self.bounds.shape!=(len(self.pitch),len(self.s),2,2) or not np.isfinite(self.bounds).all():
            raise ValueError('Expected [pitch][position][minor/major][low/high] intervals')
        if np.any(self.bounds<=0) or np.any(self.bounds[...,0]>self.bounds[...,1]):raise ValueError('Invalid scale bounds')
        evidence=np.asarray(c['evidence'],object)
        if evidence.shape!=(len(self.pitch),len(self.s)) or any(not isinstance(v,str) or not v.strip() for v in evidence.flat):
            raise ValueError('Every grid corner needs independent evidence')
        self.evidence=evidence
        self.cells=np.asarray(c['validated_cells'],object)
        if self.cells.shape!=(len(self.pitch)-1,len(self.s)-1) or any(type(v) is not bool for v in self.cells.flat):
            raise ValueError('Explicit validated interpolation cells required')
        self.gaps=np.asarray([c['max_s_gap_m'],c['max_pitch_gap_rad']],float)
        if not np.isfinite(self.gaps).all() or np.any(self.gaps<=0):raise ValueError('Invalid scale interpolation gaps')
        if not isinstance(c.get('edge_pair_id'),str) or not c['edge_pair_id']:raise ValueError('Explicit edge pair required')

    def evaluate(self,s_m,pitch_rad,ellipse,context,trough_frame):
        out=dict(reference_id=self.config['reference_id'],consistent=False,reference_qualified=self.qualified,
                 measurement_valid=False,probability=None)
        def reject(reason):return out|dict(reason=reason)
        if not self.computable:return reject('unqualified_dynamic_scale_reference')
        if context is None or any(context.get(k)!=self.context[k] for k in CONTEXT_KEYS):return reject('scale_context_mismatch')
        if s_m is None or pitch_rad is None or not np.isfinite([s_m,pitch_rad]).all():return reject('missing_position_or_pitch')
        if not self.s[0]<=s_m<=self.s[-1] or not self.pitch[0]<=pitch_rad<=self.pitch[-1]:return reject('outside_position_pitch_coverage')
        # A knot on a shared boundary uses the cell to its right (upper edge
        # uses the final cell). A complete reviewed cell is required even there.
        i=min(int(np.searchsorted(self.s,s_m,side='right'))-1,len(self.s)-2)
        j=min(int(np.searchsorted(self.pitch,pitch_rad,side='right'))-1,len(self.pitch)-2)
        if not self.cells[j,i]:return reject('unvalidated_position_pitch_cell')
        ds=self.s[i+1]-self.s[i];dp=self.pitch[j+1]-self.pitch[j]
        if ds>self.gaps[0] or dp>self.gaps[1]:return reject('unvalidated_position_pitch_gap')
        try:
            center=np.asarray(ellipse['center'],float);diameters=np.sort(np.asarray(ellipse['diameters'],float))
        except (KeyError,TypeError,ValueError):return reject('invalid_candidate_ellipse')
        if center.shape!=(2,) or diameters.shape!=(2,) or not np.isfinite(np.r_[center,diameters]).all() or min(diameters)<=0:
            return reject('invalid_candidate_ellipse')
        if not (0<=center[0]<self.context['image_size'][0] and 0<=center[1]<self.context['image_size'][1]):
            return reject('invalid_candidate_ellipse')
        if not trough_frame or not trough_frame.get('valid') or trough_frame.get('edge_pair_id')!=self.config['edge_pair_id']:
            return reject('no_supported_trough_width')
        width=local_trough_width(trough_frame,center)
        if width is None:return reject('outside_trough_edge_coverage')
        u=(s_m-self.s[i])/ds;v=(pitch_rad-self.pitch[j])/dp
        bounds=((1-v)*((1-u)*self.bounds[j,i]+u*self.bounds[j,i+1])
                +v*((1-u)*self.bounds[j+1,i]+u*self.bounds[j+1,i+1]))
        observed=diameters/width
        match=bool(np.all(observed>=bounds[:,0]) and np.all(observed<=bounds[:,1]))
        return out|dict(consistent=match,reason='dynamic_scale_consistent' if match else 'scale_mismatch',
            synthetic_only=self.config['synthetic_only'],s_m=float(s_m),pitch_rad=float(pitch_rad),
            local_width_px=width,observed_scale=observed.tolist(),expected_scale_intervals=bounds.tolist(),
            evidence=self.evidence[j:j+2,i:i+2].ravel().tolist())
