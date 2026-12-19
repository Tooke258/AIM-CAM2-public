"""Current pixel -> same-clock relative pitch -> rail geometry -> frozen scale gate.

No velocity estimator, predictor, image association or endpoint detector is hidden
in this layer. Geometric candidates and qualified measurements remain separate.
"""
from copy import deepcopy
import numpy as np
from dynamic_scale_reference import DynamicScaleReference
from rail_spatial import PastPitchSamples,RailSpatialSolver


class RailObservationPipeline:
    def __init__(self,spatial_config,scale_config,context,clock,pitch_data=None):
        if spatial_config['rail']['pitch_source']!='samples':raise ValueError('Dynamic deployment requires sampled relative pitch')
        self.solver=RailSpatialSolver(deepcopy(spatial_config));self.scale=DynamicScaleReference(scale_config)
        self.context=deepcopy(context);self.clock=deepcopy(clock);self.last_stamp=None
        self.solver.validate_frame_size(context['image_size'])
        if context.get('coordinate_space')!='delivered_raw_pixels':raise ValueError('Expected full delivered raw pixel coordinates')
        if spatial_config.get('geometry_id')!=context.get('geometry_id'):raise ValueError('Spatial and scale geometry IDs differ')
        if not isinstance(clock.get('clock_id'),str) or not clock['clock_id']:raise ValueError('Explicit frame clock ID required')
        if clock.get('timestamp_reference') not in ('exposure','video_pts','camera_read_return','synthetic_exposure'):
            raise ValueError('Unknown frame time reference')
        if type(clock.get('exposure_timestamp_valid')) is not bool:raise ValueError('Explicit exposure timestamp validity required')
        if clock['exposure_timestamp_valid'] and clock['timestamp_reference']!='exposure':
            raise ValueError('Only actual exposure timestamps can qualify real measurements')
        self.pitch=None if pitch_data is None else PastPitchSamples(pitch_data,clock['clock_id'],spatial_config['gates']['max_pitch_age_ns'])

    def process(self,frame):
        stamp=frame['timestamp_ns']
        if type(stamp) is not int or stamp<0 or (self.last_stamp is not None and stamp<=self.last_stamp):
            raise ValueError('Frame timestamps must increase strictly')
        identity=frame.get('center_projection_qualified',False)
        if type(identity) is not bool:raise ValueError('Explicit boolean center projection qualification required')
        self.last_stamp=stamp
        center=frame.get('center');ellipse=frame.get('ellipse')
        pose=self.pitch.sample(stamp) if self.pitch else dict(valid=False,reason='missing_pitch')
        spatial=self.solver.solve(center,pose)
        scale=dict(consistent=False,reference_qualified=self.scale.qualified,reason='geometry_unavailable',measurement_valid=False)
        if spatial['geometry_valid']:
            try:aligned=bool(np.allclose(np.asarray(ellipse['center'],float),np.asarray(center,float),rtol=0,atol=1e-6))
            except (TypeError,KeyError,ValueError):aligned=False
            if not aligned:scale['reason']='ellipse_center_disagrees_with_observation'
            else:
                scale=self.scale.evaluate(spatial['candidate_along_rail_m'],spatial['pitch_rad'],ellipse,self.context,frame.get('reference'))
        failures=[]
        if not spatial['geometry_valid']:failures.append(spatial['reason'])
        else:
            if not spatial['metric_valid']:failures.append(spatial['reason'])
            if not scale['consistent']:failures.append(scale['reason'])
            if not scale['reference_qualified']:failures.append('unqualified_dynamic_scale_reference')
            if not identity:failures.append('unqualified_current_center_projection')
            if not self.clock['exposure_timestamp_valid']:failures.append('unverified_frame_exposure_time')
        valid=not failures
        return dict(frame=frame['frame'],timestamp_ns=stamp,clock=deepcopy(self.clock),pixel_center=center,
            upstream_reason=frame.get('upstream_reason'),pitch_sample=pose,spatial=spatial,scale=scale,
            metric_valid=valid,reason='qualified_dynamic_rail_observation' if valid else failures[0],
            rejection_reasons=list(dict.fromkeys(failures)),
            along_rail_m=spatial['candidate_along_rail_m'] if valid else None,
            position_camera_m=spatial['candidate_position_camera_m'] if valid else None,
            candidate_along_rail_m=spatial['candidate_along_rail_m'],
            prediction_used=False,velocity_computed=False)
