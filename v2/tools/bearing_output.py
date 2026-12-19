"""Angle-only observation boundary. No rail pose, metric solve or prediction."""
from copy import deepcopy
import hashlib
import json
import math
import numpy as np
from pixel_bearing import PixelBearing


class BearingOutput:
    def __init__(self,camera_config,output_config,clock,image_size):
        self.bearing=PixelBearing(deepcopy(camera_config))
        self.bearing.camera.validate_frame_size(image_size)
        if output_config.get('format_version')!=1 or output_config.get('kind')!='signed_planar_bearing' or output_config.get('unit')!='rad':
            raise ValueError('Expected signed planar bearing configuration in radians')
        if type(output_config.get('axis_reference_qualified')) is not bool:raise ValueError('Axis qualification must be explicit')
        if not isinstance(output_config.get('axis_id'),str) or not output_config['axis_id']:raise ValueError('Explicit angle axis ID required')
        axis=np.asarray(output_config['positive_axis_camera_xy'],float)
        if axis.shape!=(2,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-12:raise ValueError('Invalid transverse camera axis')
        self.axis=axis/np.linalg.norm(axis);self.cross=np.array([-self.axis[1],self.axis[0]])
        self.axis_qualified=output_config['axis_reference_qualified'];self.config=deepcopy(output_config)
        if not isinstance(clock.get('clock_id'),str) or not clock['clock_id']:raise ValueError('Explicit clock ID required')
        if clock.get('timestamp_reference') not in ['exposure','video_pts','camera_read_return','synthetic_exposure']:
            raise ValueError('Unknown timestamp reference')
        if type(clock.get('exposure_timestamp_valid')) is not bool:raise ValueError('Explicit exposure timestamp flag required')
        if clock['exposure_timestamp_valid'] and clock['timestamp_reference']!='exposure':raise ValueError('Only actual exposure time can be qualified')
        self.clock=deepcopy(clock);self.last_frame=None;self.last_stamp=None

    def session(self):
        camera=self.bearing.camera
        model=dict(image_size=list(camera.size),matrix=camera.k.tolist() if camera.k is not None else None,
                   distortion=camera.d.tolist() if camera.d is not None else None,distortion_model=camera.model)
        fingerprint=hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
        return dict(format_version=1,output='signed_planar_bearing',unit='rad',
            camera_axes='x right, y down, z forward',zero_reference='camera optical axis +Z projected into configured plane',
            positive_axis_camera_xy=self.axis.tolist(),axis_id=self.config['axis_id'],axis_reference_qualified=self.axis_qualified,
            angle_definition='atan2(dot(ray_xy,positive_axis_camera_xy),ray_z)',clock=deepcopy(self.clock),
            image_size=list(self.bearing.camera.size),camera_candidate_only=self.bearing.camera.candidate_only,
            camera_model_fingerprint=fingerprint,
            intrinsics_calibrated=self.bearing.config['qualification']['intrinsics_calibrated'],
            center_projection_qualified=self.bearing.config['qualification']['center_projection_qualified'],
            position_computed=False,velocity_computed=False,acceleration_computed=False,prediction_computed=False)

    def process(self,frame_id,timestamp_ns,center,center_supported,prediction_used=False):
        if type(frame_id) is not int or frame_id<0 or self.last_frame is not None and frame_id<=self.last_frame:
            raise ValueError('Frame IDs must increase; a restarted stream needs a new session')
        if type(timestamp_ns) is not int or timestamp_ns<0 or self.last_stamp is not None and timestamp_ns<=self.last_stamp:
            raise ValueError('Frame timestamps must increase')
        if type(center_supported) is not bool or type(prediction_used) is not bool:raise ValueError('Observation flags must be explicit booleans')
        self.last_frame=frame_id;self.last_stamp=timestamp_ns
        packet=dict(frame_id=frame_id,timestamp_ns=timestamp_ns,alpha_rad=None,angle_valid=False,reason='no_current_center')
        diagnostic=dict(pixel_center=deepcopy(center),estimate_available=False,alpha_deg=None,
            offaxis_magnitude_rad=None,cross_axis_rad=None,ray_camera=None,upstream_prediction_rejected=prediction_used)
        if prediction_used:return packet|dict(reason='prediction_not_an_observation'),diagnostic
        if not center_supported:return packet,diagnostic
        estimate=self.bearing.estimate(center)
        if not estimate['estimate_available']:return packet|dict(reason=estimate['reason']),diagnostic
        ray=np.asarray(estimate['ray_camera'],float)
        alpha=math.atan2(float(ray[:2]@self.axis),float(ray[2]))
        valid=bool(estimate['angle_calibrated_valid'] and self.axis_qualified)
        reason=('qualified_current_bearing' if valid else
                estimate['reason'] if not estimate['angle_calibrated_valid'] else 'unqualified_angle_axis_reference')
        packet.update(alpha_rad=alpha,angle_valid=valid,reason=reason)
        diagnostic.update(estimate_available=True,alpha_deg=math.degrees(alpha),
            offaxis_magnitude_rad=math.atan2(float(np.linalg.norm(ray[:2])),float(ray[2])),
            cross_axis_rad=math.atan2(float(ray[:2]@self.cross),float(ray[2])),ray_camera=ray.tolist())
        return packet,diagnostic
