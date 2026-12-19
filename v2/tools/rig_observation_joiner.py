"""Current glint + past controller snapshot -> explicitly unqualified rig candidate.

Clock bounds use device-minus-PC offset, as supplied by AIMO exchanges.
No actuator operations, extrapolated pixels, interpolated encoder data or I/O.
"""
import bisect,math


class RigObservationJoiner:
    def __init__(self,bearing,pitch_reference,geometry,*,max_pitch_age_ms=250.,max_clock_span_ms=50.):
        self.bearing,self.pitch,self.geometry=bearing,pitch_reference,geometry
        if not all(math.isfinite(v) and v>0 for v in (max_pitch_age_ms,max_clock_span_ms)):
            raise ValueError('Positive finite pairing limits required')
        self.max_age=max_pitch_age_ms;self.max_span=max_clock_span_ms

    def solve(self,frame,controller_samples,offset_bounds,*,reference_epoch_confirmed):
        out=dict(frame_id=frame['frame_id'],camera_read_ns=frame['read_ns'],
                 pixel=frame.get('pixel'),candidate_available=False,candidate_alpha_deg=None,
                 candidate_theta_rad=None,candidate_beta_rad=None,candidate_position_mm=None,
                 metric_valid=False,ball_center_valid=False,frame_pitch_timing_calibrated=False,
                 timestamp_event='camera.read return, not exposure',prediction_used=False)
        if frame.get('prediction_used') or frame.get('current_association') is not True or frame.get('pixel') is None:
            return out | dict(reason='no current associated pixel')
        angle=self.bearing.estimate(frame['pixel'])
        if not angle['estimate_available']:
            return out | dict(reason='pixel bearing unavailable')
        out.update(candidate_alpha_deg=angle['alpha_x_deg'])
        if offset_bounds is None:
            return out | dict(reason='no clock exchange')
        lo,hi=offset_bounds
        if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in (lo,hi)) or hi<lo or (hi-lo)/1e6>self.max_span:
            return out | dict(reason='invalid or wide clock interval')
        earliest,latest=frame['read_ns']-hi,frame['read_ns']-lo
        stamps=[c['pc_receive_ns'] for c in controller_samples]
        if any(a>b for a,b in zip(stamps,stamps[1:])):raise ValueError('Ordered controller snapshots required')
        i=bisect.bisect_right(stamps,earliest)-1
        if i<0:return out | dict(reason='no past controller snapshot')
        c=controller_samples[i];age=[(earliest-stamps[i])/1e6,(latest-stamps[i])/1e6]
        out.update(controller_snapshot=c,controller_age_interval_ms=age,
                   clock_offset_interval_ns=[lo,hi],pairing_policy='latest PC reception before earliest mapped camera read-return')
        if age[1]>self.max_age:return out | dict(reason='stale controller snapshot')
        if c.get('enabled') is not True or c.get('feedback_ok') is not True or c.get('fault')!=0:
            return out | dict(reason='controller disabled or feedback/fault invalid')
        pitch=self.pitch.estimate(c.get('angle_rad'),reference_epoch_confirmed=reference_epoch_confirmed)
        out['pitch_reference']=pitch
        if not pitch['estimate_available']:return out | dict(reason=pitch['reason'])
        out.update(candidate_theta_rad=pitch['theta_rad'],candidate_beta_rad=pitch['beta_rad'])
        position=self.geometry.solve(math.radians(angle['alpha_x_deg']),pitch['beta_rad'],
            timestamp_ns=frame['read_ns'],clock_id=frame.get('clock_id','CAM2 CLOCK_MONOTONIC read-return'))
        out['geometry']=position
        if not position['candidate_available']:return out | dict(reason=position['reason'])
        return out | dict(candidate_available=True,candidate_position_mm=position['candidate_from_far_face_mm'],
                          reason='raw-glint and coarse geometry candidate; not calibrated ball position')
