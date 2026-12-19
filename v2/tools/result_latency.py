"""Read-return-to-position timing; clock offset is device minus PC.

Intervals are not clamped: a negative lower limit records clock uncertainty.
No midpoint is labelled an exact one-way transport measurement.
"""
import math


def cross_clock_interval_ms(device_event_ns,pc_event_ns,offset_low_ns,offset_high_ns):
    values=(device_event_ns,pc_event_ns,offset_low_ns,offset_high_ns)
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
        raise ValueError('Finite clock values required')
    if min(device_event_ns,pc_event_ns)<0 or offset_high_ns<offset_low_ns:
        raise ValueError('Nonnegative event times and ordered offset interval required')
    low=(pc_event_ns-device_event_ns+offset_low_ns)/1e6
    high=(pc_event_ns-device_event_ns+offset_high_ns)/1e6
    return dict(lower_ms=low,upper_ms=high,midpoint_estimate_ms=(low+high)/2,
                interval_width_ms=high-low,compatible_with_nonnegative_latency=high>=0)


def position_latency(frame,*,callback_entry_ns,solve_begin_ns,position_ready_ns,offset_bounds):
    r,d,s=frame['read_ns'],frame['result_ns'],frame['send_ns']
    p=frame['receiver_ns']
    if not r<=d<=s or not p<=callback_entry_ns<=solve_begin_ns<=position_ready_ns:
        raise ValueError('Invalid event ordering within a clock domain')
    out=dict(cam_read_to_detection_ms=(d-r)/1e6,
             cam_detection_to_send_encode_ms=(s-d)/1e6,
             cam_read_to_send_encode_ms=(s-r)/1e6,
             pc_receive_to_callback_ms=(callback_entry_ns-p)/1e6,
             pc_callback_preparation_ms=(solve_begin_ns-callback_entry_ns)/1e6,
             pc_joint_solve_ms=(position_ready_ns-solve_begin_ns)/1e6,
             pc_receive_to_position_ready_ms=(position_ready_ns-p)/1e6,
             position_ready_pc_ns=position_ready_ns,
             endpoint='in-memory position candidate ready, before result JSON/log serialization',
             origin='camera.read return, not exposure')
    if offset_bounds is None:
        return out | dict(send_encode_to_pc_receive=None,read_to_position_ready=None)
    lo,hi=offset_bounds
    return out | dict(send_encode_to_pc_receive=cross_clock_interval_ms(s,p,lo,hi),
                      read_to_position_ready=cross_clock_interval_ms(r,position_ready_ns,lo,hi))
