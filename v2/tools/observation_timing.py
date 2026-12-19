"""Bounded, I/O-free timing state on the control host's monotonic clock.

Pixel/candidate freshness is diagnostic; neither upgrades control qualification.
Offset bounds are device minus host, valid at the original read-return event.
Create a new instance for every stream session/clock epoch. Use one owner thread.
"""
import math


def _ns(value,name):
    if type(value) is not int or value<0:raise ValueError(name+' must be nonnegative integer ns')
    return value


class ObservationTiming:
    def __init__(self,*,session_id,device_clock_id,reference_pc_ns,reference_frame_id=0,
                 rate_hz=30.,max_mapping_age_ms=3000.,max_mapping_width_ms=50.):
        if not session_id or not device_clock_id:raise ValueError('Explicit session and clock epoch required')
        self.session=session_id;self.clock=device_clock_id
        self.reference=_ns(reference_pc_ns,'reference_pc_ns')
        self.origin=_ns(reference_frame_id,'reference_frame_id')
        for value in (rate_hz,max_mapping_age_ms,max_mapping_width_ms):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('Positive finite rate and clock limits required')
        self.period_ns=1e9/rate_hz;self.max_mapping_age=max_mapping_age_ms;self.max_width=max_mapping_width_ms
        self.last_id=self.last_read=self.last_output=self.last_now=None
        self.phase_ms=self.interval_ms=None
        self.packet_delay=None
        self.latest_acceptance={};self.mapping_reason='no frame'
        self.tracks={name:None for name in ('current_pixel','position_candidate','qualified_position')}

    def _time(self,now):
        _ns(now,'now_pc_ns')
        if self.last_now is not None and now<self.last_now:raise ValueError('Host monotonic time moved backwards')

    def observe(self,frame,solution,*,ready_pc_ns,offset_bounds,exchange_pc_ns,session_id,device_clock_id):
        self._time(ready_pc_ns)
        if (session_id,device_clock_id)!=(self.session,self.clock):
            raise ValueError('New session/clock epoch requires a new timing instance')
        fid=_ns(frame['frame_id'],'frame_id');read=_ns(frame['read_ns'],'read_ns')
        if fid<self.origin or (self.last_id is not None and (fid<=self.last_id or read<=self.last_read)):
            raise ValueError('Frame IDs and device read times must increase')
        if solution.get('frame_id')!=fid:raise ValueError('Frame and solution identity mismatch')
        reason='mapped';mapped=None
        if offset_bounds is None or exchange_pc_ns is None:reason='no clock mapping'
        else:
            _ns(exchange_pc_ns,'exchange_pc_ns')
            lo,hi=offset_bounds
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (lo,hi)) or hi<lo:
                raise ValueError('Finite ordered device-minus-host offset bounds required')
            if exchange_pc_ns>ready_pc_ns:reason='future clock exchange'
            elif (ready_pc_ns-exchange_pc_ns)/1e6>self.max_mapping_age:reason='stale clock mapping'
            elif (hi-lo)/1e6>self.max_width:reason='wide clock mapping'
            elif read-hi>ready_pc_ns:reason='mapped read definitely in future'
            else:mapped=(read-hi,read-lo)
        pixel=(frame.get('pixel') is not None and frame.get('current_association') is True
               and not frame.get('prediction_used',False) and not solution.get('prediction_used',False))
        candidate=pixel and solution.get('candidate_available') is True
        # Timing does not grant physical accuracy or frame/pitch qualification.
        qualified=candidate and all(solution.get(k) is True for k in
                                    ('metric_valid','ball_center_valid','frame_pitch_timing_calibrated'))
        accepted={k:mapped is not None and bool(v) for k,v in
                  [('current_pixel',pixel),('position_candidate',candidate),('qualified_position',qualified)]}
        for name,allow in accepted.items():
            if allow:self.tracks[name]=dict(frame_id=fid,read_ns=read,mapped_read_pc_interval_ns=mapped,
                                           mapped_with_exchange_pc_ns=exchange_pc_ns)
        self.interval_ms=(ready_pc_ns-self.last_output)/1e6 if self.last_output is not None else None
        self.packet_delay=None if mapped is None else dict(
            lower_ms=(ready_pc_ns-mapped[1])/1e6,upper_ms=(ready_pc_ns-mapped[0])/1e6,
            midpoint_estimate_ms=(ready_pc_ns-(mapped[0]+mapped[1])/2)/1e6,
            interval_width_ms=(mapped[1]-mapped[0])/1e6)
        self.phase_ms=((ready_pc_ns-self.reference)-(fid-self.origin)*self.period_ns)/1e6
        self.last_id=fid;self.last_read=read;self.last_output=ready_pc_ns
        self.latest_acceptance=accepted;self.mapping_reason=reason
        return self.tick(ready_pc_ns)

    def tick(self,now_pc_ns):
        """Call on every control tick, including gaps with no incoming messages."""
        self._time(now_pc_ns);self.last_now=now_pc_ns
        ages={}
        for name,record in self.tracks.items():
            if record is None:ages[name]=None;continue
            earliest,latest=record['mapped_read_pc_interval_ns']
            low=(now_pc_ns-latest)/1e6;high=(now_pc_ns-earliest)/1e6
            ages[name]=dict(record,age_lower_ms=low,age_upper_ms=high,
                            age_midpoint_estimate_ms=(low+high)/2,
                            clock_interval_width_ms=high-low,
                            compatible_with_nonnegative_age=high>=0)
        return dict(session_id=self.session,device_clock_id=self.clock,now_pc_ns=now_pc_ns,
                    timestamp_reference='camera.read return, not exposure',
                    latest_frame_id=self.last_id,last_output_interval_ms=self.interval_ms,
                    last_packet_read_to_output_ms=dict(self.packet_delay) if self.packet_delay is not None else None,
                    last_output_phase_error_ms=self.phase_ms,
                    phase_reference_pc_ns=self.reference,phase_reference_frame_id=self.origin,
                    latest_frame_accepted=dict(self.latest_acceptance),clock_mapping_reason=self.mapping_reason,
                    ages=ages,physical_qualification_upgraded=False)
