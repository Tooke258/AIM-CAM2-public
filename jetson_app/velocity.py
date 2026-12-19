"""Causal derivative of along-rail position candidates, using CAM2 read-return dt.

No target logic, deadband, interpolated observations or physical qualification.
Two points provide a preliminary difference; a full window fits a quadratic.
Brief visual misses retain real history and expose a separate bounded CV hold.
"""
from collections import deque
import math
import threading


def velocity_defaults():
    return dict(window_size=5, min_samples=5, max_gap_ms=150., min_dt_ms=1.,
                max_missing_frames=2, prediction_horizon_ms=100.)


def validate_velocity_config(config):
    c = dict(velocity_defaults(), **config)
    if type(c['window_size']) is not int or not 3 <= c['window_size'] <= 31:
        raise ValueError('Velocity window_size must be an integer in 3..31')
    if type(c['min_samples']) is not int or not 3 <= c['min_samples'] <= c['window_size']:
        raise ValueError('Velocity min_samples must be 3..window_size')
    if type(c['max_missing_frames']) is not int or not 0 <= c['max_missing_frames'] <= 30:
        raise ValueError('Velocity max_missing_frames must be 0..30')
    for k in ('max_gap_ms', 'min_dt_ms', 'prediction_horizon_ms'):
        if type(c[k]) not in (int, float) or not math.isfinite(c[k]) or c[k] <= 0:
            raise ValueError('Positive finite velocity timing thresholds required')
    if c['max_gap_ms'] <= c['min_dt_ms']:
        raise ValueError('Velocity max_gap_ms must exceed min_dt_ms')
    return c


def solve_coefficients(matrix, rhs):
    # Solve coefficients and A^-1*[0,1,0] together for the slope variance diagnostic.
    a = [list(row)+[rhs[i], float(i == 1)] for i, row in enumerate(matrix)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-12:raise ValueError('ill-conditioned time window')
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col];a[col] = [x/scale for x in a[col]]
        for i in range(3):
            if i == col:continue
            scale = a[i][col]
            a[i] = [x-scale*y for x,y in zip(a[i],a[col])]
    return [row[3] for row in a], a[1][4]


class RailVelocity:
    def __init__(self, config=None):
        self.config = validate_velocity_config(config or {})
        self.lock = threading.RLock();self.rows = deque(maxlen=self.config['window_size'])
        self.reset()

    def reset(self, reason='velocity reset'):
        with self.lock:
            self.rows.clear();self.key=None;self.last_seen=None;self.last_output=None
            self.last_velocity=None;self.missing_count=0

    def _empty(self, reason, stamp=None, clock_id=None):
        return dict(velocity_candidate_mm_s=None, velocity_raw_mm_s=None,
            velocity_candidate_available=False, velocity_metric_valid=False,
            velocity_timestamp_ns=stamp, velocity_clock_id=clock_id,
            velocity_timestamp_event='camera.read return, not exposure',
            velocity_method='none', velocity_quality='unavailable',velocity_reason=reason,
            velocity_effective_timestamp_ns=None,
            velocity_sample_count=len(self.rows), velocity_window_span_ms=None,
            velocity_fit_residual_rms_mm=None, velocity_fit_std_mm_s=None,
            velocity_predicted_mm_s=None,velocity_prediction_available=False,
            velocity_prediction_timestamp_ns=None,velocity_prediction_source_ns=None,
            velocity_prediction_horizon_ms=None,velocity_prediction_method='constant_velocity_hold')

    def update(self, key, frame_id, read_ns, position_mm, *, valid, clock_id=None,soft_missing=False):
        with self.lock:
            if key != self.key:
                self.reset();self.key=key
            if type(frame_id) is not int or frame_id < 0 or type(read_ns) is not int or read_ns < 0:
                self.reset();return self._empty('invalid observation identity', None, clock_id)
            if self.last_seen is not None and frame_id == self.last_seen[0]:
                if (read_ns, position_mm, valid, soft_missing) == self.last_seen[1:] and self.last_output is not None:
                    return dict(self.last_output)  # A repeated consumer read is not another update.
                self.reset();return self._empty('conflicting duplicate frame', read_ns, clock_id)
            if self.last_seen is not None and frame_id < self.last_seen[0]:
                self.reset();return self._empty('out-of-order frame', read_ns, clock_id)
            if self.last_seen is not None and read_ns-self.last_seen[1] < self.config['min_dt_ms']*1e6:
                self.reset();return self._empty('non-increasing or too-close observation time',read_ns,clock_id)
            self.last_seen=(frame_id, read_ns, position_mm, valid, soft_missing)
            if valid is not True or type(position_mm) not in (int, float) or not math.isfinite(position_mm):
                self.missing_count+=1
                retained=bool(soft_missing and self.rows and
                    self.missing_count<=self.config['max_missing_frames'] and
                    read_ns-self.rows[-1][0]<=self.config['max_gap_ms']*1e6)
                if not retained:self.rows.clear();self.last_velocity=None
                result=self._empty('brief visual miss; retaining real history' if retained else 'no current usable position',read_ns,clock_id)
                if retained and self.last_velocity is not None:
                    stamp,value=self.last_velocity;age=(read_ns-stamp)/1e6
                    if 0<age<=self.config['prediction_horizon_ms']:
                        result.update(velocity_predicted_mm_s=value,velocity_prediction_available=True,
                            velocity_prediction_timestamp_ns=read_ns,velocity_prediction_source_ns=stamp,
                            velocity_prediction_horizon_ms=age)
                self.last_output=result
                return dict(self.last_output)
            self.missing_count=0
            raw=None;reason='warming up'
            if self.rows:
                delta_ns=read_ns-self.rows[-1][0]
                if delta_ns < self.config['min_dt_ms']*1e6:
                    self.rows.clear();self.last_velocity=None
                    self.last_output=self._empty('non-increasing or too-close observation time',read_ns,clock_id)
                    return dict(self.last_output)
                if delta_ns > self.config['max_gap_ms']*1e6:
                    self.rows.clear();self.last_velocity=None;reason='warming up after observation gap'
                else:raw=(position_mm-self.rows[-1][1])/(delta_ns/1e9)
            self.rows.append((read_ns, float(position_mm)))
            result=self._empty(reason,read_ns,clock_id)
            result['velocity_raw_mm_s']=raw
            span_ns=read_ns-self.rows[0][0]
            result['velocity_window_span_ms']=span_ns/1e6
            if raw is not None and math.isfinite(raw):
                result.update(velocity_candidate_mm_s=raw,velocity_candidate_available=True,
                    velocity_method='two_point_difference',velocity_quality='preliminary',
                    velocity_effective_timestamp_ns=(read_ns+self.rows[-2][0])//2,
                    velocity_reason='preliminary real-observation difference')
            if len(self.rows) >= self.config['min_samples'] and span_ns > 0:
                # Subtract integer nanoseconds BEFORE conversion, avoiding large-clock precision loss.
                times=[(t-read_ns)/span_ns for t,_ in self.rows]
                anchor=position_mm
                values=[x-anchor for _,x in self.rows]
                powers=[sum(t**i for t in times) for i in range(5)]
                matrix=[[powers[i+j] for j in range(3)] for i in range(3)]
                rhs=[sum(x*t**i for x,t in zip(values,times)) for i in range(3)]
                try:
                    coefficients, inv11=solve_coefficients(matrix,rhs)
                    velocity=coefficients[1]/(span_ns/1e9)
                    residual=sum((x-(coefficients[0]+coefficients[1]*t+coefficients[2]*t*t))**2
                                 for x,t in zip(values,times))
                    variance=residual/(len(values)-3) if len(values)>3 else None
                    std=math.sqrt(max(0.,variance*inv11))/(span_ns/1e9) if variance is not None else None
                    if not math.isfinite(velocity) or (std is not None and not math.isfinite(std)):
                        raise ValueError('nonfinite velocity fit')
                    result.update(velocity_candidate_mm_s=velocity,velocity_candidate_available=True,
                        velocity_method='causal_quadratic_endpoint_fit',velocity_quality='fitted',
                        velocity_effective_timestamp_ns=read_ns,
                        velocity_reason='current causal position-derivative candidate',
                        velocity_fit_residual_rms_mm=math.sqrt(residual/len(values)),velocity_fit_std_mm_s=std)
                except ValueError as error:result['velocity_reason']='quadratic fit unavailable; '+str(error)
            if result['velocity_candidate_available']:
                self.last_velocity=(result['velocity_effective_timestamp_ns'],result['velocity_candidate_mm_s'])
            self.last_output=result
            return dict(result)
