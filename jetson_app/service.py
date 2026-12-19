"""Jetson AIMO service. Receives observations; never commands an actuator."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import socket
import threading
import time
import uuid

from bootstrap import ROOT
from controller import ControllerBuffer, JsonlSource, SerialStatusSource
from math_core import ScalarBearing, ScalarGeometry, load
from controller_pitch_reference import ControllerPitchReference
from rig_observation_joiner import RigObservationJoiner
from result_receiver_runtime import LatestResultRuntime, RotatingEventLog, TimingMoments
from receive_glint_service import ReceiverConnection
from velocity import RailVelocity, velocity_defaults, validate_velocity_config
from version import APP_VERSION


def defaults():
    return dict(schema='aim-jetson-app-config-v1', camera=dict(host='10.6.100.1', port=18766),
        controller=dict(mode='disabled', path='', poll_hz=60), max_age_ms=100.,
        max_pitch_age_ms=250., max_clock_span_ms=50.,
        output=dict(enabled=False, host='127.0.0.1', port=18768),
        logging=dict(enabled=True, max_mib=8, max_files=8),
        http=dict(host='127.0.0.1', port=18800), reference_confirmed=False,
        velocity=velocity_defaults())


def read_config(path=None):
    c = load(path) if path else defaults()
    if c.get('schema') != 'aim-jetson-app-config-v1':raise ValueError('Unsupported app configuration')
    for section in ['camera', 'output', 'http']:
        port = c[section]['port']
        if type(port) is not int or not 1 <= port <= 65535:raise ValueError('Invalid port')
    if c['http']['host'] != '127.0.0.1':raise ValueError('Dashboard binds to localhost only')
    if c['output']['host'] != '127.0.0.1':raise ValueError('RL UDP is localhost-only in v0.1')
    if c['controller']['mode'] not in ('disabled', 'jsonl', 'serial'):raise ValueError('Invalid controller mode')
    if c['controller']['mode'] != 'disabled' and not c['controller']['path']:raise ValueError('Controller path required')
    if not 1 <= c['controller']['poll_hz'] <= 100:raise ValueError('Invalid status polling rate')
    for k in ['max_age_ms', 'max_pitch_age_ms', 'max_clock_span_ms']:
        if type(c[k]) not in (float, int) or not math.isfinite(c[k]) or c[k] <= 0:raise ValueError('Invalid timing gate')
    for k, maximum in [('max_mib', 1024), ('max_files', 128)]:
        if type(c['logging'][k]) is not int or not 1 <= c['logging'][k] <= maximum:raise ValueError('Invalid log cap')
    # Reference continuity is never restored by a persistent config flag.
    c['reference_confirmed'] = False
    c['velocity'] = validate_velocity_config(c.get('velocity', {}))
    return c


class LocalPublisher:
    """Latest-only notification; JSON serialization/socket I/O live here, not in ACK path."""
    def __init__(self, provider, config):
        self.provider, self.config = provider, config
        self.wake = threading.Event(); self.stop = threading.Event()
        self.sent = self.errors = 0; self.error = None
        self.thread = threading.Thread(target=self._run, name='aim-rl-publish', daemon=True)
        self.thread.start()
    def notify(self):self.wake.set()
    def _run(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            while not self.stop.is_set():
                self.wake.wait(.1); self.wake.clear()
                if self.stop.is_set():break
                if not self.config['enabled']:continue
                try:
                    # A heartbeat refreshes age/validity even when the last frame is unchanged.
                    packet = self.provider()['result']
                    data = json.dumps(packet, allow_nan=False, separators=(',', ':')).encode()
                    if len(data) > 8192:raise ValueError('RL result exceeds 8 KiB')
                    sock.sendto(data, (self.config['host'], self.config['port']))
                    self.sent += 1; self.error = None
                except Exception as error:
                    self.errors += 1; self.error = str(error)[:240]
    def close(self):
        self.stop.set(); self.wake.set(); self.thread.join(2.)
        if self.thread.is_alive():raise TimeoutError('RL publisher did not stop')


class JetsonService:
    def __init__(self, config=None, *, config_dir=None, run_dir=None, demo=False):
        self.config = read_config() if config is None else config
        self.config_dir = Path(config_dir or ROOT/'configs')
        self.run_root = Path(run_dir or Path.home()/'.local/state/aim-jetson')
        self.demo = demo; self.lock = threading.RLock(); self.action_lock = threading.Lock()
        self.state = 'stopped'; self.error = None; self.runtime = self.connection = None
        self.controller = self.source = self.demo_device = None
        self.reference_epoch = None; self.history = deque(maxlen=600); self.last_snapshot = None
        self.reference_generation=0
        self.velocity_source=None
        self.velocity=RailVelocity(self.config.get('velocity'))
        self.receive_intervals = TimingMoments(); self.previous_receive_ns = None
        self.config_hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.config_dir.glob('*.json')}
        bearing = ScalarBearing(load(self.config_dir/'cam2-bearing-brown4-baseline-20261129.json'))
        pitch = ControllerPitchReference(load(self.config_dir/'cboard-horizontal-reference-20261203.json'), nominal_sign=-1)
        self.geometry = ScalarGeometry(self.config_dir/'tv-aim-static-candidate-20261203.json')
        self.joiner = RigObservationJoiner(bearing, pitch, self.geometry,
            max_pitch_age_ms=self.config['max_pitch_age_ms'], max_clock_span_ms=self.config['max_clock_span_ms'])
        self.publisher = LocalPublisher(self.snapshot, self.config['output'])

    def start(self):
        with self.action_lock:
            if self.state == 'running':return
            self.state = 'starting'; self.reference_epoch = None; self.error = None
            self.reference_generation+=1;self.velocity.reset('receiver started')
            self.velocity_source=None
            self.history.clear(); self.last_snapshot = None
            try:
                self.run_root.mkdir(parents=True, exist_ok=True)
                self.run_dir = self.run_root/('run-'+uuid.uuid4().hex)
                self.run_dir.mkdir()
                (self.run_dir/'config.json').write_text(json.dumps(self.config, indent=2), encoding='utf-8')
                if self.config['controller']['mode'] == 'jsonl' and not self.demo:
                    self.controller = JsonlSource(self.config['controller']['path'])
                    self.source = self.controller
                else:
                    self.controller = ControllerBuffer()
                    if self.config['controller']['mode'] == 'serial' and not self.demo:
                        self.source = SerialStatusSource(self.controller, self.config['controller']['path'], self.config['controller']['poll_hz'])
                lc = self.config['logging']
                log = RotatingEventLog(self.run_dir/'logs', max_bytes=lc['max_mib']*1024*1024,
                                       max_files=lc['max_files']) if lc['enabled'] else None
                self.runtime = LatestResultRuntime(processor=self._compute, event_log=log,
                    max_age_ms=self.config['max_age_ms'], compute_mode='inline')
                if self.demo:
                    from simulator import DemoDevice
                    self.demo_device = DemoDevice(self.controller)
                    host, port = self.demo_device.address
                    self.reference_epoch = self.controller.snapshot()[1]['epoch']
                else:host, port = self.config['camera']['host'], self.config['camera']['port']
                self.connection = ReceiverConnection(self, host, port, sync_interval_s=.2)
                self.state = 'running'
            except BaseException:
                self._stop(); raise

    def _compute(self, frame, hello):
        samples, health = self.controller.snapshot()
        generation=self.reference_generation
        try:
            result = self.joiner.solve(frame, samples, frame.get('clock_offset_interval_ns'),
                                      reference_epoch_confirmed=self.reference_epoch == health['epoch'])
        except Exception:
            self.velocity.reset('position solve failed');raise
        position=result.get('candidate_position_mm');age=frame.get('estimated_read_receive_age_ms')
        fresh=age is not None and len(age)==2 and 0<=age[0]<=age[1]<=self.config['max_age_ms']
        valid=bool(result['candidate_available'] and frame.get('target_locked') is True
            and frame.get('current_association') is True and not frame.get('prediction_used') and fresh
            and type(position) in (int,float) and math.isfinite(position) and 0<=position<=self.geometry.length_mm)
        clock=frame.get('clock_id')
        # A no-pixel packet says "none", not that a different detector took over.
        if frame.get('pixel') is not None:self.velocity_source=frame.get('observation_type')
        key=(frame['session_id'],clock,health['epoch'],generation,self.velocity_source)
        current=samples[-1] if samples else {}
        current_age=(time.monotonic_ns()-current.get('pc_receive_ns',0))/1e6
        healthy=bool(current.get('enabled') is True and current.get('feedback_ok') is True and
                     current.get('fault')==0 and 0<=current_age<=self.config['max_pitch_age_ms'])
        soft_missing=bool(frame.get('pixel') is None and not frame.get('prediction_used') and fresh
                          and healthy and self.reference_epoch==health['epoch'])
        velocity=self.velocity.update(key,frame['frame_id'],frame['read_ns'],position,valid=valid,
                                      clock_id=clock,soft_missing=soft_missing)
        return result | velocity | dict(controller_reader=health,reference_generation=generation,
                                       velocity_prediction_context_valid=soft_missing)

    # ReceiverConnection's runtime adapter. ACK has already been sent before submit.
    def submit(self, event):
        self.runtime.submit(event)
        if event['event'] == 'hello':
            self.velocity.reset('camera session changed')
            self.velocity_source=None
            with self.lock:
                self.history.clear(); self.receive_intervals=TimingMoments(); self.previous_receive_ns=None
        if event['event'] == 'frame':
            latest = self.runtime.snapshot()['latest']
            if latest:
                computed = latest['computation']
                with self.lock:
                    self.history.append(dict(frame_id=latest['frame_id'],
                        host_ns=latest['receiver_ns'], position_mm=computed.get('candidate_position_mm'),
                        alpha_deg=computed.get('candidate_alpha_deg'),
                        velocity_mm_s=computed.get('velocity_candidate_mm_s')))
                    if self.previous_receive_ns is not None:
                        self.receive_intervals.add((latest['receiver_ns']-self.previous_receive_ns)/1e6)
                    self.previous_receive_ns=latest['receiver_ns']
            self.publisher.notify()

    def disconnect(self, error=None):
        self.velocity.reset('camera disconnected')
        self.velocity_source=None
        self.runtime.disconnect(error); self.publisher.notify()

    def confirm_reference(self):
        if self.state != 'running' or self.demo:raise ValueError('Live controller session required')
        rows, health = self.controller.snapshot()
        if not rows or time.monotonic_ns()-rows[-1]['pc_receive_ns'] > 250_000_000:
            raise ValueError('No recent controller sample to confirm')
        if not rows[-1]['feedback_ok'] or rows[-1]['fault'] != 0:raise ValueError('Controller feedback is not healthy')
        self.reference_epoch = health['epoch']
        self.reference_generation+=1;self.velocity.reset('reference confirmed')

    def revoke_reference(self):
        self.reference_epoch = None
        self.reference_generation+=1;self.velocity.reset('reference revoked')

    def snapshot(self):
        now = time.monotonic_ns()
        runtime = self.runtime
        raw = runtime.snapshot(now_ns=now) if runtime else (self.last_snapshot or {})
        if self.state != 'running':
            raw = dict(raw, connected=False, current_observation_usable=False, position_candidate_usable=False)
        latest = raw.get('latest') or {}; computed = latest.get('computation') or {}
        rows, health = self.controller.snapshot() if self.controller else ([], dict(epoch=None, error='angle input disabled', retained=0))
        reference_ok = self.reference_epoch is not None and self.reference_epoch == health['epoch']
        position = computed.get('candidate_position_mm')
        in_range = type(position) in (float, int) and math.isfinite(position) and 0 <= position <= self.geometry.length_mm
        usable = bool(raw.get('position_candidate_usable') and reference_ok and in_range)
        same_reference=(computed.get('reference_generation')==self.reference_generation and
                        (computed.get('controller_reader') or {}).get('epoch')==health['epoch'])
        usable=usable and same_reference
        velocity_available=computed.get('velocity_candidate_available') is True
        velocity_usable=bool(usable and velocity_available)
        age = raw.get('estimated_observation_age_ms')
        # Recompute age for saved/closed results too; cached snapshots never gain freshness.
        if latest and latest.get('estimated_read_receive_age_ms') is not None:
            age = [v+(now-latest['receiver_ns'])/1e6 for v in latest['estimated_read_receive_age_ms']]
        prediction_available=computed.get('velocity_prediction_available') is True
        prediction_age=(computed['velocity_prediction_horizon_ms']+age[1]
                        if prediction_available and age is not None else None)
        current=rows[-1] if rows else {}
        controller_age=(now-current.get('pc_receive_ns',0))/1e6
        healthy=bool(current.get('enabled') is True and current.get('feedback_ok') is True and current.get('fault')==0
                     and 0<=controller_age<=self.config['max_pitch_age_ms'])
        usable=usable and healthy;velocity_usable=velocity_usable and healthy
        prediction_usable=bool(prediction_available and computed.get('velocity_prediction_context_valid')
            and self.state=='running' and raw.get('connected') and reference_ok and same_reference and healthy
            and age is not None and 0<=age[0]<=age[1]<=self.config['max_age_ms']
            and 0<=prediction_age<=self.velocity.config['prediction_horizon_ms'])
        reason = computed.get('reason', 'waiting for observation')
        if raw.get('freshness') != 'within_limit':reason = 'observation stale or clock age uncertain'
        if not raw.get('connected'):reason = 'camera disconnected or waiting for connection'
        if not reference_ok:reason = 'controller reference continuity unconfirmed'
        if computed.get('candidate_available') and not in_range:reason = 'candidate outside structural span'
        if self.state != 'running':reason = 'receiver stopped'
        result = dict(schema='aim-jetson-result-v1', session_id=latest.get('session_id'), frame_id=latest.get('frame_id'),
            host_clock='Python monotonic_ns: '+time.get_clock_info('monotonic').implementation, host_publish_ns=now,
            device_clock=latest.get('clock_id'), camera_read_ns=latest.get('read_ns'),
            host_receive_ns=latest.get('receiver_ns'), host_position_ready_ns=latest.get('ready_pc_ns'),
            timestamp_event='camera.read return, not exposure', estimated_age_ms=age,
            pixel=latest.get('pixel'), alpha_deg=computed.get('candidate_alpha_deg'),
            theta_rad=computed.get('candidate_theta_rad'), beta_rad=computed.get('candidate_beta_rad'),
            candidate_position_mm=position, candidate_available=bool(computed.get('candidate_available')),
            position_candidate_usable=usable and not self.demo, demonstration_candidate_usable=usable and self.demo,
            current_observation_usable=bool(raw.get('current_observation_usable')) and not self.demo,
            connected=bool(raw.get('connected')), state=latest.get('state'), reason=reason,
            reference_confirmed=reference_ok, inside_structural_span=in_range,
            controller_age_interval_ms=computed.get('controller_age_interval_ms'),
            controller_angle_rad=(computed.get('controller_snapshot') or {}).get('angle_rad'),
            metric_valid=False, ball_center_valid=False, exposure_timestamp_valid=False,
            simulated=self.demo, prediction_used=bool(latest.get('prediction_used', False)))
        for field in ('velocity_candidate_mm_s','velocity_raw_mm_s','velocity_timestamp_ns','velocity_clock_id',
                      'velocity_timestamp_event','velocity_method','velocity_reason','velocity_sample_count',
                      'velocity_window_span_ms','velocity_fit_residual_rms_mm','velocity_fit_std_mm_s'):
            result[field]=computed.get(field)
        for field in ('velocity_quality','velocity_effective_timestamp_ns','velocity_predicted_mm_s',
                      'velocity_prediction_timestamp_ns','velocity_prediction_source_ns',
                      'velocity_prediction_horizon_ms','velocity_prediction_method'):
            result[field]=computed.get(field)
        result.update(velocity_candidate_available=velocity_available,
            velocity_candidate_usable=velocity_usable and not self.demo,
            demonstration_velocity_usable=velocity_usable and self.demo,velocity_metric_valid=False,
            host_velocity_ready_ns=latest.get('ready_pc_ns') if velocity_available else None,
            velocity_prediction_available=prediction_available,
            velocity_prediction_usable=prediction_usable and not self.demo,
            demonstration_velocity_prediction_usable=prediction_usable and self.demo,
            velocity_prediction_age_upper_ms=prediction_age)
        with self.lock:history=list(self.history);intervals=self.receive_intervals.snapshot()
        rate=(len(history)-1)*1e9/(history[-1]['host_ns']-history[0]['host_ns']) if len(history)>1 and history[-1]['host_ns']>history[0]['host_ns'] else None
        return dict(version=APP_VERSION, state=self.state, simulated=self.demo, result=result,
            counts=raw.get('counts', {}), timings=raw.get('timings', {}), receive_rate_hz=rate,
            receive_intervals=intervals, link_error=raw.get('link_error'),
            processing_error=raw.get('processing_error'), log=raw.get('log'), error=self.error,
            controller=health | dict(latest=rows[-1] if rows else None, mode='demo' if self.demo else self.config['controller']['mode']),
            output=dict(self.config['output'], sent=self.publisher.sent if hasattr(self, 'publisher') else 0,
                        errors=self.publisher.errors if hasattr(self, 'publisher') else 0,
                        error=self.publisher.error if hasattr(self, 'publisher') else None),
            configuration=self.config, config_sha256=self.config_hashes, history=history,
            environment_reference=load(self.config_dir/'jetson-environment.json'))

    def _stop(self):
        errors=[]
        for obj in [self.connection, self.demo_device, self.source]:
            if obj:
                try:obj.close()
                except Exception as error:errors.append(str(error))
        if self.runtime:
            try:self.last_snapshot=self.runtime.close()
            except Exception as error:errors.append(str(error))
        self.connection=self.demo_device=self.source=None
        self.reference_epoch=None; self.state='stopped'
        self.reference_generation+=1;self.velocity.reset('receiver stopped')
        if errors:self.error='; '.join(errors)
        if self.last_snapshot and hasattr(self, 'run_dir'):
            (self.run_dir/'final.json').write_text(json.dumps(self.snapshot(), allow_nan=False, indent=2), encoding='utf-8')
        self.runtime=None
        self.publisher.notify()

    def stop(self):
        with self.action_lock:self._stop()

    def close(self):
        try:self.stop()
        finally:self.publisher.close()
