"""Profile-selected native30/native60 App adapter; import has no hardware activity."""
import json
import os
import time
from pathlib import Path
from dataclasses import replace

from capture_camera import CaptureCamera
from camera_gain_control import CameraGainScope
from centerline_glint_prior import CenterlinePrior, CenterlineGlintDetector
from glint_priority_tracker import GlintPriorityTracker, GlintPriorityConfig
from nv21_roi_shared import Nv21RoiWriter
from roi_geometry import validate_roi
import parallel_glint_pipeline as pipeline


def load_profile():
    path=Path(__file__).with_name('baseline-profile.json')
    if not path.exists():path=Path(__file__).parents[1]/'configs/cam2-native60-lowisp1x-20261206.json'
    return json.loads(path.read_text(encoding='utf-8'))


def profile_rate(profile):
    capture=profile['capture'];rate=capture['source_fps']
    if type(rate) is not int or rate not in (30,60):raise ValueError('Native capture profile must select 30 or 60 FPS')
    if capture['result_hz']!=rate or capture['reads_per_output']!=1:raise ValueError('Profile requires one result for every read')
    return rate


def baseline_arguments(args,profile):
    c,s,r=profile['capture'],profile['scheduling'],profile['run']
    override=getattr(args,'exposure_override_us',None)
    if override is not None and (type(override) is not int or override not in (2500,2750,3000)):
        raise ValueError('Exposure override must be 2500, 2750 or 3000 us')
    args.fps=profile_rate(profile);args.exposure_us=c['exposure_request_us'] if override is None else override;args.gain=c['analog_gain_request']
    args.capture_nice=s['capture_nice'];args.producer_nice=s['producer_nice'];args.result_nice=s['result_nice']
    args.result_wakeup=s['result_wakeup'];args.result_handoff_ms=s['result_handoff_ms'];args.result_timing_capacity=0
    args.warmup_frames=r['warmup_frames'];args.warmup_state=r['warmup_state']
    args.stream_output=True;args.freeze_cycle_gc=True;args.precollect=True;args.defer_cycle_gc=False
    args.cooperative_publication_yield=True
    args.direct_white_native=True;args.batch_component_filter=True
    args.direct_component_library=Path(args.front_library).with_name('libaim_direct_white.so')
    args.expected_npu_model_sha256=profile['artifact_sha256']['candidate.axmodel']
    args.recovery_policy=profile['tracking']['recovery_policy']
    args.direct_min_mean_excess=profile['tracking'].get('minimum_mean_excess',12.)
    return args


def transformed_prior(profile,roi):
    """Translate the frozen full-image gate; do not rescale the actual image."""
    x,y,w,h=validate_roi(roi);rx,ry,rw,_=profile['capture']['roi_xywh']
    frozen=profile['tracking']['centerline_prior'];a,b,c=frozen['coefficients']
    scale=w/rw;offset=(w/2+x-rx-rw/2)/rw
    coefficients=(a*scale*scale,(2*a*offset+b)*scale,a*offset*offset+b*offset+c+ry-y)
    rows=tuple(v+ry-y for v in frozen['band_rows'])
    prior=CenterlinePrior(coefficients,w,rows,frozen['half_width_px'],frozen['fitted_columns'],frozen['fit_residual_p95_px'])
    lane=profile['tracking']['lane_roi']
    translated=[lane[0]+rx-x,lane[1]+ry-y,lane[2]+rx-x,lane[3]+ry-y]
    clipped=[max(0,translated[0]),max(0,translated[1]),min(w,translated[2]),min(h,translated[3])]
    if clipped[2]<=clipped[0] or clipped[3]<=clipped[1]:
        raise ValueError('ROI excludes the frozen rail band; select an ROI covering the baseline scene')
    return prior,clipped


class Native30Source:
    def __init__(self,args,profile):
        rate=profile_rate(profile)
        from maix import app
        from camera_light import get_light
        self.owner=None;self.lamp=None;self.previous_light=None;self.app=app;self.gain_control=None
        try:
            self.writer=Nv21RoiWriter([1920,1080],args.roi)
            self.lamp=get_light()
            if args.light!='keep':
                self.previous_light=self.lamp.value();self.lamp.value(args.light=='on')
            settings=dict(fps=rate,source_fps=rate,exposure_us=args.exposure_us,gain=args.gain,roi=list(args.roi))
            # The frozen tests opened the SDK camera before pinning the main
            # loop. Preserve its initialization mask for inherited ISP threads.
            loop_affinity=os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0,set(args.sdk_init_affinity))
                self.owner=CaptureCamera(settings)
                target=profile['capture'].get('isp_gain_request')
                if target is not None:
                    self.gain_control=CameraGainScope(Path(args.front_library).with_name('libaim_camera_gain.so'),target)
                    gain_info=self.gain_control.start()
                    self.owner.source.skip_frames(profile['capture'].get('isp_gain_settle_frames',60))
                    state=self.gain_control.verify()['exposure_status']
                    self.owner.controls.update(isp_gain_control=gain_info,
                        system_total_gain_reported=state['system_total_gain'],isp_gain_reported=state['isp_gain'],
                        sensor_digital_gain_reported=state['sensor_digital_gain'],analog_gain_reported=state['analog_gain'],
                        analog_gain_equality_verified=state['analog_gain']==args.gain,
                        exposure_us_reported=state['shutter_us'])
            finally:os.sched_setaffinity(0,loop_affinity)
            prior,lane=transformed_prior(profile,args.roi)
            self.info=dict(kind=f'native{rate}-app-baseline',baseline_id=profile['id'],
                source_fps_requested=rate,reads_per_output=1,source_size=[1920,1080],encoding='NV21',
                timestamp_reference='camera.read return, not exposure',capture_controls=self.owner.controls,
                roi_crop='software',hardware_crop=False,light_readback=self.lamp.value(),
                centerline_prior=prior.metadata(),moving_test_lane_roi=lane,
                baseline_reference_roi=profile['capture']['roi_xywh'],
                startup_seed='no hardcoded endpoint seed; current-image acquisition only',
                cooperative_publication_yield=True,result_handoff_ms=0,
                preview_enabled=args.screen_preview or args.preview_hz>0,
                sdk_initialization_affinity=list(args.sdk_init_affinity),
                runtime_scope=f'native{rate} profile with user-selected ROI and optional display/recording overhead')
        except BaseException:
            self.close();raise

    def read(self):
        try:packet=self.owner.read()
        except RuntimeError as error:
            # SDK cancellation may interrupt an already-blocking read. Only
            # classify that specific error as stop when stop is actually set.
            if self.need_exit() and 'Buffer empty: read camera failed' in str(error):raise StopIteration from None
            raise
        if packet is None:
            if self.need_exit():raise StopIteration
            raise RuntimeError('Capture timeout')
        try:
            begin=time.monotonic_ns();raw=self.writer.extract(packet.raw)
            return raw,dict(read_ns=packet.read_return_ns,
                read_call_ms=(packet.read_return_ns-packet.read_start_ns)/1e6,
                frame_access_ms=0.,roi_copy_ms=(time.monotonic_ns()-begin)/1e6)
        finally:packet.close()

    def need_exit(self):return self.app.need_exit()

    def close(self):
        try:
            try:
                if getattr(self,'gain_control',None) is not None:
                    restored=self.gain_control.close()
                    if self.owner is not None:self.owner.controls['isp_gain_restore']=restored
            finally:
                if self.owner is not None:self.owner.close()
        finally:
            self.owner=None;self.gain_control=None
            if self.previous_light is not None:
                self.lamp.value(self.previous_light);self.previous_light=None


def main(control_stop=None):
    profile=load_profile();args=baseline_arguments(pipeline.parse_arguments(),profile)
    args.sdk_init_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    prior,lane=transformed_prior(profile,args.roi)
    def tracker_factory(corridor,**kwargs):
        selected=[max(corridor[0],lane[0]),max(corridor[1],lane[1]),min(corridor[2],lane[2]),min(corridor[3],lane[3])]
        kwargs['detector']=CenterlineGlintDetector(prior,kwargs['detector'])
        kwargs['config']=replace(kwargs.get('config',GlintPriorityConfig()),nominal_frame_interval_s=1/profile_rate(profile))
        return GlintPriorityTracker(selected,**kwargs)
    return pipeline.run(args,control_stop,source_factory=lambda a:Native30Source(a,profile),tracker_factory=tracker_factory)
