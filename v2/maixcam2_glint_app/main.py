"""Touchscreen and headless capture App. No screen/camera activity on import."""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import shlex
import signal
import sys
import traceback
import uuid

APP_ID = 'aim_glint_30'
PIPELINE_MODULE = 'live_glint_pipeline'
COMMON_CAPTURE_LOCK = None
ROOT = Path(__file__).resolve().parent
_runtime=ROOT/'runtime' if (ROOT/'runtime').is_dir() else ROOT.parent/'tools'
if str(_runtime) not in sys.path:sys.path.insert(0,str(_runtime))
from roi_geometry import DEFAULT_ROI,validate_roi,from_settings


def arguments(argv, start_param=''):
    clean = [s for s in argv if s.strip()]
    if not clean:
        clean = shlex.split(start_param)
    elif len(clean) == 1 and clean[0].startswith('--') and ' ' in clean[0]:
        clean = shlex.split(clean[0])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float)
    p.add_argument('--continuous',action='store_true',help='Bounded background recording; default runs until requested to exit')
    p.add_argument('--preview-hz',type=int,choices=(0,1,2,5),default=5)
    p.add_argument('--identity-audit',action='store_true')
    p.add_argument('--legacy-glint-identity',action='store_true')
    p.add_argument('--light-profile',action='store_true',help='Opt-in bounded per-frame CPU/schedstat and producer stage CPU clocks')
    p.add_argument('--producer-nice',type=int,choices=(-10,0),help='Opt-in main-thread ordinary nice; no realtime policy changes')
    p.add_argument('--data-root', type=Path, default=Path('/maixapp/share')/APP_ID)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--light',choices=('on','off'),default='on')
    p.add_argument('--exposure-us',type=int,choices=(2500,2750,3000),default=None,
                   help='Explicit exposure override; absent preserves the packaged baseline')
    p.add_argument('--screen-preview',action='store_true')
    p.add_argument('--roi',nargs=4,type=int,default=list(DEFAULT_ROI),metavar=('X','Y','W','H'))
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--ui',action='store_true',help='Touchscreen configuration; no automatic capture')
    mode.add_argument('--headless',action='store_true',help='Explicit capture without touchscreen')
    p.add_argument('--result-output',action='store_true')
    p.add_argument('--result-bind',default='10.6.100.1')
    p.add_argument('--result-port',type=int,default=18766)
    p.add_argument('--result-max-age-ms',type=int,default=100)
    p.add_argument('--result-ack-timeout-ms',type=int,default=250)
    a = p.parse_args(clean)
    try:a.roi=validate_roi(a.roi)
    except ValueError as error:p.error(str(error))
    if a.seconds is None:a.seconds=0. if a.continuous else 120.
    if a.identity_audit and not a.continuous:p.error('--identity-audit requires --continuous')
    if not math.isfinite(a.seconds) or not (0<=a.seconds<=86400 if a.continuous else 1<=a.seconds<=120):
        p.error('finite RAM capture: 1..120 seconds; continuous recording: 0..86400 seconds (0 means until exit)')
    from glint_settings import validate
    try:validate(dict(bind=a.result_bind,port=a.result_port,max_age_ms=a.result_max_age_ms,ack_timeout_ms=a.result_ack_timeout_ms))
    except (ValueError,TypeError) as error:p.error(str(error))
    return a


def verify_assets(root):
    files = json.loads((root/'manifest.json').read_text())['files']
    for name, digest in files.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Asset path escaped App directory')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError('App asset hash mismatch: '+name)
    return files


def desktop_pids(proc=Path('/proc')):
    result = []
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            if (p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0') == [b'/maixapp/apps/launcher/launcher', b'daemon']:
                result.append(int(p.name))
        except OSError:
            continue
    return result


@contextmanager
def exclusive_capture(path):
    import fcntl
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def runtime_outputs(dark=True):
    # camera_light owns the single process-lifetime GPIO handle. Never request
    # B25 here a second time, even after a short-lived Python handle is gone.
    if not dark:return dict(light_control='shared camera_light owner',backlight_control='status panel')
    path = Path('/sys/class/pwm/pwmchip0/pwm3/duty_cycle')
    try:
        path.write_text('0')
        duty = path.read_text().strip()
    except FileNotFoundError:
        # The desktop's Display destructor unexports its PWM channel on a
        # normal App transition. A headless App must not recreate that Display.
        duty = None
    return dict(light_control='shared camera_light owner', backlight_duty_cycle=duty)


def run_capture(root, destination, seconds, backend, pipeline,continuous=False,preview_hz=5,identity_audit=False,legacy_identity=False,light_profile=False,producer_nice=None,result_options=None,result_status=None,screen_status=False,light_enabled=True,light_shared=False,screen_preview=False,roi=DEFAULT_ROI,exposure_us=None):
    app, err = backend
    original = app.get_sys_config_kv('npu', 'ai_isp', '__MISSING__')
    if original not in ('0', '1'):
        raise RuntimeError('Expected explicit AI ISP configuration')
    before_argv = sys.argv
    handlers = {}
    requested = []
    def request_stop(signum, _frame):
        requested.append(signum)
        app.set_exit_flag(True)
    restored = dict(ai_isp_original=original, verified=False)
    try:
        for name in ('SIGUSR1', 'SIGTERM', 'SIGINT'):
            if hasattr(signal, name):
                number = getattr(signal, name)
                handlers[number] = signal.signal(number, request_stop)
        err.check_raise(app.set_sys_config_kv('npu', 'ai_isp', '0'))
        if app.get_sys_config_kv('npu', 'ai_isp', '') != '0':
            raise RuntimeError('AI ISP OFF readback failed')
        runtime_outputs(dark=not screen_status)
        sys.argv = ['live_glint_pipeline', '--output', str(destination/'capture'),
                    '--library', str(root/'lib/libaim_white_glint.so'),
                    '--front-library', str(root/'lib/libaim_nv21_front.so'),
                    '--npu-model', str(root/'models/yolo26-one2many.axmodel'),
                    '--seconds', str(seconds), '--fps', '30', '--preview-hz', str(preview_hz),
                    '--exposure-us', str(exposure_us if exposure_us is not None else 8000), '--gain', '1024', '--precollect',
                    '--compact-trace', '--no-roi-crc', '--app-exit']
        if exposure_us is not None and PIPELINE_MODULE=='parallel_glint_app_baseline':
            sys.argv+=['--exposure-override-us',str(exposure_us)]
        sys.argv+=['--stream-output','--freeze-cycle-gc','--preview-after-release'] if continuous else ['--defer-preview','--defer-cycle-gc']
        if identity_audit:sys.argv+=['--identity-audit']
        if legacy_identity:sys.argv+=['--legacy-glint-identity']
        if light_profile:sys.argv+=['--light-profile']
        if producer_nice is not None:sys.argv+=['--producer-nice',str(producer_nice)]
        if screen_preview:sys.argv+=['--screen-preview']
        sys.argv+=['--roi',*map(str,validate_roi(roi))]
        sys.argv+=['--light','keep' if light_shared else ('on' if light_enabled else 'off')]
        if result_options:
            if result_options.get('enabled'):sys.argv+=['--result-output']
            for key in ('bind','port','max_age_ms','ack_timeout_ms'):
                sys.argv+=['--result-'+key.replace('_','-'),str(result_options[key])]
        if result_status is not None:sys.argv+=['--result-status',str(result_status)]
        pipeline()
    finally:
        sys.argv = before_argv
        for number, handler in handlers.items():
            signal.signal(number, handler)
        try:
            err.check_raise(app.set_sys_config_kv('npu', 'ai_isp', original))
            restored['ai_isp_after'] = app.get_sys_config_kv('npu', 'ai_isp', '__MISSING__')
            restored['verified'] = restored['ai_isp_after'] == original
            restored.update(runtime_outputs(dark=not screen_status), requested_stop_signals=requested)
            if not restored['verified']:
                raise RuntimeError('AI ISP restoration failed')
        finally:
            (destination/'restore.json').write_text(json.dumps(restored, indent=2)+'\n')


def capture_session(a,files,control_stop=None,on_created=None,screen_status=False):
    ui=desktop_pids()
    if ui:raise RuntimeError('Desktop UI must exit before capture')
    a.data_root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        if COMMON_CAPTURE_LOCK is not None:
            common = Path(COMMON_CAPTURE_LOCK)
            common.parent.mkdir(parents=True, exist_ok=True)
            locks.enter_context(exclusive_capture(common))
        locks.enter_context(exclusive_capture(a.data_root/'.capture.lock'))
        name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        destination = a.data_root/'captures'/name
        destination.mkdir(parents=True)
        (a.data_root/'last-run.json').write_text(json.dumps(dict(path=str(destination)))+'\n')
        if on_created:on_created(destination)
        result_options=dict(enabled=a.result_output,bind=a.result_bind,port=a.result_port,
                            max_age_ms=a.result_max_age_ms,ack_timeout_ms=a.result_ack_timeout_ms)
        session = dict(app_id=APP_ID, pid=os.getpid(), seconds=a.seconds, continuous=a.continuous,preview_hz=a.preview_hz,desktop_pids=ui,
                       cgroup=Path('/proc/self/cgroup').read_text(), files=files,light_profile=a.light_profile,producer_nice=a.producer_nice,
                       timestamp_reference='camera.read return, not exposure', angle_valid=False,
                       result_output=result_options,screen_status=screen_status,initial_light=a.light,screen_preview=a.screen_preview,roi_xywh=a.roi,
                       exposure_override_us=a.exposure_us)
        (destination/'session.json').write_text(json.dumps(session, indent=2)+'\n')
        if str(ROOT/'runtime') not in sys.path:sys.path.insert(0, str(ROOT/'runtime'))
        from maix import app, err
        app.set_app_id(APP_ID)
        import importlib
        pipeline_module = importlib.import_module(PIPELINE_MODULE)
        before_affinity=os.sched_getaffinity(0)
        try:
            pipeline=lambda:pipeline_module.main(control_stop=control_stop)
            run_capture(ROOT, destination, a.seconds, (app, err), pipeline,a.continuous,a.preview_hz,a.identity_audit,a.legacy_glint_identity,a.light_profile,a.producer_nice,
                        result_options=result_options,result_status=destination/'capture/result-status.json' if on_created or a.result_output else None,screen_status=screen_status,light_enabled=a.light=='on',light_shared=on_created is not None,screen_preview=a.screen_preview,roi=a.roi,exposure_us=a.exposure_us)
        except BaseException as error:
            (destination/'app-error.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc()))+'\n')
            raise
        finally:os.sched_setaffinity(0,before_affinity)
        return destination


@contextmanager
def ui_capture_isp(backend):
    """Keep one ISP configuration across Display and camera lifetimes."""
    app, err = backend
    original = app.get_sys_config_kv('npu', 'ai_isp', '__MISSING__')
    if original not in ('0', '1'):
        raise RuntimeError('Expected explicit AI ISP configuration')
    try:
        # Display initializes the multimedia engine too. Changing the ISP
        # configuration after that initialization can make Camera fail even
        # after Display.close(). Nested captures must therefore also see OFF.
        err.check_raise(app.set_sys_config_kv('npu', 'ai_isp', '0'))
        if app.get_sys_config_kv('npu', 'ai_isp', '') != '0':
            raise RuntimeError('UI AI ISP OFF readback failed')
        yield
    finally:
        err.check_raise(app.set_sys_config_kv('npu', 'ai_isp', original))
        if app.get_sys_config_kv('npu', 'ai_isp', '__MISSING__') != original:
            raise RuntimeError('UI AI ISP restoration failed')


def main(argv=None):
    raw=sys.argv[1:] if argv is None else argv;start_param=os.environ.get('APP_START_PARAM','')
    a=arguments(raw,start_param);files=verify_assets(ROOT);desktop=desktop_pids()
    if a.probe:
        print(json.dumps(dict(app_id=APP_ID,verified_files=len(files),desktop_pids=desktop)));return
    if desktop:raise RuntimeError('Launch from the App menu so the desktop UI exits first')
    from maix import app, err
    app.set_app_id(APP_ID)
    if str(ROOT/'runtime') not in sys.path:sys.path.insert(0,str(ROOT/'runtime'))
    show_ui=a.ui or (not a.headless and not any(s.strip() for s in raw) and not start_param.strip())
    if show_ui:
        from glint_panel import run
        def capture(settings,stop,on_created):
            options=argparse.Namespace(**vars(a))
            options.seconds=settings['seconds'];options.continuous=True
            options.preview_hz=settings['preview_hz'];options.producer_nice=settings['producer_nice']
            options.exposure_us=settings.get('exposure_us')
            options.roi=from_settings(settings)
            options.screen_preview=settings['screen_mode']=='status'
            options.light='on' if settings['light_enabled'] else 'off'
            options.result_output=settings['output_enabled'];options.result_bind=settings['bind'];options.result_port=settings['port']
            options.result_max_age_ms=settings['max_age_ms'];options.result_ack_timeout_ms=settings['ack_timeout_ms']
            return capture_session(options,files,stop,on_created,settings['screen_mode']!='dark')
        with ui_capture_isp((app, err)):
            run(a.data_root,capture)
    else:capture_session(a,files)


if __name__ == '__main__':
    main()
