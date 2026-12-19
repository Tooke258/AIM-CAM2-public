"""Standalone raw-material recorder. Importing the entry point opens no hardware."""
import argparse
import hashlib
import json
import shlex
import signal
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT/'roi_geometry.py').exists():
    sys.path[:0] = [str(ROOT.parent/'tools'), str(ROOT.parent/'maixcam2_glint_app'),
                    str(ROOT.parent/'maixcam2_viewfinder_app')]

from capture_core import (APP_ID, CaptureJob, LABELS, atomic_json, available_memory,
                          load_settings, make_plan, tracking_roi, validate_settings, next_capture_mode)
from capture_camera import CaptureCamera
from roi_geometry import DEFAULT_ROI, ROI_FIELDS, edit_roi
from preview_core import Viewport, selection
import capture_ui


def verify_assets():
    manifest = json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    if manifest['app_id'] != APP_ID:
        raise RuntimeError('Wrong App manifest')
    for name, digest in manifest['files'].items():
        target = (ROOT/name).resolve()
        if not target.is_relative_to(ROOT.resolve()) or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise RuntimeError('App asset mismatch: ' + name)


def arguments(argv, start_param=''):
    clean = [v for v in argv if v.strip()]
    if not clean:
        clean = shlex.split(start_param)
    elif len(clean) == 1 and ' ' in clean[0]:
        clean = shlex.split(clean[0])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/maixapp/share/aim_material_capture'))
    parser.add_argument('--shared-settings', type=Path, default=Path('/maixapp/share/aim_glint_30/settings.json'))
    return parser.parse_args(clean)


def run(args):
    import fcntl
    import cv2
    from maix import app, display, image, touchscreen, err
    from camera_light import get_light
    from glint_panel_view import hit as editor_hit
    from preview_ui import editor as roi_editor

    cv2.setNumThreads(1)
    app.set_app_id(APP_ID)
    app.set_exit_flag(False)
    args.data_root.mkdir(parents=True, exist_ok=True)
    settings_path = args.data_root/'settings.json'
    settings, note = load_settings(settings_path, args.shared_settings)
    page, editing, down, gesture, box = 'preview', None, False, None, False
    viewport = Viewport()
    viewport.fit_roi(settings['roi'])
    job = camera_owner = disp = touch = lock = light = None
    initial_isp = initial_light = None
    exit_requested = False
    note_until = time.monotonic()+5
    last_draw = 0.
    restore = {}

    def signal_stop(*_):
        nonlocal exit_requested
        exit_requested = True
        if job:
            job.stop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, signal_stop)

    def notice(message):
        nonlocal note, note_until, last_draw
        note, note_until, last_draw = str(message), time.monotonic()+5, 0.

    def close_preview():
        nonlocal camera_owner
        if camera_owner is not None:
            owner, camera_owner = camera_owner, None
            owner.close()

    def persist():
        atomic_json(settings_path, validate_settings(settings))

    def action(name):
        nonlocal page, settings, editing, job, box, exit_requested
        if name == 'exit':
            exit_requested = True
        elif name == 'plus':
            viewport.step(1)
        elif name == 'minus':
            viewport.step(-1)
        elif name == 'fit':
            if viewport.window() == [0, 0, 1920, 1080]:
                viewport.fit_roi(settings['roi'])
            else:
                viewport.full()
        elif name == 'box':
            box = not box
        elif name == 'lamp':
            light.value(not bool(light.value()))
        elif name in ('config', 'roi', 'confirm'):
            close_preview()
            page, editing = name, None
        elif name == 'back':
            if job and job.thread and job.thread.is_alive():
                return
            job = None
            page, editing = 'preview', None
        elif name == 'save':
            persist()
            notice('Saved locally. Tracking settings were not changed.')
        elif name == 'import_roi':
            settings['roi'] = tracking_roi(args.shared_settings)
            notice('Imported tracking ROI. Save to retain it in this App.')
        elif name == 'record':
            close_preview()
            persist()
            context = dict(body_lamp_on=bool(light.value()), ai_isp=False,
                           focus='manual lens setting, not electronically measured',
                           shared_roi_reference=str(args.shared_settings))
            job = CaptureJob(args.data_root/'captures', settings, CaptureCamera, context)
            page = 'capture'
            job.start()
        elif name == 'stop' and job:
            job.stop()
        elif name == 'retry' and job:
            job.retry_save()
        elif name == 'fps':
            settings = next_capture_mode(settings)
        elif name in ('seconds', 'ram_mib', 'exposure_us', 'gain', 'label'):
            choices = dict(seconds=(5, 10, 15, 30, 60, 120),
                           ram_mib=(128, 256, 512, 1024, 2048),
                           exposure_us=(1000, 2000, 2500, 2750, 3000, 4000, 8000, 12000),
                           gain=(512, 1024, 2048, 4096), label=LABELS)[name]
            current = settings[name]
            index = choices.index(current) if current in choices else -1
            candidate = dict(settings, **{name: choices[(index+1) % len(choices)]})
            settings = validate_settings(candidate)

    try:
        verify_assets()
        disp, touch = display.Display(), touchscreen.TouchScreen()
        disp.set_backlight(50)
        if (disp.width(), disp.height()) != (640, 480):
            raise RuntimeError('App requires a 640x480 touch display')
        lock_path = Path('/maixapp/share/aim_glint_30/.capture.lock')
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = lock_path.open('a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial_isp = app.get_sys_config_kv('npu', 'ai_isp', '__MISSING__')
        if initial_isp not in ('0', '1'):
            raise RuntimeError('AI ISP state unavailable')
        light = get_light()
        initial_light = light.value()
        err.check_raise(app.set_sys_config_kv('npu', 'ai_isp', '0'))
        buttons = []
        while True:
            if app.need_exit():
                signal_stop()
            state = job.snapshot() if job else {}
            if exit_requested:
                close_preview()
                if job:
                    job.stop()
                    if state.get('state') == 'SAVE_FAILED':
                        # Keep unsaved frames in RAM rather than silently abandoning them.
                        exit_requested = False
                        notice('Save failed. Free storage and RETRY SAVE before exit.')
                    elif job.thread.is_alive():
                        pass
                    else:
                        break
                else:
                    break
            now = time.monotonic()
            x, y, pressed = touch.read()
            if pressed and not down:
                try:
                    if page == 'roi':
                        name = editor_hit(x, y, 640, 480, buttons)
                        if editing:
                            if name == 'cancel':
                                editing = None
                            elif name == 'ok':
                                settings['roi'] = edit_roi(settings['roi'], editing[0], int(editing[1]))
                                editing = None
                            elif name == '<':
                                editing = (editing[0], editing[1][:-1])
                            elif name and name.isdigit() and len(editing[1]) < 5:
                                editing = (editing[0], editing[1]+name)
                        elif name in ROI_FIELDS:
                            editing = (name, '')
                        elif name == 'roi_base':
                            settings['roi'] = list(DEFAULT_ROI)
                        elif name == 'roi_center':
                            _, _, w, h = settings['roi']
                            settings['roi'] = [(1920-w)//4*2, (1080-h)//4*2, w, h]
                        elif name == 'roi_full':
                            settings['roi'] = [0, 0, 1920, 1080]
                        elif name:
                            action(name)
                    else:
                        name = capture_ui.hit(buttons, x, y)
                        if name:
                            action(name)
                        elif page == 'preview' and viewport.source(x, y) is not None:
                            gesture = dict(start=[x, y], last=[x, y], window=viewport.window(), box=box)
                except Exception as error:
                    notice(error)
                last_draw = 0.
            if pressed and gesture:
                gesture['last'] = [x, y]
                if not gesture['box']:
                    viewport.pan(gesture['window'], x-gesture['start'][0], y-gesture['start'][1])
            if not pressed and down and gesture:
                if gesture['box']:
                    settings['roi'] = selection(*[viewport.source(*gesture[key], window=gesture['window'], clamp=True)
                                                  for key in ('start', 'last')])
                gesture = None
            down = bool(pressed)
            if page == 'preview':
                if camera_owner is None:
                    boot, _ = capture_ui.render('preview', settings, lamp=bool(light.value()))
                    err.check_raise(disp.show(image.from_bytes(640, 480, image.Format.FMT_RGB888, boot.tobytes())))
                    camera_owner = CaptureCamera(settings)
                rgb = camera_owner.preview_read(viewport.window())
                drag = [viewport.source(*gesture[key], window=gesture['window'], clamp=True)
                        for key in ('start', 'last')] if gesture and gesture['box'] else None
                canvas, buttons = capture_ui.render(page, settings, lamp=bool(light.value()), rgb=rgb,
                    viewport=viewport, box=box, drag=drag, note=note if now<note_until else '')
            elif now-last_draw >= .5:
                plan = None
                if page in ('config', 'confirm'):
                    try:
                        plan = make_plan(settings, available_memory())
                    except ValueError as error:
                        notice(error)
                if page == 'roi':
                    values = dict(zip(ROI_FIELDS, settings['roi']))
                    canvas, buttons = roi_editor(values, message=note if now<note_until else '', editing=editing)
                    canvas[:68] = capture_ui.BG
                    capture_ui.text(canvas, 'AIM CAPTURE | LOCAL ROI', 18, 32, capture_ui.GREEN, .7)
                    capture_ui.text(canvas, 'Save affects only this recorder. Even full-image pixels.', 18, 57, capture_ui.DIM, .45)
                else:
                    canvas, buttons = capture_ui.render(page, settings, status=state, plan=plan,
                        lamp=bool(light.value()), note=note if now<note_until else '')
            else:
                time.sleep(.02)
                continue
            err.check_raise(disp.show(image.from_bytes(640, 480, image.Format.FMT_RGB888, canvas.tobytes())))
            last_draw = now
    except BaseException as error:
        atomic_json(args.data_root/'error.json', dict(error=str(error), traceback=traceback.format_exc()))
        if job:
            job.stop()
            job.thread.join()
            if job.snapshot().get('state') == 'SAVE_FAILED':
                # Wait for external recovery instead of exiting with silently lost RAM data.
                while job.snapshot().get('state') == 'SAVE_FAILED':
                    canvas, _ = capture_ui.render('capture', settings, status=job.snapshot())
                    if disp:
                        disp.show(image.from_bytes(640, 480, image.Format.FMT_RGB888, canvas.tobytes()))
                    if touch and touch.read()[2]:
                        job.retry_save()
                        job.thread.join()
                    time.sleep(.1)
        if disp and touch:
            canvas, _ = capture_ui.render('capture', settings, status=dict(state='ERROR', error=str(error)))
            capture_ui.text(canvas, 'Tap screen to return to desktop.', 18, 315, capture_ui.DIM)
            disp.show(image.from_bytes(640, 480, image.Format.FMT_RGB888, canvas.tobytes()))
            while not exit_requested and not app.need_exit():
                if touch.read()[2]:
                    break
                time.sleep(.05)
    finally:
        if job and job.thread and job.thread.is_alive():
            job.stop()
            job.thread.join()
        for name, obj in [('camera', camera_owner), ('touch', touch), ('display', disp)]:
            if obj is not None:
                try:
                    obj.close()
                except Exception as error:
                    restore[name+'_close_error'] = str(error)
        if light is not None and initial_light is not None:
            try:
                light.value(initial_light)
                restore['lamp_restored'] = light.value() == initial_light
            except Exception as error:
                restore['lamp_restore_error'] = str(error)
        if initial_isp in ('0', '1'):
            try:
                err.check_raise(app.set_sys_config_kv('npu', 'ai_isp', initial_isp))
                restore['ai_isp_restored'] = app.get_sys_config_kv('npu', 'ai_isp', '') == initial_isp
            except Exception as error:
                restore['ai_isp_restore_error'] = str(error)
        if lock:
            lock.close()
        atomic_json(args.data_root/'last-exit.json', restore)


if __name__ == '__main__':
    from maix import app
    run(arguments(sys.argv[1:], app.get_start_param()))
