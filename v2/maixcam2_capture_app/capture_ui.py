"""640x480 touch UI; no algorithm overlays are written into recorded pixels."""
import cv2
import numpy as np

from capture_core import MIB, source_rate
from preview_core import VIEW

BG, FG, DIM, GREEN, RED = (17, 25, 37), (232, 240, 248), (152, 175, 194), (100, 235, 173), (250, 139, 125)


def text(canvas, value, x, y, color=FG, scale=.49):
    cv2.putText(canvas, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def controls(page, settings, status):
    if page == 'preview':
        return [('exit', 'EXIT', (548, 7, 84, 42)), ('minus', '-', (8, 430, 44, 42)),
                ('plus', '+', (58, 430, 44, 42)), ('fit', 'FIT', (108, 430, 54, 42)),
                ('box', 'BOX', (168, 430, 54, 42)), ('roi', 'ROI', (228, 430, 60, 42)),
                ('config', 'SET', (294, 430, 74, 42)), ('lamp', 'LAMP', (374, 430, 104, 42)),
                ('confirm', 'RECORD >', (484, 430, 148, 42))]
    if page == 'config':
        return [('fps', 'CAM %d / SAVE %d FPS' % (source_rate(settings), settings['fps']), (18, 80, 292, 47)),
                ('seconds', 'Duration: %d s' % settings['seconds'], (328, 80, 294, 47)),
                ('ram_mib', 'RAM cap: %d MiB' % settings['ram_mib'], (18, 137, 292, 47)),
                ('exposure_us', 'Exposure: %d us' % settings['exposure_us'], (328, 137, 294, 47)),
                ('gain', 'Analog gain: %d' % settings['gain'], (18, 194, 292, 47)),
                ('label', 'Scene: ' + settings['label'], (328, 194, 294, 47)),
                ('import_roi', 'IMPORT TRACKING ROI (read only)', (18, 251, 604, 47)),
                ('back', 'PREVIEW', (18, 410, 292, 54)), ('save', 'SAVE SETTINGS', (328, 410, 294, 54))]
    if page == 'confirm':
        return [('back', 'BACK', (18, 410, 292, 54)), ('record', 'START CAPTURE', (328, 410, 294, 54))]
    state = status.get('state', '')
    if state in ('ARMING', 'COUNTDOWN', 'RECORDING'):
        return [('stop', 'STOP AND SAVE', (18, 410, 604, 54))]
    if state == 'SAVE_FAILED':
        return [('retry', 'RETRY SAVE (RAM RETAINED)', (18, 410, 604, 54))]
    if state in ('DONE', 'ERROR'):
        return [('back', 'BACK TO PREVIEW', (18, 410, 292, 54)), ('exit', 'EXIT', (328, 410, 294, 54))]
    return []  # Saving cannot be interrupted from the touch panel.


def hit(buttons, x, y):
    for action, _, (left, top, width, height) in buttons:
        if left <= x < left+width and top <= y < top+height:
            return action
    return None


def render(page, settings, *, status=None, plan=None, lamp=False, note='', rgb=None,
           viewport=None, box=False, drag=None):
    status = status or {}
    canvas = np.full((480, 640, 3), BG, np.uint8)
    roi = settings['roi']
    text(canvas, 'AIM MATERIAL CAPTURE', 12, 24, GREEN, .63)
    if page == 'preview':
        zoom = 1920 / viewport.window()[2] if viewport is not None else 1.
        text(canvas, 'ROI (%d,%d) %dx%d | CAM %d / SAVE %d | %.2fx' % (*roi, source_rate(settings), settings['fps'], zoom), 12, 48, DIM, .39)
        if rgb is not None:
            canvas[60:420] = rgb
            tile = canvas[60:420]
            def point(p):
                px, py = viewport.screen(p)
                return round(px), round(py-60)
            x, y, w, h = roi
            cv2.rectangle(tile, point((x, y)), point((x+w, y+h)), GREEN, 2)
            if drag:
                cv2.rectangle(tile, point(drag[0]), point(drag[1]), (255, 220, 80), 1)
            cv2.rectangle(tile, (4, 4), (450, 31), BG, -1)
            text(tile, ('BOX: drag a new ROI' if box else 'Drag to pan; +/- zoom; FIT/full'), 10, 24, GREEN, .46)
        else:
            text(canvas, 'Opening camera / waiting for preview...', 32, 230, DIM, .55)
    elif page == 'config':
        text(canvas, 'Tap CAM/SAVE to cycle; CAM 60 / SAVE 30 is preferred.', 18, 322, DIM, .45)
        text(canvas, 'Source 1920x1080 NV21; ROI is copied without resize.', 18, 346, DIM, .47)
        if plan:
            text(canvas, 'RAM plan: %.0f MiB / up to %.1f s at requested FPS' %
                 (plan['allocated_bytes']/MIB, plan['nominal_capacity_seconds']), 18, 371, GREEN, .46)
    elif page == 'confirm':
        lines = [('Camera %d FPS / save %d FPS requested' % (source_rate(settings), settings['fps']), FG),
                 ('ROI XYWH: ' + str(roi), FG),
                 ('Exposure %d us / gain %d / lamp %s' % (settings['exposure_us'], settings['gain'], 'ON' if lamp else 'OFF'), FG),
                 ('Scene: %s | requested %d seconds' % (settings['label'], settings['seconds']), FG),
                 ('Raw selected reads; NO YOLO or tracking.', GREEN),
                 ('Preview closes. Camera warms up, then 3s countdown.', DIM),
                 ('Stop early with STOP; frames save after acquisition.', DIM),
                 ('Keep power on until SAVED. Read time != exposure.', DIM)]
        if plan:
            lines.insert(4, ('RAM: %.0f MiB, max %d frames (~%.1fs)' %
                            (plan['allocated_bytes']/MIB, plan['capacity'], plan['nominal_capacity_seconds']),
                            RED if plan['capacity_limited'] else GREEN))
        for i, (line, color) in enumerate(lines):
            text(canvas, line, 18, 92+i*31, color, .48)
    else:
        state = status.get('state', 'ARMING')
        text(canvas, state + ('  %d...' % status.get('countdown', 0) if state == 'COUNTDOWN' else ''), 18, 105,
             RED if state in ('ERROR', 'SAVE_FAILED') else GREEN, .95)
        text(canvas, 'Frames in RAM / captured: %d' % status.get('frames', 0), 18, 151, FG, .61)
        text(canvas, 'Elapsed: %.2f s' % status.get('elapsed_s', 0), 18, 186, FG, .58)
        text(canvas, 'ROI: ' + str(roi) + ' | CAM %d / SAVE %d' % (source_rate(settings), settings['fps']), 18, 223, DIM, .46)
        if state == 'SAVING':
            fraction = status.get('saved_fraction', 0)
            cv2.rectangle(canvas, (18, 250), (622, 276), DIM, 1)
            cv2.rectangle(canvas, (20, 252), (20+round(600*fraction), 274), GREEN, -1)
            text(canvas, 'Writing raw data: %.0f%%. Keep power connected.' % (fraction*100), 18, 307, GREEN, .48)
        elif state == 'DONE':
            result = status.get('result', {})
            text(canvas, 'SAVED | stop: ' + result.get('stop_reason', '?'), 18, 265, GREEN, .54)
            text(canvas, 'Saved cadence: %s Hz | not verified exposure FPS' %
                 ('%.2f' % result['timing']['read_hz'] if result.get('timing', {}).get('read_hz') else '--'), 18, 296, DIM, .46)
            sel=result.get('selection',{})
            text(canvas, 'SDK reads %d / intentionally skipped %d' % (sel.get('successful_sdk_reads',0),sel.get('intentional_skips',0)),18,319,DIM,.44)
        else:
            text(canvas, status.get('message', '')[:76], 18, 265, DIM, .46)
            if state=='RECORDING':
                text(canvas, 'SDK reads %d / intentionally skipped %d' % (status.get('source_reads',0),status.get('intentional_skips',0)),18,296,DIM,.44)
        path = status.get('directory', '')
        text(canvas, path.rsplit('/', 1)[-1], 18, 342, DIM, .43)
        error = status.get('error') or status.get('capture_error')
        if error:
            for i in range(2):
                text(canvas, str(error)[i*73:(i+1)*73], 18, 365+i*22, RED, .43)
    buttons = controls(page, settings, status)
    for action, label, (x, y, w, h) in buttons:
        active = (action == 'lamp' and lamp) or (action == 'box' and box)
        if action == 'lamp':
            label = 'LAMP ' + ('ON' if lamp else 'OFF')
        cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), (46, 65, 83), -1)
        cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), GREEN if active else DIM, 1)
        text(canvas, label, x+8, y+h//2+6, GREEN if active else FG, .43 if page == 'preview' else .52)
    if note:
        cv2.rectangle(canvas, (0, 382), (639, 409), BG, -1)
        text(canvas, note[:87], 12, 401, RED, .43)
    return canvas, buttons
