"""SC850SL output-to-IVPS coordinates, verified on CAM2 2026-12-02.

The SDK get_sensor_size() reports 3840x2160 even in the 1080p60 mode.
Its set_windowing() validates against the *active* VIN size instead.
Only the tested 1920x1080 output modes are accepted here.
"""
from fractions import Fraction

SOURCE_SIZE = (1920, 1080)


def preview_profile(device_name, fps, source_size=SOURCE_SIZE):
    if str(device_name).lower() not in ('sc850sl', 'smartsens_sc850sl') or tuple(source_size) != SOURCE_SIZE:
        raise ValueError('Preview geometry is only qualified for SC850SL 1920x1080 output')
    if type(fps) is not int or fps not in (30, 60):
        raise ValueError('Preview geometry is only qualified for 30/60 FPS')
    return dict(name='sc850sl-1920x1080-%dfps-20261202' % fps, device_name=str(device_name),
                source_size=list(SOURCE_SIZE),
                ivps_extent=[3840, 2160] if fps == 30 else [1920, 1080])


def ivps_window(window, profile):
    """Translate the displayed full-source XYWH once, without changing ROI."""
    if (not isinstance(window, (tuple, list)) or len(window) != 4
            or any(type(v) is not int or v % 2 for v in window)):
        raise ValueError('Preview window must contain four even integer pixels')
    x, y, w, h = window
    sw, sh = profile['source_size']
    iw, ih = profile['ivps_extent']
    if min(x, y) < 0 or min(w, h) < 2 or x+w > sw or y+h > sh:
        raise ValueError('Preview window outside source output')
    result = [Fraction(x*iw, sw), Fraction(y*ih, sh),
              Fraction(w*iw, sw), Fraction(h*ih, sh)]
    if any(v.denominator != 1 or int(v) % 2 for v in result):
        raise ValueError('Preview window does not map to even IVPS pixels')
    return list(map(int, result))
