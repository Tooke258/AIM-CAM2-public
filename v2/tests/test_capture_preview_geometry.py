from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2/'tools'), str(V2/'maixcam2_capture_app'),
                str(V2/'maixcam2_viewfinder_app'), str(V2/'maixcam2_glint_app')]
from preview_geometry import preview_profile, ivps_window
from preview_core import Viewport, ZOOMS
from capture_camera import CaptureCamera


class CapturePreviewGeometryTests(unittest.TestCase):
    def test_full_view_is_sensor_full_extent_for_each_mode(self):
        self.assertEqual(preview_profile('smartsens_sc850sl', 30)['ivps_extent'], [3840, 2160])
        self.assertEqual(ivps_window([0, 0, 1920, 1080], preview_profile('sc850sl', 30)), [0, 0, 3840, 2160])
        self.assertEqual(ivps_window([0, 0, 1920, 1080], preview_profile('sc850sl', 60)), [0, 0, 1920, 1080])

    def test_zoom_and_off_center_offsets_scale_in_the_same_coordinates(self):
        for fps in (30, 60):
            factor = 2 if fps == 30 else 1
            profile = preview_profile('sc850sl', fps)
            self.assertEqual(ivps_window([480, 270, 960, 540], profile), [v*factor for v in (480, 270, 960, 540)])
            self.assertEqual(ivps_window([960, 40, 480, 270], profile), [v*factor for v in (960, 40, 480, 270)])

    def test_all_ui_windows_remain_even_and_inside_active_mode(self):
        view = Viewport()
        for fps in (30, 60):
            profile = preview_profile('sc850sl', fps)
            for zoom in ZOOMS:
                view.zoom = zoom
                for focus in ([0, 0], [1920, 1080], [1200, 240]):
                    view.focus = focus
                    x, y, w, h = ivps_window(view.window(), profile)
                    self.assertTrue(all(v % 2 == 0 for v in (x, y, w, h)))
                    self.assertGreaterEqual(x, 0);self.assertGreaterEqual(y, 0)
                    self.assertLessEqual(x+w, profile['ivps_extent'][0])
                    self.assertLessEqual(y+h, profile['ivps_extent'][1])

    def test_unverified_modes_and_invalid_windows_fail_explicitly(self):
        for args in [('other', 30), ('sc850sl', 120), ('sc850sl', 30, (3840, 2160))]:
            with self.assertRaises(ValueError):preview_profile(*args)
        for window in ([0, 0, 1922, 1080], [1, 0, 960, 540], [0, 0, 0, 540]):
            with self.assertRaises(ValueError):ivps_window(window, preview_profile('sc850sl', 30))

    def test_adapter_passes_transformed_window_and_never_changes_source_window(self):
        class Frame:
            def width(self):return 640
            def height(self):return 360
            def to_bytes(self, copy=False):return bytes(640*360*3)
        class Preview:
            def __init__(self):self.windows=[];self.skipped=[]
            def set_windowing(self, window):self.windows.append(window);return 0
            def skip_frames(self, count):self.skipped.append(count)
            def read(self, **kwargs):return Frame()
        class Source:
            def __init__(self, preview):self.preview=preview
            def add_channel(self, *args, **kwargs):return self.preview
            def set_windowing(self, *args):raise AssertionError('Source capture window must not change')
        fake=types.SimpleNamespace(image=types.SimpleNamespace(Format=types.SimpleNamespace(FMT_RGB888=0)),
                                   err=types.SimpleNamespace(check_raise=lambda _:None))
        for fps in (30, 60):
            adapter=CaptureCamera.__new__(CaptureCamera)
            preview=Preview();adapter.source=Source(preview);adapter.preview=None
            adapter.controls={'requested_fps':fps};adapter.preview_geometry=preview_profile('sc850sl',fps)
            with patch.dict(sys.modules, {'maix':fake}):
                window=[0,0,1920,1080]
                rgb=adapter.preview_read(window)
                adapter.preview_read(window)
            self.assertEqual(rgb.shape,(360,640,3))
            self.assertEqual(preview.windows,[ivps_window(window,adapter.preview_geometry)])
            self.assertEqual(window,[0,0,1920,1080])


if __name__ == '__main__':unittest.main()
