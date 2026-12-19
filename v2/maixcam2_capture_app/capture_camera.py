"""Maix camera adapter; only the active owner opens/closes multimedia resources."""
import time

import numpy as np

from capture_core import FramePacket, source_rate


class CaptureCamera:
    def __init__(self, settings):
        from maix import camera, image
        from camera_controls import configure_capture
        from preview_geometry import preview_profile
        self.source = None
        self.preview = None
        try:
            camera_fps = source_rate(settings)
            self.source = camera.Camera(1920, 1080, image.Format.FMT_YVU420SP,
                                        fps=camera_fps, buff_num=2)
            self.source.exp_mode(camera.AeMode.Manual)
            self.source.skip_frames(camera_fps)
            self.controls = configure_capture(self.source, camera_fps,
                                              settings['exposure_us'], settings['gain'])
            self.controls.update(requested_fps=settings['fps'], camera_fps_requested=camera_fps, buff_num=2,
                                 ae_mode=str(self.source.exp_mode()), ai_isp_during_capture=False,
                                 awb_mode='SDK default, not locked or verified')
            self.preview_geometry = preview_profile(camera.get_device_name(), camera_fps)
            self.controls['preview_geometry_profile'] = self.preview_geometry
        except BaseException:
            self.close()
            raise

    def drain(self, count):
        self.source.skip_frames(count)

    def read(self):
        start = time.monotonic_ns()
        frame = self.source.read(block=True, block_ms=500)
        returned = time.monotonic_ns()
        if frame is None:
            return None
        if (frame.width(), frame.height()) != (1920, 1080):
            raise RuntimeError('Camera dimensions changed')
        from maix import image
        if frame.format() != image.Format.FMT_YVU420SP:
            raise RuntimeError('Camera format changed')
        from borrowed_nv21 import BorrowedNv21
        borrowed = BorrowedNv21(frame, image.image2cv)
        return FramePacket(borrowed.raw, (frame, borrowed), start, returned)

    def preview_read(self, window):
        from maix import image, err
        from preview_geometry import ivps_window
        if self.preview is None:
            self.preview = self.source.add_channel(640, 360, image.Format.FMT_RGB888,
                                                   fps=self.controls.get('camera_fps_requested', self.controls['requested_fps']), buff_num=2)
            self.window = None
        if window != self.window:
            # Window/ROI UI coordinates describe the 1920x1080 source output.
            # The IVPS API instead takes active sensor-input coordinates.
            err.check_raise(self.preview.set_windowing(ivps_window(window, self.preview_geometry)))
            self.preview.skip_frames(4)
            self.window = list(window)
        frame = self.preview.read(block=True, block_ms=500)
        if frame is None:
            raise RuntimeError('Preview read timeout')
        if (frame.width(), frame.height()) != (640, 360):
            raise RuntimeError('Preview dimensions changed')
        # This copy is only used in idle preview, never inside acquisition.
        return np.frombuffer(frame.to_bytes(copy=False), np.uint8).reshape(360, 640, 3).copy()

    def close(self):
        errors = []
        for key in ('preview', 'source'):
            resource = getattr(self, key, None)
            if resource is not None:
                try:
                    resource.close()
                except Exception as error:
                    errors.append(str(error))
                setattr(self, key, None)
        if errors:
            raise RuntimeError('; '.join(errors))
