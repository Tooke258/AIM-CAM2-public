import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from camera_controls import configure_capture


class CameraControlsTests(unittest.TestCase):
    def camera(self,status=0):
        class Camera:
            def __init__(self):self.rate=60;self.calls=[];self.shutter=0;self.amplification=0
            def exposure(self,value=None):
                if value is not None:self.rate=1e6/value;self.shutter=value;self.calls.append(('exposure',value))
                return self.shutter
            def gain(self,value=None):
                if value is not None:self.amplification=value;self.calls.append(('gain',value))
                return self.amplification
            def set_fps(self,value):self.shutter=1e6/value;self.calls.append(('rate',value));return status
            def skip_frames(self,value):self.calls.append(('skip',value))
        return Camera()
    def test_30fps_preserves_short_exposure_and_does_not_trust_getter(self):
        cam=self.camera();configure_capture(cam,30,8000,1024)
        self.assertEqual(cam.rate,125)
        self.assertEqual(cam.shutter,8000)
        self.assertNotIn(('rate',30),cam.calls)
        self.assertEqual(cam.calls[-1],('skip',15))
    def test_60fps_reference_does_not_add_rate_setter(self):
        cam=self.camera();configure_capture(cam,60,8000,1024)
        self.assertNotIn(('rate',60),cam.calls)
    def test_exposure_overwrite_is_not_silently_accepted(self):
        cam=self.camera()
        cam.skip_frames=lambda _:setattr(cam,'shutter',33303)
        with self.assertRaisesRegex(RuntimeError,'readback mismatch'):configure_capture(cam,30,8000,1024)
    def test_system_gain_readback_is_not_compared_to_requested_analog_gain(self):
        cam=self.camera();calls=[]
        def gain(value=None):
            if value is not None:calls.append(value)
            return 10568
        cam.gain=gain
        result=configure_capture(cam,30,8000,1024)
        self.assertEqual(calls,[1024]);self.assertEqual(result['system_total_gain_reported'],10568)
        self.assertEqual(result['analog_gain_requested'],1024)
        self.assertFalse(result['analog_gain_equality_verified']);self.assertTrue(result['exposure_readback_verified'])
    def test_invalid_system_gain_readback_is_still_rejected(self):
        for value in [0,-1,float('nan'),float('inf')]:
            cam=self.camera();cam.gain=lambda request=None:value
            with self.assertRaisesRegex(RuntimeError,'Invalid system gain'):configure_capture(cam,30,8000,1024)
