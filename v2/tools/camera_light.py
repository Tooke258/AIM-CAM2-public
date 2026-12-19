"""One lazy B25 owner per process; shared by the panel and capture pipeline."""
from pathlib import Path
import threading

_guard=threading.RLock()
_light=None


class CameraLight:
    def __init__(self):
        from maix import gpio,pinmap,err
        pin=next(v.split('=',1)[1] for v in Path('/boot/board').read_text().splitlines() if v.startswith('cam_light_io='))
        if pin!='B25':raise RuntimeError('Unsupported camera light pin: '+pin)
        err.check_raise(pinmap.set_pin_function(pin,'GPIO'+pin))
        self.pin=pin;self.gpio=gpio.GPIO(pin,gpio.Mode.OUT)

    def value(self,enabled=None):
        with _guard:
            if enabled is not None:
                if type(enabled) not in (int,bool) or enabled not in (0,1):raise ValueError('Light must be ON or OFF')
                self.gpio.value(int(enabled))
            actual=int(self.gpio.value())
            if enabled is not None and actual!=int(enabled):raise RuntimeError('Camera light readback mismatch')
            return actual


def get_light():
    global _light
    with _guard:
        if _light is None:_light=CameraLight()
        return _light
