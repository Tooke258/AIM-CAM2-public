"""Startup-only AX ISP gain scope. No device or library load on import."""
import ctypes as ct
import json,time
from pathlib import Path

class NativeGainApi:
    def __init__(self,path):
        self.lib=ct.CDLL(str(Path(path).resolve()))
        self.lib.aim_camera_gain_abi.restype=ct.c_int
        self.lib.aim_camera_gain_schema.restype=ct.c_char_p
        if self.lib.aim_camera_gain_abi()!=1:raise RuntimeError('Camera-gain ABI mismatch')
        self.schema=self.lib.aim_camera_gain_schema().decode()
        self.lib.aim_camera_gain_create.restype=ct.c_void_p
        self.lib.aim_camera_gain_begin.argtypes=[ct.c_void_p,ct.c_ubyte,ct.c_int];self.lib.aim_camera_gain_begin.restype=ct.c_int
        self.lib.aim_camera_gain_restore.argtypes=[ct.c_void_p];self.lib.aim_camera_gain_restore.restype=ct.c_int
        self.lib.aim_camera_gain_destroy.argtypes=[ct.c_void_p]
        self.lib.aim_gain_read.argtypes=[ct.c_ubyte,ct.c_void_p,ct.c_size_t];self.lib.aim_gain_read.restype=ct.c_int
        self.context=self.lib.aim_camera_gain_create()
        if not self.context:raise RuntimeError('Cannot allocate camera-gain context')
    def read(self):
        buf=ct.create_string_buffer(16384);rc=self.lib.aim_gain_read(0,ct.addressof(buf),len(buf))
        if rc:raise RuntimeError('Camera gain read failed: '+str(rc))
        q=json.loads(buf.value.decode())
        if not q.get('guard_intact') or any(q[k]!=0 for k in ('rc_param','rc_status','rc_limit')):raise RuntimeError('Invalid camera gain readback')
        return q
    def begin(self,target):
        rc=self.lib.aim_camera_gain_begin(self.context,0,target)
        if rc:raise RuntimeError('Camera gain setup failed: '+str(rc))
    def restore(self):
        rc=self.lib.aim_camera_gain_restore(self.context)
        if rc not in (0,1):raise RuntimeError('Camera gain restore failed: '+str(rc))
    def close(self):
        if self.context:self.lib.aim_camera_gain_destroy(self.context);self.context=None

class CameraGainScope:
    def __init__(self,library,target=1024,api_factory=NativeGainApi):
        if type(target) is not int or target!=1024:raise ValueError('Only qualified 1x ISP gain is supported')
        self.target=target;self.before=None;self.active=None;self.restoration=None;self.closed=False
        self.api=api_factory(library)
        if self.api.schema!='AX620E_ISP_V4.0.39':
            self.api.close();raise RuntimeError('Unsupported ISP gain schema')
        try:
            if self.api.schema not in Path('/proc/ax_proc/isp/info').read_text():
                raise RuntimeError('Device ISP version does not match gain schema')
        except BaseException:self.api.close();raise
    @staticmethod
    def matches(q,wanted):
        return q.get('ae_enabled')==0 and q.get('manual_config')==wanted and q.get('exposure_status')==wanted
    def _wait(self,wanted):
        deadline=time.monotonic()+.5
        while True:
            q=self.api.read()
            if self.matches(q,wanted):return q
            if time.monotonic()>=deadline:raise RuntimeError('ISP gain/shutter readback mismatch: '+str(q))
            time.sleep(.01)
    def start(self):
        self.before=self.api.read()
        original=self.before['manual_config']
        if original!=self.before['exposure_status'] or self.before['ae_enabled']!=0:raise RuntimeError('Unstable initial gain state')
        self.api.begin(self.target)
        wanted=dict(original,analog_gain=1024,sensor_digital_gain=1024,sensor_total_analog_gain=1024,isp_gain=self.target,system_total_gain=self.target)
        self.active=self._wait(wanted)
        return dict(target_isp_gain=self.target,fixed_point_scale=1024,schema=self.api.schema,
                    before=original,active=self.active['exposure_status'],verified=True)
    def verify(self):
        if self.active is None:raise RuntimeError('ISP gain scope has not started')
        return self._wait(self.active['exposure_status'])
    def close(self):
        if self.closed:return self.restoration
        try:
            self.api.restore()
            if self.before is not None:
                self.restoration=dict(verified=True,restored=self._wait(self.before['manual_config'])['exposure_status'])
            return self.restoration
        finally:self.api.close();self.closed=True
