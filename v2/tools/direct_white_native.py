"""One native call for rectangular components; explicit backend, no fallback.

ctypes.CDLL releases the GIL during detection. The lock covers borrowed result
storage and its conversion to owned dictionaries. Configuration is cached.
"""
import ctypes as ct
import threading
from pathlib import Path
import numpy as np
from direct_white_glint import DirectGlintConfig


class Config(ct.Structure):
    _fields_=[(n,ct.c_int) for n in ['threshold','minimum_peak','minimum_area','maximum_area']]+[
        (n,ct.c_double) for n in ['maximum_axis_ratio','competing_ratio','competing_distance']]+[
        ('reject_border',ct.c_int),('minimum_mean_excess',ct.c_double)]


class Candidate(ct.Structure):
    _fields_=[('x',ct.c_double),('y',ct.c_double),('area',ct.c_int),('peak',ct.c_int)]+[
        (n,ct.c_double) for n in ['mass','ceiling_fraction','axis_ratio','radius']]+[
        (n,ct.c_int) for n in ['x0','y0','x1','y1']]


class Result(ct.Structure):
    _fields_=[('code',ct.c_int),('count',ct.c_int),('milliseconds',ct.c_double),('candidates',ct.POINTER(Candidate))]


class NativeDirectWhite:
    def __init__(self,library):
        self.library=Path(library).resolve();self.lock=threading.Lock();self.context=None
        self.lib=ct.CDLL(str(self.library));self.cached_config=None;self.native_config=None
        self.lib.aim_direct_abi.restype=ct.c_int
        if self.lib.aim_direct_abi()!=1:raise RuntimeError('Direct-white ABI mismatch')
        for name,kind in [('config',Config),('candidate',Candidate),('result',Result)]:
            fn=getattr(self.lib,'aim_direct_'+name+'_size');fn.restype=ct.c_int
            if fn()!=ct.sizeof(kind):raise RuntimeError('Direct-white structure mismatch: '+name)
        self.lib.aim_direct_create.restype=ct.c_void_p
        self.lib.aim_direct_destroy.argtypes=[ct.c_void_p]
        self.lib.aim_direct_run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int64,ct.POINTER(Config),ct.POINTER(Result)]
        self.lib.aim_direct_run.restype=ct.c_int
        self.lib.aim_direct_opencv.restype=ct.c_char_p
        self.opencv_version=self.lib.aim_direct_opencv().decode()
        self.context=self.lib.aim_direct_create()
        if not self.context:raise RuntimeError('Cannot create direct-white context')
        self.result=Result();self.last_native_ms=0.

    def __call__(self,white,config=DirectGlintConfig(),origin=(0,0)):
        if white.dtype!=np.uint8 or white.ndim!=2 or min(white.shape)<1:
            raise ValueError('Nonempty 8-bit white plane required')
        if not isinstance(config,DirectGlintConfig):raise TypeError('DirectGlintConfig required')
        if white.strides[1]!=1 or white.strides[0]<white.shape[1]:white=np.ascontiguousarray(white)
        x0,y0=origin
        with self.lock:
            if not self.context:raise RuntimeError('Closed direct-white context')
            if config!=self.cached_config:
                self.native_config=Config(config.threshold,config.minimum_peak,config.minimum_area,config.maximum_area,
                    config.maximum_axis_ratio,config.competing_ratio,config.competing_distance_px,
                    int(config.reject_border),config.minimum_mean_excess)
                self.cached_config=config
            result=self.result
            # Integer address marshalling avoids data_as/cast reference cycles.
            # The array remains alive for the entire synchronous native call.
            code=self.lib.aim_direct_run(self.context,white.ctypes.data,white.shape[1],white.shape[0],
                white.strides[0],ct.byref(self.native_config),ct.byref(result))
            if code<0:raise RuntimeError('Direct-white native call failed: '+str(code))
            if code not in (1,2,3) or result.code!=code or not 0<=result.count<=white.size or (result.count and not result.candidates):
                raise RuntimeError('Invalid direct-white native result')
            candidates=[]
            for i in range(result.count):
                c=result.candidates[i]
                candidates.append(dict(center=[c.x+x0,c.y+y0],area_px=c.area,mass=c.mass,peak=c.peak,
                    axis_ratio=c.axis_ratio,radius_proxy_px=c.radius,near_encoded_ceiling_fraction=c.ceiling_fraction,
                    box=[c.x0+x0,c.y0+y0,c.x1+x0,c.y1+y0]))
            self.last_native_ms=result.milliseconds
        value=dict(center=None,candidates=candidates,prediction_used=False,measurement_valid=False,
                   angle_valid=False,ball_identity_qualified=False)
        if code==2:return dict(value,reason='no_direct_white_component')
        if code==3:return dict(value,reason='ambiguous_direct_white_components')
        if not candidates:raise RuntimeError('Native success without candidate')
        return dict(value,center=candidates[0]['center'],selected=candidates[0],reason='current_direct_white_glint')

    def close(self):
        with self.lock:
            if self.context:self.lib.aim_direct_destroy(self.context);self.context=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
