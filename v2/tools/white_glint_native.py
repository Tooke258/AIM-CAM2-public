"""Explicit native backend; same output schema, no implicit fallback/default swap."""
import ctypes as ct
import os,threading
from pathlib import Path
import numpy as np
from white_glint import GlintConfig

class Config(ct.Structure):
    _fields_=[('threshold',ct.c_int),('minimum_peak',ct.c_int),('inner_fraction',ct.c_double),('minimum_area',ct.c_int),('maximum_area_fraction',ct.c_double),('close_kernel',ct.c_int),('competing_ratio',ct.c_double),('competing_distance',ct.c_double)]
class Candidate(ct.Structure):
    _fields_=[('x',ct.c_double),('y',ct.c_double),('area',ct.c_int),('peak',ct.c_int)]+[(n,ct.c_double) for n in ['mass','ceiling_fraction','axis_ratio','radius']]+[(n,ct.c_int) for n in ['x0','y0','x1','y1']]
class Result(ct.Structure):
    _fields_=[('code',ct.c_int),('peak',ct.c_int),('count',ct.c_int),('milliseconds',ct.c_double),('candidates',ct.POINTER(Candidate))]

class NativeWhiteGlint:
    def __init__(self,library,dll_dirs=(),address_arguments=True):
        self._dirs=[os.add_dll_directory(str(Path(p).resolve())) for p in dll_dirs] if os.name=='nt' else [];self.lib=ct.CDLL(str(Path(library).resolve()));self.lock=threading.Lock();self.context=None
        for name,size in [('config',ct.sizeof(Config)),('candidate',ct.sizeof(Candidate)),('result',ct.sizeof(Result))]:
            f=getattr(self.lib,'aim_glint_'+name+'_size');f.restype=ct.c_int
            if f()!=size:raise RuntimeError('Glint ABI structure mismatch')
        self.lib.aim_glint_abi.restype=ct.c_int
        if self.lib.aim_glint_abi()!=1:raise RuntimeError('Glint ABI mismatch')
        self.lib.aim_glint_create.restype=ct.c_void_p;self.lib.aim_glint_destroy.argtypes=[ct.c_void_p]
        self.address_arguments=address_arguments
        image_argument=ct.c_void_p if address_arguments else ct.POINTER(ct.c_uint8)
        box_argument=ct.c_void_p if address_arguments else ct.POINTER(ct.c_double)
        self.lib.aim_glint_run.argtypes=[ct.c_void_p,image_argument,ct.c_int,ct.c_int,ct.c_int64,ct.c_int64,box_argument,ct.POINTER(Config),ct.POINTER(Result)];self.lib.aim_glint_run.restype=ct.c_int
        self.lib.aim_glint_opencv.restype=ct.c_char_p;self.opencv_version=self.lib.aim_glint_opencv().decode();self.context=self.lib.aim_glint_create()
        if not self.context:raise RuntimeError('Cannot create glint context')
        self.last_native_ms=0.
    def __call__(self,image,coarse,config=GlintConfig()):
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError('8-bit BGR image required')
        empty=dict(center=None,candidates=[],measurement_valid=False,prediction_used=False)
        if coarse is None:return dict(empty,reason='no_current_associated_box')
        try:box=np.asarray(coarse.get('box'),dtype=np.float64)
        except (TypeError,ValueError):return dict(empty,reason='invalid_box')
        if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):return dict(empty,reason='invalid_box')
        box=np.ascontiguousarray(box)
        if image.strides[2]!=1 or image.strides[1]<3 or image.strides[0]<image.shape[1]*image.strides[1]:image=np.ascontiguousarray(image)
        cfg=Config(config.threshold,config.minimum_peak,config.inner_fraction,config.minimum_area,config.maximum_box_area_fraction,config.close_kernel,config.competing_ratio,config.competing_distance_px);result=Result()
        with self.lock:
            if not self.context:raise RuntimeError('Closed native glint context')
            # Locals keep both arrays alive throughout the synchronous call.
            # Integer-address marshalling avoids data_as/cast reference cycles.
            image_argument=image.ctypes.data if self.address_arguments else image.ctypes.data_as(ct.POINTER(ct.c_uint8))
            box_argument=box.ctypes.data if self.address_arguments else box.ctypes.data_as(ct.POINTER(ct.c_double))
            code=self.lib.aim_glint_run(self.context,image_argument,image.shape[1],image.shape[0],image.strides[0],image.strides[1],box_argument,ct.byref(cfg),ct.byref(result))
            if code<0:raise RuntimeError('Native glint call failed: '+str(code))
            if code not in range(1,8) or not 0<=result.count<=image.shape[0]*image.shape[1]:raise RuntimeError('Invalid native glint result')
            candidates=[]
            for i in range(result.count):
                c=result.candidates[i];candidates.append(dict(center=[c.x,c.y],area_px=c.area,mass=c.mass,peak=c.peak,near_encoded_ceiling_fraction=c.ceiling_fraction,axis_ratio=c.axis_ratio,radius_proxy_px=c.radius,box=[c.x0,c.y0,c.x1,c.y1]))
            self.last_native_ms=result.milliseconds
        reason={1:'current_white_glint',2:'no_current_associated_box',3:'invalid_box',4:'box_outside_image',5:'insufficient_achromatic_peak',6:'no_supported_white_component',7:'ambiguous_white_components'}[code]
        if code in (2,3,4):return dict(empty,reason=reason)
        if code in (5,6):return dict(empty,reason=reason,peak=result.peak)
        if code==7:return dict(empty,reason=reason,candidates=candidates,peak=result.peak)
        return dict(center=candidates[0]['center'],selected=candidates[0],candidates=candidates,reason=reason,peak=result.peak,measurement_valid=False,prediction_used=False)
    def close(self):
        with self.lock:
            if self.context:self.lib.aim_glint_destroy(self.context);self.context=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
