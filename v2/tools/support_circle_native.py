"""ctypes wrapper for the portable native support-ring refiner."""
import ctypes as ct
from pathlib import Path
import time

import numpy as np


class Candidate(ct.Structure):
    _fields_=[(name,ct.c_double) for name in ('x','y','r','coverage','p95','condition','score')]+[('sectors',ct.c_int)]


class Result(ct.Structure):
    _fields_=[('code',ct.c_int),('count',ct.c_int),('milliseconds',ct.c_double),('spread',ct.c_double),('candidates',Candidate*8)]


class NativeSupportCircle:
    def __init__(self,library):
        self.lib=ct.CDLL(str(Path(library).resolve()))
        self.lib.aim_support_result_size.restype=ct.c_int
        self.lib.aim_support_version.restype=ct.c_int
        if self.lib.aim_support_version()!=1 or self.lib.aim_support_result_size()!=ct.sizeof(Result):
            raise RuntimeError('Native support-circle ABI mismatch')
        self.lib.aim_support_refine.argtypes=[ct.POINTER(ct.c_uint8),ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_double,ct.POINTER(Result)]
        self.lib.aim_support_refine.restype=ct.c_int
        self.lib.aim_support_track.argtypes=self.lib.aim_support_refine.argtypes[:-1]+[ct.c_double,ct.POINTER(Result)]
        self.lib.aim_support_track.restype=ct.c_int

    def __call__(self,gray,seed_xy,radius_range=(40,62),search_px=12.,angles=128,support_ring_radius=None):
        started=time.perf_counter()
        if gray.dtype!=np.uint8 or gray.ndim!=2 or angles!=128:
            raise ValueError('Native refiner requires uint8 grayscale and 128 angular samples')
        gray=np.ascontiguousarray(gray)
        result=Result()
        args=[gray.ctypes.data_as(ct.POINTER(ct.c_uint8)),gray.shape[1],gray.shape[0],gray.strides[0],float(seed_xy[0]),float(seed_xy[1]),int(radius_range[0]),int(radius_range[1]),float(search_px)]
        if support_ring_radius is None:
            code=self.lib.aim_support_refine(*args,ct.byref(result))
        else:
            code=self.lib.aim_support_track(*args,float(support_ring_radius),ct.byref(result))
        reasons={2:'CLIPPED',3:'NO HOUGH SUPPORT',4:'WEAK RIDGE GEOMETRY',5:'AMBIGUOUS CENTER',1:'CENTER PROPOSAL'}
        if code<0:
            raise RuntimeError('Native support-circle error '+str(code))
        if code in (2,3,4):
            return None,reasons[code]
        candidates=[dict(center=[c.x,c.y],support_ring_radius=c.r,coverage=c.coverage,sectors=c.sectors,
                         radial_residual_p95=c.p95,condition=c.condition,score=c.score)
                    for c in result.candidates[:result.count]]
        return dict(center=candidates[0]['center'] if code==1 else None,candidates=candidates,
                    competing_center_spread=result.spread,radius_status='unresolved',native_milliseconds=result.milliseconds,
                    milliseconds=(time.perf_counter()-started)*1000),reasons[code]
