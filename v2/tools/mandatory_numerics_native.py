"""Explicit optional CPU hot loops; no changes to OpenCV or final curve fits."""
import ctypes as ct
from pathlib import Path
import numpy as np
from trough_width_reference import local_trough_width


class NativeMandatoryNumerics:
    def __init__(self,library):
        self.library=str(Path(library).resolve());self.lib=ct.CDLL(self.library)
        self.lib.aim_mandatory_abi.restype=ct.c_int
        if self.lib.aim_mandatory_abi()!=1:raise RuntimeError('Mandatory numerics ABI mismatch')
        self.dp=ct.POINTER(ct.c_double);self.bp=ct.POINTER(ct.c_uint8);self.ip=ct.POINTER(ct.c_int32)
        self.lib.aim_strip_columns.argtypes=[self.bp,ct.c_int,ct.c_int,ct.c_int64,ct.c_int,ct.c_int,self.dp]
        self.lib.aim_strip_columns.restype=ct.c_int
        self.lib.aim_edge_proposals.argtypes=[self.dp,self.dp,ct.c_int,self.ip,ct.c_int,ct.c_double,self.bp,self.bp,self.bp]
        self.lib.aim_edge_proposals.restype=ct.c_int
        self.lib.aim_local_width.argtypes=[self.dp,self.dp,self.dp,ct.c_int,ct.c_int,ct.c_double,ct.c_double,self.dp]
        self.lib.aim_local_width.restype=ct.c_int

    def columns(self,mask,x,y):
        if mask.ndim!=2 or mask.dtype!=np.uint8:raise ValueError('Expected uint8 mask')
        mask=np.ascontiguousarray(mask);h,w=mask.shape
        out=np.empty(((w+7)//8,3),np.float64)
        count=self.lib.aim_strip_columns(mask.ctypes.data_as(self.bp),h,w,mask.strides[0],int(x),int(y),out.ctypes.data_as(self.dp))
        if not 0<=count<=len(out):raise RuntimeError('Native column scan failed')
        return out[:count,:2],out[:count,::2]

    def proposals(self,points,u,indices,span):
        points=np.ascontiguousarray(points,np.float64);u=np.ascontiguousarray(u,np.float64);indices=np.ascontiguousarray(indices,np.int32)
        if points.ndim!=2 or points.shape[1]!=2 or u.shape!=(len(points),) or indices.ndim!=2 or indices.shape[1]!=3:raise ValueError('Invalid proposal arrays')
        trials=len(indices);valid=np.empty(trials,np.uint8);uncertain=np.empty_like(valid);masks=np.empty((trials,len(points)),np.uint8)
        code=self.lib.aim_edge_proposals(points.ctypes.data_as(self.dp),u.ctypes.data_as(self.dp),len(points),indices.ctypes.data_as(self.ip),trials,span,valid.ctypes.data_as(self.bp),uncertain.ctypes.data_as(self.bp),masks.ctypes.data_as(self.bp))
        if code:raise ValueError('Native proposal input rejected')
        return valid.astype(bool),uncertain.astype(bool),masks.astype(bool)

    def prepare_width(self,frame):
        if not frame.get('valid'):return lambda center:None
        curves=np.asarray([np.pad(np.asarray(frame[k]['coefficients'],float),(3-len(frame[k]['coefficients']),0)) for k in ['top','bottom']],np.float64)
        bounds=np.ascontiguousarray(frame['x_coverage'],np.float64);intervals=np.ascontiguousarray(frame.get('x_support_intervals',[]),np.float64).reshape(-1,2)
        if curves.shape!=(2,3) or bounds.shape!=(2,) or not np.isfinite(curves).all() or not np.isfinite(bounds).all() or not np.isfinite(intervals).all():raise ValueError('Invalid width reference')
        # Bind arrays/pointers once per frame, instead of rebuilding for each seed.
        cp=curves.ctypes.data_as(self.dp);bp=bounds.ctypes.data_as(self.dp);ip=intervals.ctypes.data_as(self.dp)
        restricted=int('x_support_intervals' in frame);result=ct.c_double()
        def width(center):
            x,y=map(float,center)
            code=self.lib.aim_local_width(cp,bp,ip,len(intervals),restricted,x,y,ct.byref(result))
            if code==2:return local_trough_width(frame,center)
            if code==1:return None
            if code:raise RuntimeError('Native width failed')
            return result.value
        return width
