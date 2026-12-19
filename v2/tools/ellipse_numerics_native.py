"""Explicit optional native numerical loops; OpenCV operations stay unchanged."""
import ctypes as ct
from pathlib import Path
import cv2
import numpy as np


class NativeEllipseNumerics:
    def __init__(self,library):
        self.lib=ct.CDLL(str(Path(library).resolve()));self.library=str(Path(library).resolve())
        self.lib.aim_ellipse_numerics_abi.restype=ct.c_int
        if self.lib.aim_ellipse_numerics_abi()!=1:raise RuntimeError('Ellipse numerics ABI mismatch')
        self.dp=ct.POINTER(ct.c_double);self.fp=ct.POINTER(ct.c_float);self.ip=ct.POINTER(ct.c_int32)
        self.lib.aim_ellipse_maps.argtypes=[self.dp,self.fp,self.fp,self.dp,self.fp,self.fp];self.lib.aim_ellipse_maps.restype=ct.c_int
        self.lib.aim_ellipse_select.argtypes=[self.dp,self.fp,self.fp,self.dp,self.ip];self.lib.aim_ellipse_select.restype=ct.c_int
        self.lib.aim_ellipse_residual.argtypes=[self.dp,ct.c_int,self.dp,self.dp];self.lib.aim_ellipse_residual.restype=ct.c_int

    def residual(self,points,state):
        points=np.ascontiguousarray(points,dtype=np.float64);state=np.ascontiguousarray(state,dtype=np.float64)
        if points.ndim!=2 or points.shape[1]!=2 or state.shape!=(5,) or not np.isfinite(points).all():raise ValueError('Invalid residual buffers')
        out=np.empty(len(points),np.float64)
        code=self.lib.aim_ellipse_residual(points.ctypes.data_as(self.dp),len(points),state.ctypes.data_as(self.dp),out.ctypes.data_as(self.dp))
        if code:raise ValueError('Native ellipse residual input rejected')
        return out

    def ridge(self,gx,gy,state,ctheta,stheta):
        state=np.ascontiguousarray(state,dtype=np.float64);ctheta=np.ascontiguousarray(ctheta,dtype=np.float32);stheta=np.ascontiguousarray(stheta,dtype=np.float32)
        if state.shape!=(5,) or ctheta.shape!=(128,) or stheta.shape!=(128,):raise ValueError('Invalid ellipse map buffers')
        boundary=np.empty((4,128),np.float64);mx=np.empty((128,21),np.float32);my=np.empty_like(mx)
        code=self.lib.aim_ellipse_maps(state.ctypes.data_as(self.dp),ctheta.ctypes.data_as(self.fp),stheta.ctypes.data_as(self.fp),boundary.ctypes.data_as(self.dp),mx.ctypes.data_as(self.fp),my.ctypes.data_as(self.fp))
        if code:raise ValueError('Native ellipse map input rejected')
        a=cv2.remap(gx,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        b=cv2.remap(gy,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        points=np.empty((128,2),np.float64);ids=np.empty(128,np.int32)
        count=self.lib.aim_ellipse_select(boundary.ctypes.data_as(self.dp),a.ctypes.data_as(self.fp),b.ctypes.data_as(self.fp),points.ctypes.data_as(self.dp),ids.ctypes.data_as(self.ip))
        if not 0<=count<=128:raise RuntimeError('Native ellipse ridge failed')
        return points[:count],ids[:count]
