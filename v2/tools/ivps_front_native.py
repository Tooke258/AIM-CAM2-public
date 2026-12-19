"""Single-owner AX IVPS channel reader. Initialize/close Camera outside this owner."""
import ctypes as ct
from pathlib import Path
import numpy as np


class IvpsFront:
    def __init__(self, library, group=0, channel=0):
        self.lib=ct.CDLL(str(Path(library).resolve()))
        self.lib.aim_ivps_front_abi.restype=ct.c_int
        if self.lib.aim_ivps_front_abi()!=1:
            raise RuntimeError('IVPS frontend ABI mismatch')
        self.lib.aim_ivps_open.argtypes=[ct.c_int,ct.c_int]
        self.lib.aim_ivps_open.restype=ct.c_void_p
        self.lib.aim_ivps_close.argtypes=[ct.c_void_p]
        self.lib.aim_ivps_close.restype=None
        self.lib.aim_ivps_read.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint64,ct.c_void_p,ct.c_uint64,ct.c_void_p,ct.c_uint64,ct.c_int,ct.c_int]
        self.lib.aim_ivps_read.restype=ct.c_int
        self.lib.aim_ivps_prepare.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint64,ct.c_void_p,ct.c_uint64]
        self.lib.aim_ivps_prepare.restype=ct.c_int
        self.context=self.lib.aim_ivps_open(group,channel)
        if not self.context:
            raise RuntimeError('IVPS context initialization failed; Camera must be open')
        self.meta=np.zeros(10,np.uint64)
        self.rgb=np.full((320,320,3),114,np.uint8)

    def read(self, destination, hardware=False, timeout_ms=500):
        if not self.context:
            raise RuntimeError('IVPS context closed')
        if destination.dtype!=np.uint8 or destination.shape!=(390,1300) or not destination.flags.c_contiguous or not destination.flags.writeable:
            raise ValueError('Owned writable 1300x260 NV21 slot required')
        result=self.lib.aim_ivps_read(self.context,destination.ctypes.data,destination.nbytes,self.rgb.ctypes.data,self.rgb.nbytes,self.meta.ctypes.data,self.meta.size,timeout_ms,int(hardware))
        if result:
            raise RuntimeError(f'IVPS read failed: {result} / 0x{result & 0xffffffff:08x}; metadata={self.meta.tolist()}')
        return dict(zip(('sequence','driver_pts','acquire_ns','roi_copy_ns','hardware_ns','tile_copy_ns','release_ns','acquired_ns','map_invalidate_ns','source_mapping_count'),map(int,self.meta)))

    def close(self):
        if self.context:
            self.lib.aim_ivps_close(self.context)
            self.context=None

    def prepare(self, roi):
        if not self.context:
            raise RuntimeError('IVPS context closed')
        if roi.dtype!=np.uint8 or roi.shape!=(390,1300) or not roi.flags.c_contiguous:
            raise ValueError('Packed 1300x260 NV21 required')
        result=self.lib.aim_ivps_prepare(self.context,roi.ctypes.data,roi.nbytes,self.rgb.ctypes.data,self.rgb.nbytes)
        if result:
            raise RuntimeError(f'IVPS prepare failed: 0x{result & 0xffffffff:08x}')
        return self.rgb

    def validate_hardware(self):
        """Reject stale/no-op hardware results before any live publication."""
        source=np.empty((390,1300),np.uint8)
        checks=[]
        for y,u,v,expected in ((16,128,128,(0,0,0)),(80,128,128,(75,75,75)),
                               (200,128,128,(214,214,214)),(16,128,128,(0,0,0)),
                               (100,60,200,(213,66,0))):
            source[:260]=y;source[260:,::2]=v;source[260:,1::2]=u
            tile=self.prepare(source)
            error=int(np.abs(tile[128:192].astype(np.int16)-expected).max())
            if error>1 or not np.all(tile[:128]==114) or not np.all(tile[192:]==114):
                raise RuntimeError(f'IVPS input-liveness/color preflight failed: YUV={(y,u,v)}, maximum RGB error={error}')
            checks.append(dict(yuv=[y,u,v],maximum_rgb_error=error))
        return dict(passed=True,checks=checks)

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
