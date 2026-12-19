"""Native local conversion; baseline resize fast path and explicit generic ROI path."""
import ctypes as ct
from pathlib import Path
import math
import time
import numpy as np
from white_glint import GlintConfig
from reusable_yolo_input import ReusableYoloInput
import cv2


class Nv21Front:
    def __init__(self, library, width=1300, height=260):
        self.width,self.height=width,height
        if min(width,height)<2 or width%2 or height%2:raise ValueError('Even positive NV21 dimensions required')
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.aim_nv21_front_abi.restype = ct.c_int
        if self.lib.aim_nv21_front_abi() != 1:
            raise RuntimeError('NV21 frontend ABI mismatch')
        base = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int64]
        self.lib.aim_nv21_tile.argtypes = base+[ct.c_void_p, ct.c_int64]
        self.lib.aim_nv21_tile.restype = ct.c_int
        self.lib.aim_nv21_bgr_crop.argtypes = base+[ct.c_int]*4+[ct.c_void_p, ct.c_int64]
        self.lib.aim_nv21_bgr_crop.restype = ct.c_int
        self.has_white_crop=hasattr(self.lib,'aim_nv21_white_crop')
        if self.has_white_crop:
            self.lib.aim_nv21_white_crop.argtypes=base+[ct.c_int]*4+[ct.c_void_p,ct.c_int64]
            self.lib.aim_nv21_white_crop.restype=ct.c_int
        self.rgb = np.full((320, 320, 3), 114, np.uint8)
        wide=(width,height)==(1920,260) and hasattr(self.lib,'aim_nv21_tile_wide')
        self.tile=self.lib.aim_nv21_tile_wide if wide else self.lib.aim_nv21_tile
        if wide:
            self.tile.argtypes=base+[ct.c_void_p, ct.c_int64]
            self.tile.restype=ct.c_int
        self.reference=None if (width,height)==(1300,260) or wide else ReusableYoloInput(width,height)
        self.bgr=np.empty((height,width,3),np.uint8) if self.reference else None
        if self.reference:self.rgb=self.reference.rgb
        self.backend='native_1920x260' if wide else ('native_1300x260' if self.reference is None else 'opencv_variable_roi')

    @staticmethod
    def check(raw):
        if raw.dtype!=np.uint8 or raw.ndim!=2 or min(raw.shape)<2 or raw.shape[0]%3 or raw.shape[1]%2 or not raw.flags.c_contiguous:
            raise ValueError('Owned packed even NV21 slot required')
        return raw.shape[1],raw.shape[0]*2//3

    def prepare(self, raw):
        self.check(raw)
        if raw.shape!=(self.height*3//2,self.width):raise ValueError('NV21 input differs from configured ROI')
        if self.reference:
            cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21,dst=self.bgr)
            return self.reference.prepare(self.bgr)
        if self.tile(raw.ctypes.data, self.width, self.height, raw.strides[0], self.rgb.ctypes.data, self.rgb.strides[0]) != 0:
            raise RuntimeError('Native NV21 tile failed')
        return self.rgb

    def crop(self, raw, x0, y0, width, height):
        source_width,source_height=self.check(raw)
        if min(x0, y0) < 0 or min(width, height) < 1 or x0+width > source_width or y0+height > source_height:
            raise ValueError('BGR crop outside owned NV21 slot')
        result = np.empty((height, width, 3), np.uint8)
        if self.lib.aim_nv21_bgr_crop(raw.ctypes.data, source_width, source_height, raw.strides[0], x0, y0, width, height, result.ctypes.data, result.strides[0]) != 0:
            raise RuntimeError('Native local BGR conversion failed')
        return result

    def white_crop(self,raw,x0,y0,width,height):
        if not self.has_white_crop:raise RuntimeError('Native library lacks white-crop operation; rebuild it')
        source_width,source_height=self.check(raw)
        if min(x0,y0)<0 or min(width,height)<1 or x0+width>source_width or y0+height>source_height:
            raise ValueError('White crop outside owned NV21 slot')
        result=np.empty((height,width),np.uint8)
        if self.lib.aim_nv21_white_crop(raw.ctypes.data,source_width,source_height,raw.strides[0],x0,y0,width,height,result.ctypes.data,result.strides[0])!=0:
            raise RuntimeError('Native local white conversion failed')
        return result


class Nv21Glint:
    def __init__(self, frontend, native_detector):
        self.frontend, self.native = frontend, native_detector
        self.last_native_ms = self.last_conversion_ms = 0.
        self.empty = np.zeros((1, 1, 3), np.uint8)

    def __call__(self, raw, coarse, config=GlintConfig()):
        source_width,source_height=self.frontend.check(raw)
        self.last_native_ms = self.last_conversion_ms = 0.
        if coarse is None:
            return self.native(self.empty, None, config)
        try:
            box = np.asarray(coarse.get('box'), np.float64)
        except (TypeError, ValueError):
            return self.native(self.empty, coarse, config)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            return self.native(self.empty, coarse, config)
        cx, cy = (box[:2]+box[2:])/2
        if not (0 <= cx < source_width and 0 <= cy < source_height):
            return dict(center=None, candidates=[], measurement_valid=False, prediction_used=False, reason='box_outside_image')
        x0, y0 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
        x1, y1 = min(source_width, math.ceil(box[2])), min(source_height, math.ceil(box[3]))
        begin = time.perf_counter_ns()
        image = self.frontend.crop(raw, x0, y0, x1-x0, y1-y0)
        self.last_conversion_ms = (time.perf_counter_ns()-begin)/1e6
        result = self.native(image, dict(box=(box-[x0, y0, x0, y0]).tolist()), config)
        self.last_native_ms = self.native.last_native_ms
        for candidate in result['candidates']:
            candidate['center'] = [candidate['center'][0]+x0, candidate['center'][1]+y0]
            candidate['box'] = [candidate['box'][0]+x0, candidate['box'][1]+y0, candidate['box'][2]+x0, candidate['box'][3]+y0]
        if result['center'] is not None:
            result['center'] = result['selected']['center']
        return result
