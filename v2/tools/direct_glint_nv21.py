"""Owned NV21 input, convert only the current rectangular search to BGR."""
import time
from direct_white_glint import detect_direct_glint,detect_white_plane


class Nv21DirectGlint:
    def __init__(self, frontend,white_native=False,component_detector=None):
        self.frontend = frontend
        self.white_native=white_native
        if component_detector is not None and not white_native:
            raise ValueError('Native components require white-plane mode')
        self.component_detector=component_detector or detect_white_plane
        if white_native and not getattr(frontend,'has_white_crop',False):
            raise RuntimeError('Explicit white-native mode requires updated native library')
        self.last_conversion_ms = 0.

    def __call__(self, raw, rect, config):
        x0,y0,x1,y1 = rect
        begin=time.perf_counter_ns()
        patch=(self.frontend.white_crop if self.white_native else self.frontend.crop)(raw,x0,y0,x1-x0,y1-y0)
        self.last_conversion_ms=(time.perf_counter_ns()-begin)/1e6
        result=(self.component_detector if self.white_native else detect_direct_glint)(patch,config=config)
        for candidate in result['candidates']:
            candidate['center']=[candidate['center'][0]+x0,candidate['center'][1]+y0]
            candidate['box']=[candidate['box'][0]+x0,candidate['box'][1]+y0,candidate['box'][2]+x0,candidate['box'][3]+y0]
        if result['center'] is not None:
            result['center']=result['selected']['center']
        return result
