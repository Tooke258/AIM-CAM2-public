"""Even-aligned NV21 crop, converted directly into an owned shared BGR slot."""
import cv2
import numpy as np


class Nv21RoiWriter:
    def __init__(self, source_size, roi):
        self.width, self.height = map(int, source_size)
        self.x, self.y, self.w, self.h = map(int, roi)
        if any(v % 2 for v in [self.width, self.height, self.x, self.y, self.w, self.h]):
            raise ValueError('NV21 geometry must be even aligned')
        if min(self.width, self.height, self.w, self.h) < 2 or min(self.x, self.y) < 0 or self.x+self.w > self.width or self.y+self.h > self.height:
            raise ValueError('ROI outside source')
        self.band = np.empty((self.h*3//2, self.w), np.uint8)

    def extract(self, raw, destination=None):
        if raw.dtype != np.uint8 or raw.shape != (self.height*3//2, self.width):
            raise ValueError('Packed NV21 mode changed')
        if destination is None:
            destination = self.band
        if destination.dtype != np.uint8 or destination.shape != self.band.shape or not destination.flags.c_contiguous or not destination.flags.writeable:
            raise ValueError('Owned writable packed NV21 slot required')
        destination[:self.h] = raw[self.y:self.y+self.h, self.x:self.x+self.w]
        destination[self.h:] = raw[self.height+self.y//2:self.height+(self.y+self.h)//2, self.x:self.x+self.w]
        return destination

    def write(self, raw, destination):
        if destination.dtype != np.uint8 or destination.shape != (self.h, self.w, 3) or not destination.flags.c_contiguous or not destination.flags.writeable:
            raise ValueError('Owned writable BGR slot required')
        self.extract(raw)
        cv2.cvtColor(self.band, cv2.COLOR_YUV2BGR_NV21, dst=destination)
