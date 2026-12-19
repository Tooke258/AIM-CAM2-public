"""Owned reusable RGB letterbox; SDK borrower must finish before next prepare."""
import cv2
import numpy as np


class ReusableYoloInput:
    def __init__(self, width, height, size=320):
        if min(width, height, size) < 1:
            raise ValueError('Positive dimensions required')
        self.shape = (height, width, 3)
        scale = size/max(width, height)
        self.rw, self.rh = round(width*scale), round(height*scale)
        if min(self.rw, self.rh) < 1:
            raise ValueError('Letterbox side rounded to zero')
        px, py = (size-self.rw)//2, (size-self.rh)//2
        self.small = np.empty((self.rh, self.rw, 3), np.uint8)
        self.rgb = np.full((size, size, 3), 114, np.uint8)
        self.active = self.rgb[py:py+self.rh, px:px+self.rw]

    def prepare(self, frame):
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError('BGR frame shape/type differs from configured input')
        cv2.resize(frame, (self.rw, self.rh), dst=self.small)
        # Color conversion only touches useful pixels. Neutral padding is static.
        cv2.cvtColor(self.small, cv2.COLOR_BGR2RGB, dst=self.active)
        return self.rgb


def copy_owned_heads(outputs, destinations, converter):
    """Borrow SDK tensor views only while copying into an owned shared slot.

    outputs must remain alive and no new inference may start during this call.
    No borrowed SDK pointer is published to the downstream process.
    """
    if len(destinations) != 3:
        raise ValueError('Three destination head pairs required')
    for stride, (destination_b, destination_c) in zip((8, 16, 32), destinations):
        side = 320//stride
        for name, destination, shape in [
            ('bbox_s'+str(stride), destination_b, (1, side, side, 4)),
            ('cls_s'+str(stride), destination_c, (1, side, side, 1))]:
            source = converter(outputs[name], copy=False)
            if source.shape != shape or source.dtype != np.float32:
                raise ValueError('Unexpected SDK tensor shape/type: '+name)
            np.copyto(destination, source.reshape(destination.shape), casting='no')
