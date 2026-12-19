"""Owner-retaining contiguous NV21 view for the verified Maix Image layout."""
import ctypes as ct
import numpy as np


class BorrowedNv21:
    def __init__(self, owner, image2cv):
        self.owner = owner
        width, height = owner.width(), owner.height()
        size = width*height*3//2
        if min(width, height) < 2 or width % 2 or height % 2 or owner.data_size() != size:
            raise ValueError('Image allocation is not tightly packed NV21')
        self.y = image2cv(owner, ensure_bgr=False, copy=False)
        if self.y.dtype != np.uint8 or self.y.shape != (height, width, 1) or not self.y.flags.c_contiguous:
            raise ValueError('SDK view differs from verified contiguous NV21 Y layout')
        # image2cv(copy=False) borrows Image storage. The Image owns size bytes;
        # keep it and the Y view alive while spanning the contiguous VU plane.
        self.span = (ct.c_uint8*size).from_address(self.y.ctypes.data)
        self.raw = np.ctypeslib.as_array(self.span).reshape(height*3//2, width)
