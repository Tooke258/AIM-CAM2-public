"""CPU-only YOLO26 split-head decode, preserving RawYOLO26 float-box arithmetic."""
import math
from types import SimpleNamespace
import numpy as np


HEAD_FLOATS = 10500


def head_views(flat):
    """Borrow one owned/shared float32 head slot until its consumer releases it."""
    if flat.shape != (HEAD_FLOATS,) or flat.dtype != np.float32:
        raise ValueError('Expected one float32 YOLO26 head slot')
    offset = 0
    result = []
    for stride in (8, 16, 32):
        side = 320//stride
        count = side*side
        b = flat[offset:offset+4*count].reshape(side, side, 4)
        offset += 4*count
        c = flat[offset:offset+count].reshape(side, side)
        offset += count
        result.append((b, c))
    assert offset == HEAD_FLOATS
    return result


def decode_heads(heads, conf_th=.20, integer_boxes=False):
    if not 0 < conf_th < 1 or len(heads) != 3:
        raise ValueError('Invalid confidence/head count')
    threshold = math.log(conf_th/(1-conf_th))
    objects = []
    for stride, (b, c) in zip((8, 16, 32), heads):
        side = 320//stride
        if b.shape != (side, side, 4) or c.shape != (side, side):
            raise ValueError('Invalid split-head shape')
        ys, xs = np.nonzero(c > threshold)
        if not len(xs):
            continue
        distances = b[ys, xs]
        px = np.maximum(0., (xs+.5-distances[:, 0])*stride)
        py = np.maximum(0., (ys+.5-distances[:, 1])*stride)
        pw = np.minimum((distances[:, 0]+distances[:, 2])*stride, 320-px)
        ph = np.minimum((distances[:, 1]+distances[:, 3])*stride, 320-py)
        scores = 1/(1+np.exp(-c[ys, xs]))
        for x, y, w, h, score in zip(px, py, pw, ph, scores):
            if w <= 0 or h <= 0:
                continue
            values = map(int, (x, y, w, h)) if integer_boxes else map(float, (x, y, w, h))
            x, y, w, h = values
            objects.append(SimpleNamespace(x=x, y=y, w=w, h=h, class_id=0, score=float(score)))
    return objects
