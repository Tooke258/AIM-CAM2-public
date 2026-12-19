"""CAM2 320x320 single-class YOLO11/26 NHWC decoders with floating-point boxes.

Uses three concatenated YOLO11 outputs or six split YOLO26 AX620E outputs.
Callers apply NMS for YOLO11 and YOLO26 one-to-many. Coordinates stay floating point.
"""
import math
from types import SimpleNamespace
import time

import numpy as np
from maix import image, nn, tensor


class RawYOLO26:
    def __init__(self, model, integer_boxes=False):
        self.net = nn.NN(model=model, dual_buff=False)
        self.integer_boxes = integer_boxes
        self.checked_shapes = False

    def input_width(self):
        return 320

    def input_height(self):
        return 320

    def input_format(self):
        return image.Format.FMT_RGB888

    def head(self, outputs, stride):
        b=tensor.tensor_to_numpy_float32(outputs[f'bbox_s{stride}'],copy=True)
        c=tensor.tensor_to_numpy_float32(outputs[f'cls_s{stride}'],copy=True)
        side=320//stride
        if not self.checked_shapes:
            assert b.shape==(1,side,side,4),b.shape
            assert c.shape==(1,side,side,1),c.shape
        return b.reshape(side,side,4),c.reshape(side,side)

    def distances(self, selected):
        return selected

    def detect(self, img, conf_th=.20, iou_th=.70):
        if (img.width(),img.height()) != (320,320):
            raise ValueError('Input must already be letterboxed to 320x320')
        if not 0 < conf_th < 1:
            raise ValueError('Confidence must be between zero and one')
        begin=time.monotonic_ns()
        outputs=self.net.forward_image(img,mean=[0.,0.,0.],scale=[1/255]*3,copy_result=True)
        self.last_forward_ms=(time.monotonic_ns()-begin)/1e6
        begin=time.monotonic_ns()
        objects=[]
        threshold=math.log(conf_th/(1-conf_th))
        for stride in (8,16,32):
            # Own array copies: temporary Tensor wrappers must not outlive borrowed buffers.
            b,c=self.head(outputs,stride)
            ys,xs=np.nonzero(c>threshold)
            if not len(xs):
                continue
            distances=self.distances(b[ys,xs])
            px=np.maximum(0.,(xs+.5-distances[:,0])*stride)
            py=np.maximum(0.,(ys+.5-distances[:,1])*stride)
            pw=np.minimum((distances[:,0]+distances[:,2])*stride,320-px)
            ph=np.minimum((distances[:,1]+distances[:,3])*stride,320-py)
            scores=1/(1+np.exp(-c[ys,xs]))
            for x,y,w,h,score in zip(px,py,pw,ph,scores):
                if w<=0 or h<=0:
                    continue
                values=map(int,(x,y,w,h)) if self.integer_boxes else map(float,(x,y,w,h))
                x,y,w,h=values
                objects.append(SimpleNamespace(x=x,y=y,w=w,h=h,class_id=0,score=float(score)))
        self.checked_shapes=True
        self.last_decode_ms=(time.monotonic_ns()-begin)/1e6
        return objects


class RawYOLO11(RawYOLO26):
    """Decode the baseline's 64 DFL logits + one class logit per grid cell."""
    def head(self, outputs, stride):
        values=tensor.tensor_to_numpy_float32(outputs[f'head_s{stride}'],copy=True)
        side=320//stride
        if not self.checked_shapes:
            assert values.shape==(1,side,side,65),values.shape
        values=values.reshape(side,side,65)
        return values[:,:,:64],values[:,:,64]

    def distances(self, selected):
        bins=selected.reshape(-1,4,16)
        probabilities=np.exp(bins-np.max(bins,axis=2,keepdims=True))
        probabilities/=np.sum(probabilities,axis=2,keepdims=True)
        return np.sum(probabilities*np.arange(16,dtype=np.float32),axis=2)
