"""CAM2 NPU backend, instantiated inside its single dedicated owner process."""
from pathlib import Path
import hashlib
import os
import numpy as np


def create_backend(model,frontend_library,width=1920,height=260,origin_xy=(0,0)):
    return Cam2Yolo(model,frontend_library,width,height,origin_xy)


class Cam2Yolo:
    def __init__(self,model,frontend_library,width,height,origin_xy):
        import cv2
        from maix import image
        from maixcam2_yolo_raw import RawYOLO26
        from nv21_front_native import Nv21Front
        cv2.setNumThreads(1)
        self.cv2=cv2;self.width=width;self.height=height;self.origin=list(origin_xy)
        self.front=Nv21Front(frontend_library,width,height)
        self.detector=RawYOLO26(str(model),integer_boxes=False)
        self.sdk=image.cv2image(self.front.rgb,bgr=False,copy=False)
        self.rw=round(width*320/max(width,height));self.rh=round(height*320/max(width,height))
        self.px=(320-self.rw)//2;self.py=(320-self.rh)//2
        for _ in range(12):
            self.detector.net.forward_image(self.sdk,mean=[0.,0.,0.],scale=[1/255]*3,copy_result=True)
        self.info=dict(pid=os.getpid(),cpu_affinity=sorted(os.sched_getaffinity(0)),
                       model_mud_sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(),
                       frontend_sha256=hashlib.sha256(Path(frontend_library).read_bytes()).hexdigest(),
                       roi_size=[width,height],origin_xy=self.origin,single_npu_owner=True)

    def __call__(self,raw,frame,pts):
        from yolo26_head_decode import decode_heads
        self.front.prepare(raw)
        outputs=self.detector.net.forward_image(self.sdk,mean=[0.,0.,0.],scale=[1/255]*3,copy_result=True)
        objects=decode_heads([self.detector.head(outputs,s) for s in (8,16,32)],conf_th=.2)
        values=np.array([[o.x,o.y,o.w,o.h,o.score] for o in objects],float).reshape(-1,5)
        ids=np.asarray(self.cv2.dnn.NMSBoxes(values[:,:4].tolist(),values[:,4].tolist(),.2,.7)).ravel() if len(values) else []
        candidates=[];sx,sy=self.rw/self.width,self.rh/self.height;ox,oy=self.origin
        for i in ids:
            x,y,w,h,score=values[int(i)]
            candidates.append(dict(box=[(x-self.px)/sx+ox,(y-self.py)/sy+oy,
                                        (x+w-self.px)/sx+ox,(y+h-self.py)/sy+oy],confidence=float(score)))
        return dict(frame=frame,pts=pts,candidates=candidates)

    def close(self):
        self.detector=None
