"""Existing one-to-many ONNX on PC CPU. Not an AX/NPU numerical equivalent."""
import hashlib
import os
from pathlib import Path
import time

import cv2
import numpy as np

from reusable_yolo_input import ReusableYoloInput
from yolo26_head_decode import decode_heads


class PcYolo26:
    def __init__(self, model, width=1920, height=260, threads=2, origin_xy=(0, 0)):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, 320, 320]:
            raise ValueError('Expected one 320x320 NCHW ONNX input')
        self.input_name = inputs[0].name
        self.output_names = [n for s in (8, 16, 32) for n in ('bbox_s%d' % s, 'cls_s%d' % s)]
        if set(self.output_names) != {o.name for o in self.session.get_outputs()}:
            raise ValueError('Expected six one-to-many split outputs')
        self.width, self.height, self.origin = width, height, list(origin_xy)
        self.preparer = ReusableYoloInput(width, height)
        self.info = dict(backend='PC ONNX Runtime / CPU', pid=os.getpid(), threads=threads,
                         model_sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(),
                         onnxruntime_version=ort.__version__, roi_size=[width, height],
                         origin_xy=self.origin, cam2_npu_equivalent_verified=False)
        zeros = np.zeros((1, 3, 320, 320), np.float32)
        for _ in range(3):
            self.session.run(self.output_names, {self.input_name: zeros})

    def __call__(self, raw, frame, pts):
        if raw.dtype != np.uint8 or raw.shape != (self.height*3//2, self.width):
            raise ValueError('PC model input differs from NV21 ROI')
        started = time.perf_counter_ns()
        bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
        rgb = self.preparer.prepare(bgr)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)/255.
        prepared = time.perf_counter_ns()
        values = self.session.run(self.output_names, {self.input_name: tensor})
        if any(not np.isfinite(value).all() for value in values):
            raise ValueError('PC model returned non-finite outputs')
        inferred = time.perf_counter_ns()
        heads = [(b[0].transpose(1, 2, 0), c[0, 0]) for b, c in zip(values[::2], values[1::2])]
        objects = decode_heads(heads, conf_th=.2)
        array = np.array([[o.x, o.y, o.w, o.h, o.score] for o in objects], np.float64).reshape(-1, 5)
        ids = np.asarray(cv2.dnn.NMSBoxes(array[:, :4].tolist(), array[:, 4].tolist(), .2, .7)).ravel() if len(array) else []
        rw, rh = self.preparer.rw, self.preparer.rh
        px, py = (320-rw)//2, (320-rh)//2
        sx, sy = rw/self.width, rh/self.height
        ox, oy = self.origin
        candidates = []
        for index in ids:
            x, y, w, h, score = array[int(index)]
            box = [(x-px)/sx+ox, (y-py)/sy+oy, (x+w-px)/sx+ox, (y+h-py)/sy+oy]
            candidates.append(dict(box=box, confidence=float(score)))
        return dict(frame=frame, pts=pts, objects=array.tolist(), candidates=candidates,
                    prepare_ms=(prepared-started)/1e6, inference_ms=(inferred-prepared)/1e6,
                    model_pipeline_ms=(time.perf_counter_ns()-started)/1e6)

    def close(self):
        self.session = None


def create_pc_backend(**kwargs):
    cv2.setNumThreads(1)
    return PcYolo26(**kwargs)
