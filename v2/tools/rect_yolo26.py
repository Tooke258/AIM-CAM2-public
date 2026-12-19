"""Experimental fixed rectangular input. Does not change deployed 320 baseline."""
import math,time
import cv2
import numpy as np

STRIDES=(8,16,32)
OUTPUT_NAMES=[f'{kind}_s{s}' for s in STRIDES for kind in ('bbox','cls')]


def validate_hw(height,width):
    if any(type(v) is not int or v<32 or v%32 for v in (height,width)):
        raise ValueError('Input height and width must be positive stride-32 multiples')
    return height,width


class RectInput:
    def __init__(self,source_width,source_height,width,height):
        validate_hw(height,width)
        if min(source_width,source_height)<1:raise ValueError('Invalid source size')
        self.width,self.height=width,height;self.source_width,self.source_height=source_width,source_height
        scale=min(width/source_width,height/source_height)
        self.rw,self.rh=round(source_width*scale),round(source_height*scale)
        if min(self.rw,self.rh)<1:raise ValueError('Source collapses under resize')
        self.px,self.py=(width-self.rw)//2,(height-self.rh)//2
        self.small=np.empty((self.rh,self.rw,3),np.uint8)
        self.rgb=np.full((height,width,3),114,np.uint8)
        self.active=self.rgb[self.py:self.py+self.rh,self.px:self.px+self.rw]

    def prepare(self,bgr):
        if bgr.shape!=(self.source_height,self.source_width,3) or bgr.dtype!=np.uint8:raise ValueError('Source layout changed')
        cv2.resize(bgr,(self.rw,self.rh),dst=self.small)
        cv2.cvtColor(self.small,cv2.COLOR_BGR2RGB,dst=self.active)
        return self.rgb

    def restore(self,box,origin=(0,0)):
        x0,y0,x1,y1=box;sx,sy=self.rw/self.source_width,self.rh/self.source_height
        return [(x0-self.px)/sx+origin[0],(y0-self.py)/sy+origin[1],(x1-self.px)/sx+origin[0],(y1-self.py)/sy+origin[1]]


def decode(heads,height,width,threshold=.2,iou=.7):
    validate_hw(height,width)
    if not 0<threshold<1 or len(heads)!=3:raise ValueError('Invalid decode configuration')
    cutoff=math.log(threshold/(1-threshold));values=[]
    for stride,(b,c) in zip(STRIDES,heads):
        h,w=height//stride,width//stride
        if b.shape!=(h,w,4) or c.shape!=(h,w):raise ValueError('Unexpected rectangular head shape')
        ys,xs=np.nonzero(c>cutoff)
        if not len(xs):continue
        d=b[ys,xs];x=np.maximum(0.,(xs+.5-d[:,0])*stride);y=np.maximum(0.,(ys+.5-d[:,1])*stride)
        bw=np.minimum((d[:,0]+d[:,2])*stride,width-x);bh=np.minimum((d[:,1]+d[:,3])*stride,height-y)
        scores=1/(1+np.exp(-c[ys,xs]))
        for bx,by,ww,hh,score in zip(x,y,bw,bh,scores):
            if ww>0 and hh>0:values.append([float(bx),float(by),float(ww),float(hh),float(score)])
    ids=np.asarray(cv2.dnn.NMSBoxes([v[:4] for v in values],[v[4] for v in values],threshold,iou)).ravel() if values else []
    return [dict(box=[values[i][0],values[i][1],values[i][0]+values[i][2],values[i][1]+values[i][3]],confidence=values[i][4]) for i in ids]


class RectOrt:
    def __init__(self,model,width,height,threads=2):
        import onnxruntime as ort
        validate_hw(height,width);self.width,self.height=width,height
        options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0]
        if self.input.shape!=[1,3,height,width]:raise ValueError('Model input shape differs from experiment')
        for _ in range(12):self.session.run(OUTPUT_NAMES,{self.input.name:np.zeros((1,3,height,width),np.float32)})

    def forward(self,rgb):
        tensor=np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255.
        outputs=self.session.run(OUTPUT_NAMES,{self.input.name:tensor})
        if any(not np.isfinite(x).all() for x in outputs):raise ValueError('Non-finite model result')
        return [(b[0].transpose(1,2,0),c[0,0]) for b,c in zip(outputs[::2],outputs[1::2])]


class RectCam2:
    def __init__(self,model,width,height):
        from maix import nn,image,tensor
        validate_hw(height,width);self.width,self.height=width,height;self.image=image;self.tensor=tensor
        self.net=nn.NN(model=str(model),dual_buff=False)
        self.rgb=np.full((height,width,3),114,np.uint8);self.sdk=image.cv2image(self.rgb,bgr=False,copy=False)
        for _ in range(12):self.forward(self.rgb)

    def forward(self,rgb):
        begin=time.monotonic_ns()
        np.copyto(self.rgb,rgb)
        copied=time.monotonic_ns()
        outputs=self.net.forward_image(self.sdk,mean=[0.,0.,0.],scale=[1/255]*3,copy_result=True)
        forwarded=time.monotonic_ns()
        heads=[]
        for stride in STRIDES:
            b=self.tensor.tensor_to_numpy_float32(outputs[f'bbox_s{stride}'],copy=True)
            c=self.tensor.tensor_to_numpy_float32(outputs[f'cls_s{stride}'],copy=True)
            h,w=self.height//stride,self.width//stride
            if b.shape!=(1,h,w,4) or c.shape!=(1,h,w,1):raise ValueError('Compiled output shape mismatch')
            heads.append((b[0],c[0,:,:,0]))
        done=time.monotonic_ns()
        self.last_input_copy_ms=(copied-begin)/1e6
        self.last_npu_forward_ms=(forwarded-copied)/1e6
        self.last_head_copy_ms=(done-forwarded)/1e6
        return heads

    def close(self):self.net=None
