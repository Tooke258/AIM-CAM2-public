"""Export reviewed candidate one-to-many heads and training-only PTQ images."""
import argparse,json,hashlib,os,sys,random,tarfile,copy
from pathlib import Path
from types import MethodType
import cv2,numpy as np
from reusable_yolo_input import ReusableYoloInput

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['weights','dataset','output','onnx-dependency-dir']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expected-weights-sha256',required=True);a=p.parse_args()
    if sha(a.weights)!=a.expected_weights_sha256:raise ValueError('Candidate checkpoint changed')
    a.output.mkdir(parents=True,exist_ok=False);os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output/'settings')
    sys.path.append(str(a.onnx_dependency_dir));import onnx,torch
    from ultralytics import YOLO
    torch.set_num_threads(2);cv2.setNumThreads(1)
    records=json.loads((a.dataset/'provenance.json').read_text())['records'];rng=random.Random(1203)
    positive=[r for r in records if r['split']=='train' and r['boxes']>0];negative=[r for r in records if r['split']=='train' and r['boxes']==0]
    current=[r for r in positive if r['origin'].startswith('reviewed_')];historical=[r for r in positive if r not in current]
    chosen=rng.sample(current,16)+rng.sample(historical,16)+rng.sample(negative,32)
    model=YOLO(str(a.weights));net=model.model.cpu().float().eval();net.model[-1].end2end=False;net=net.fuse(verbose=False);det=net.model[-1]
    if list(model.names.values())!=['steel_ball'] or det.nc!=1 or det.reg_max!=1 or det.stride.int().tolist()!=[8,16,32]:raise ValueError('Unexpected checkpoint head')
    def raw_heads(self,feats):return tuple(t for i,f in enumerate(feats) for t in (self.cv2[i](f),self.cv3[i](f)))
    det.forward=MethodType(raw_heads,det)
    heads=[f'{kind}_s{s}' for s in [8,16,32] for kind in ['bbox','cls']]
    target=a.output/'export.onnx'
    torch.onnx.export(net,torch.zeros(1,3,320,320),str(target),opset_version=17,input_names=['images'],output_names=heads,dynamo=False)
    graph=onnx.shape_inference.infer_shapes(onnx.load(target));onnx.checker.check_model(graph);onnx.save(graph,target)
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*graph.graph.input,*graph.graph.output]}
    if shapes!={'images':[1,3,320,320],**{name:[1,4 if i%2==0 else 1,320//s,320//s] for i,(name,s) in enumerate(zip(heads,[8,8,16,16,32,32]))}}:raise ValueError('Unexpected ONNX contract')
    cal=a.output/'datasets';cal.mkdir();metadata=[];tensors=[]
    with tarfile.open(cal/'train.tar','w') as tar:
        for index,r in enumerate(chosen):
            path=a.dataset/'images/train'/(r['id']+Path(r['image']).suffix);label=a.dataset/'labels/train'/(r['id']+'.txt')
            if sha(path)!=r['image_sha256'] or sha(label)!=r['label_sha256']:raise ValueError('Calibration source changed')
            image=cv2.imread(str(path));h,w=image.shape[:2];cw,ch=min(w,1450),min(h,160)
            if r['boxes']:
                fields=list(map(float,label.read_text().splitlines()[0].split()));cx,cy=fields[1]*w,fields[2]*h
            else:cx,cy=w/2,h/2
            x=max(0,min(w-cw,round(cx-cw/2)));y=max(0,min(h-ch,round(cy-ch/2)))
            crop=image[y:y+ch,x:x+cw];rgb=ReusableYoloInput(cw,ch).prepare(crop)
            filename=cal/f'cal-{index:03d}.png';cv2.imwrite(str(filename),rgb[:,:,::-1]);tar.add(filename,arcname=filename.name)
            metadata.append(dict(id=r['id'],split=r['split'],source_group=r['source_group'],source_sha256=r['image_sha256'],crop_xywh=[x,y,cw,ch],png_sha256=sha(filename),boxes_in_original=r['boxes']))
            if index in [0,8,16,32,48]:tensors.append(np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255.)
            filename.unlink()
    dnn=cv2.dnn.readNetFromONNX(str(target));errors=[]
    with torch.inference_mode():
        for tensor in tensors:
            expected=net(torch.from_numpy(tensor));dnn.setInput(tensor);actual=dnn.forward(heads)
            for x,y in zip(actual,expected):
                np.testing.assert_allclose(x,y.numpy(),rtol=.002,atol=.0003);errors.append(float(np.max(np.abs(x-y.numpy()))))
    cfg=dict(model_type='ONNX',npu_mode='NPU2',quant=dict(input_configs=[dict(tensor_name='images',calibration_dataset='datasets/train.tar',calibration_size=64,calibration_mean=[0,0,0],calibration_std=[255,255,255])],calibration_method='MinMax',precision_analysis=True),
        input_processors=[dict(tensor_name='images',tensor_format='RGB',tensor_layout='NCHW',src_format='RGB',src_dtype='U8',src_layout='NHWC',csc_mode='NoCSC')],
        output_processors=[dict(tensor_name=name,dst_perm=[0,2,3,1]) for name in heads],compiler=dict(check=3,check_mode='CheckOutput',check_cosine_simularity=.9))
    (a.output/'config').mkdir();(a.output/'config/steel_ball.npu.json').write_text(json.dumps(cfg,indent=2)+'\n')
    status=dict(weights_sha256=sha(a.weights),onnx_sha256=sha(target),head='one2many',shape=shapes,fp32_inputs_checked=len(tensors),max_absolute_logit_delta=max(errors),
        calibration_images=64,calibration_train_only=True,calibration_sources=metadata,calibration_tar_sha256=sha(cal/'train.tar'),target='AX620E NPU2',frozen_433_used=False)
    (a.output/'export-status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps({k:v for k,v in status.items() if k!='calibration_sources'}),flush=True)

if __name__=='__main__':main()
