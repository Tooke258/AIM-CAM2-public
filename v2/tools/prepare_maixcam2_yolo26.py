"""Export YOLO26 raw heads; one-to-many outputs require separate NMS downstream."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tarfile
from types import MethodType


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True,help='Prepared YOLO dataset (uses train tiles only)')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--head',choices=('one2one','one2many'),default='one2one')
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['YOLO_CONFIG_DIR']=str(out/'settings')
    import cv2
    import numpy as np
    import onnx
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    torch.set_num_threads(2)
    torch.manual_seed(258)
    side=320
    checkpoint=out/'steel_ball.pt'
    shutil.copyfile(a.weights,checkpoint)
    model=YOLO(str(checkpoint))
    if model.task!='detect' or list(model.names.values())!=['steel_ball']:
        p.error('Expected single-class steel_ball detection weights')
    net=model.model.cpu().eval()
    net.model[-1].end2end=a.head=='one2one'
    net=net.fuse(verbose=False)
    det=net.model[-1]
    if det.nc!=1 or det.reg_max!=1 or det.stride.int().tolist()!=[8,16,32]:
        p.error('Expected YOLO26 direct-regression single-class head, strides 8/16/32')

    def export_heads(self, feats):
        box_head,cls_head=((self.one2one_cv2,self.one2one_cv3) if a.head=='one2one'
                           else (self.cv2,self.cv3))
        return tuple(t for i,f in enumerate(feats)
                     for t in (box_head[i](f),cls_head[i](f)))

    # The newer Ultralytics exporter concatenates flattened outputs. Export
    # each raw spatial head explicitly in the order required by MaixPy.
    det.forward=MethodType(export_heads,det)
    raw=out/'export.onnx'
    heads=[f'{kind}_s{s}' for s in (8,16,32) for kind in ('bbox','cls')]
    torch.onnx.export(net,torch.zeros((1,3,side,side)),str(raw),opset_version=17,
                      input_names=['images'],output_names=heads,dynamo=False)
    shaped=onnx.shape_inference.infer_shapes(onnx.load(raw))
    shape={v.name:tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
           for v in (*shaped.graph.value_info,*shaped.graph.input,*shaped.graph.output)}
    input_name,=tuple(v.name for v in shaped.graph.input)
    assert shape[input_name]==(1,3,side,side)
    expected=[(1,c,side//stride,side//stride) for stride in (8,16,32) for c in (4,1)]
    assert [shape[name] for name in heads]==expected
    onnx.save(shaped,raw)
    onnx.checker.check_model(str(raw))

    folder=a.dataset/'images'/'train'
    pools=[[],[]]
    for file in sorted(folder.glob('*.png')):
        label=a.dataset/'labels'/'train'/file.with_suffix('.txt').name
        pools[bool(label.read_text().strip())].append(file)
    rng=random.Random(258)
    samples=[f for pool in pools for f in rng.sample(pool,32)]
    letterbox=LetterBox(new_shape=(side,side),auto=False)
    datasets=out/'datasets'
    datasets.mkdir(exist_ok=True)
    tensors=[]
    with tarfile.open(datasets/'train.tar','w') as tar:
        for i,file in enumerate(samples):
            image=cv2.imread(str(file))
            if image is None or image.shape!=(192,256,3):
                raise ValueError(f'Expected a 256x192 tile: {file}')
            padded=letterbox(image=image)
            name=datasets/(file.stem+'.png')
            if not cv2.imwrite(str(name),padded):
                raise OSError(f'Cannot write {name}')
            tar.add(name,arcname=name.name)
            if i in (0,1,32,33):
                tensors.append(np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None]).astype(np.float32)/255)
            name.unlink()

    cv2.setNumThreads(2)
    sess=cv2.dnn.readNetFromONNX(str(raw))
    # Compare against the untouched checkpoint's selected heads, before decoding.
    ref=YOLO(str(checkpoint)).model.eval()
    det=ref.model[-1]
    errors=[]
    with torch.inference_mode():
        for tensor in tensors:
            _,result=ref(torch.from_numpy(tensor))
            feats=result[a.head]['feats']
            sess.setInput(tensor)
            pred=sess.forward(heads)
            for i,got in enumerate(pred):
                assert got.shape==expected[i]
                branches=((det.one2one_cv2,det.one2one_cv3) if a.head=='one2one' else (det.cv2,det.cv3))
                branch=branches[i%2]
                expected_logits=branch[i//2](feats[i//2]).numpy()
                np.testing.assert_allclose(got,expected_logits,rtol=.002,atol=.0003)
                errors.append(float(np.max(np.abs(got-expected_logits))))
    config=dict(model_type='ONNX',npu_mode='NPU2',
        quant=dict(input_configs=[dict(tensor_name=input_name,calibration_dataset='datasets/train.tar',
            calibration_size=len(samples),calibration_mean=[0]*3,calibration_std=[255]*3)],
            calibration_method='MinMax',precision_analysis=True),
        input_processors=[dict(tensor_name=input_name,tensor_format='RGB',tensor_layout='NCHW',
                               src_format='RGB',src_dtype='U8',src_layout='NHWC',csc_mode='NoCSC')],
        output_processors=[dict(tensor_name=x,dst_perm=[0,2,3,1]) for x in heads],
        compiler=dict(check=3,check_mode='CheckOutput',check_cosine_simularity=.9))
    (out/'config').mkdir(exist_ok=True)
    for tag,mode in (('npu','NPU2'),('vnpu','NPU1')):
        config['npu_mode']=mode
        (out/'config'/f'steel_ball.{tag}.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'steel_ball.mud').write_text(
        '[basic]\ntype = axmodel\nmodel_npu = steel_ball_npu.axmodel\nmodel_vnpu = steel_ball_vnpu.axmodel\n\n'
        '[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\n'
        'input_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\n'
        'mean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
    status=dict(target='AX620E',head=a.head,requires_downstream_nms=a.head=='one2many',
        class_outputs='raw logits, no sigmoid',
        input={input_name:shape[input_name]},outputs=dict(zip(heads,expected)),
        calibration_count=len(samples),calibration_source='synthetic train tiles; smoke test only',
        fp32_inputs_checked=len(tensors),max_absolute_logit_delta=max(errors),opset=17,
        weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2))


if __name__=='__main__':
    main()
