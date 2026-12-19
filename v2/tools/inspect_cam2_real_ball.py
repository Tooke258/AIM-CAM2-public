"""PC smoke test of a manually associated real ball; no absolute accuracy claim."""
import argparse
import importlib.util
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--baseline-root',type=Path,required=True)
    p.add_argument('--yolo26',type=Path,required=True)
    p.add_argument('--roi',nargs=4,type=int,required=True,metavar=('X','Y','W','H'))
    p.add_argument('--circle-seed',nargs=3,type=float,required=True,metavar=('X','Y','R'))
    p.add_argument('--search-band',nargs=4,type=int,help='Optional manually configured whole-trough rectangle')
    a=p.parse_args()
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['YOLO_CONFIG_DIR']=str(a.capture/'settings')
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    files=sorted(a.capture.glob('frame_*.png'))
    frames=[cv2.imread(str(f)) for f in files]
    assert files and all(f is not None for f in frames)
    x,y,w,h=a.roi
    sx,sy,sr=a.circle_seed
    output=dict(qualification='Manually associated ROI and seed; short fixed-view sample, no independent center truth',
                roi=a.roi,circle_seed=a.circle_seed,search_band=a.search_band,models={},circle_frames=[])
    crops=[f[y:y+h,x:x+w].copy() for f in frames]
    for name,weights,nms in [('yolo11',a.baseline_root/'matte-roboflow/train/weights/best.pt',None),
                             ('yolo26_many',a.yolo26,None),('yolo26_one',a.yolo26,False)]:
        model=YOLO(str(weights))
        output['models'][name]={}
        big_x=max(0,min(frames[0].shape[1]-1024,round(sx)-512))
        big_y=max(0,min(frames[0].shape[0]-768,round(sy)-384))
        big=[f[big_y:big_y+768,big_x:big_x+1024].copy() for f in frames]
        settings=[('full320',frames,320,(0,0)),('full640',frames,640,(0,0)),
                                            ('manual_roi320',crops,320,(x,y)),
                                            ('large_roi320',big,320,(big_x,big_y))]
        if a.search_band:
            bx,by,bw,bh=a.search_band
            settings.append(('trough_roi320',[f[by:by+bh,bx:bx+bw].copy() for f in frames],320,(bx,by)))
        for setting,images,side,origin in settings:
            found=model.predict(images,imgsz=side,device='0',conf=.05,iou=.7,max_det=300,
                                rect=False,nms=nms,verbose=False)
            rows=[]
            for file,result in zip(files,found):
                candidates=[]
                for b,score in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                    b=b+[origin[0],origin[1],origin[0],origin[1]]
                    cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
                    diameter=(b[2]-b[0]+b[3]-b[1])/2
                    inside=bool(x<=cx<x+w and y<=cy<y+h)
                    plausible=bool(1.3*sr<=diameter<=2.8*sr)
                    candidates.append(dict(box=b.tolist(),confidence=float(score),
                        inside_manual_roi=inside,diameter_px=float(diameter),
                        approximate_whole_ball=inside and plausible))
                rows.append(dict(frame=file.name,candidates=candidates))
            output['models'][name][setting]=rows
            high=[r for r in rows if any(b['approximate_whole_ball'] and b['confidence']>=.2 for b in r['candidates'])]
            print(name,setting,'approximate whole-ball candidates >=0.20:',len(high),'/',len(rows),flush=True)
        del model
        torch.cuda.empty_cache()
    spec=importlib.util.spec_from_file_location('aim_app_review',Path(__file__).parents[1]/'maixcam2_app/main.py')
    app=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    for file,frame in zip(files,frames):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        app.MAX_R=36
        before=app.review(gray,sx,sy,sr)
        app.MAX_R=64
        after=app.review(gray,sx,sy,sr)
        patch=gray[y:y+h,x:x+w]
        edges=cv2.Canny(cv2.GaussianBlur(patch,(3,3),.65),22,54)
        contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        arcs=[]
        for c in contours:
            if len(c)<120:continue
            points=c[:,0,:].astype(np.float64)+[x,y]
            q=points-[sx,sy]
            design=np.column_stack((2*q,np.ones(len(q))))
            dx,dy,k=np.linalg.lstsq(design,(q*q).sum(1),rcond=None)[0]
            r=np.sqrt(max(0,float(k+dx*dx+dy*dy)))
            if abs(r-sr)>5 or np.hypot(dx,dy)>6:continue
            residual=np.abs(np.hypot(q[:,0]-dx,q[:,1]-dy)-r)
            p95=float(np.quantile(residual,.95))
            if p95>1.5:continue
            arcs.append(dict(center=[sx+dx,sy+dy],radius=r,radial_residual_p95=p95,points=len(c)))
        chosen=min(arcs,key=lambda c:(abs(c['radius']-sr),c['radial_residual_p95']),default=None)
        output['circle_frames'].append(dict(frame=file.name,original_review=before,widened_review=after,
                                           seeded_outer_arc=chosen))
    (a.capture/'inspection.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('SAVED',a.capture/'inspection.json',flush=True)


if __name__=='__main__':
    main()
