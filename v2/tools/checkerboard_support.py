"""Image-only alternating-quadrant support at already detected grid corners.

No corner coordinates are moved or invented. Occlusion/edge-only points may be
rejected independently of camera fitting, including on frozen held-out images.
"""
import cv2
import numpy as np


def checker_saddle_support(gray,points,shape,minimum_contrast=20.):
    cols,rows=shape;p=np.asarray(points,float).reshape(rows,cols,2)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or min(cols,rows)<3 or not np.isfinite(p).all():raise ValueError('Invalid grid/image')
    u=np.gradient(p,axis=1).reshape(-1,2);v=np.gradient(p,axis=0).reshape(-1,2);centers=p.reshape(-1,2)
    u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-9);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
    all_scores=[];all_signs=[]
    jitter=np.array([[x,y] for x in [-1.,0.,1.] for y in [-1.,0.,1.]])
    for radius in [6.,12.]:
        quads=[]
        for a,b in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            locations=centers+radius*(a*u+b*v)
            samples=locations[:,None,:]+jitter[None,:,:]
            values=cv2.remap(gray,samples[:,:,0].astype(np.float32),samples[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            quads.append(np.median(values,axis=1).astype(float))
        positive=np.minimum(quads[0],quads[3])-np.maximum(quads[1],quads[2])
        negative=np.minimum(quads[1],quads[2])-np.maximum(quads[0],quads[3])
        all_scores.append(np.maximum(positive,negative));all_signs.append(positive>=negative)
    scores=np.minimum(*all_scores);valid=(scores>=minimum_contrast)&(all_signs[0]==all_signs[1])
    return dict(supported=valid.tolist(),minimum_quadrant_contrast=scores.tolist(),threshold=minimum_contrast,
                sample_radii_px=[6.,12.],coordinates_modified=False,calibration_residuals_used=False)
