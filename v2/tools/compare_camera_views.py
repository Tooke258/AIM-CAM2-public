"""One same-pose App/SDK image check, not proof of mode-wide calibration validity."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def homography_controls(matrix,size):
    w,h=size;normalizer=np.array([[2/w,0,-1],[0,2/h,-1],[0,0,1.]],float)
    matrix=np.asarray(matrix,float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all():return None
    normalized=normalizer@matrix@np.linalg.inv(normalizer)
    if np.linalg.cond(normalized)>1000:return None
    points=np.array([[x,y] for y in [0.,h/2,h-1.] for x in [0.,w/2,w-1.]],np.float32)
    homogeneous=np.column_stack((points,np.ones(len(points))))@matrix.T
    if np.min(np.abs(homogeneous[:,2]))<1e-8:return None
    mapped=homogeneous[:,:2]/homogeneous[:,2,None]
    return np.linalg.norm(mapped-points,axis=1).tolist()


def compare(a,b):
    if a.shape!=b.shape:raise ValueError('Images must have the same full delivered dimensions')
    h,w=a.shape;cv2.setNumThreads(1);cv2.setRNGSeed(258)
    orb=cv2.ORB_create(nfeatures=6000,fastThreshold=12);ka,da=orb.detectAndCompute(a,None);kb,db=orb.detectAndCompute(b,None)
    out=dict(comparison_valid=False,same_geometry_observed_in_this_pair=False,not_an_intrinsics_accuracy_test=True,
             mode_difference_not_established=True,method='ORB_mutual_one_to_one_RANSAC',image_size=[w,h])
    if da is None or db is None:return out|dict(reason='no_descriptors')
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    forward=matcher.knnMatch(da,db,k=2);backward=matcher.knnMatch(db,da,k=2)
    reverse={m.queryIdx:m.trainIdx for pair in backward if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
    matches=[m for pair in forward if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    out['mutual_match_count']=len(matches)
    if len(matches)<30:return out|dict(reason='insufficient_unique_correspondences')
    pa=np.float32([ka[m.queryIdx].pt for m in matches]);pb=np.float32([kb[m.trainIdx].pt for m in matches])
    matrix,mask=cv2.findHomography(pa,pb,cv2.RANSAC,2.,maxIters=5000,confidence=.999)
    shift=homography_controls(matrix,[w,h]) if matrix is not None else None
    if shift is None:return out|dict(reason='degenerate_or_missing_homography')
    inside=mask.ravel().astype(bool);coverage=np.ptp(pa[inside],axis=0)/[w,h]
    area=cv2.contourArea(cv2.convexHull(pa[inside]))/(w*h)
    if inside.sum()<20 or inside.mean()<.35 or min(coverage)<.6 or area<.15:
        return out|dict(reason='insufficient_spatially_supported_alignment',inlier_count=int(inside.sum()),inlier_extent_fraction=coverage.tolist(),inlier_area_fraction=area)
    projected=cv2.perspectiveTransform(pa[:,None,:],matrix).reshape(-1,2);errors=np.linalg.norm(projected-pb,axis=1)
    raw_shift=np.linalg.norm(pa-pb,axis=1)
    same=bool(max(shift)<2 and np.quantile(errors[inside],.95)<2 and np.quantile(raw_shift[inside],.95)<2)
    return out|dict(comparison_valid=True,reason='same_pixel_geometry_observed' if same else 'pose_or_mode_difference_unresolved',
        same_geometry_observed_in_this_pair=same,homography=matrix.tolist(),inlier_count=int(inside.sum()),
        inlier_extent_fraction=coverage.tolist(),inlier_area_fraction=area,
        inlier_residual_p95_px=float(np.quantile(errors[inside],.95)),unregistered_displacement_p95_px=float(np.quantile(raw_shift[inside],.95)),
        full_image_control_displacement_px=shift,max_control_displacement_px=max(shift))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--photo',type=Path,required=True);p.add_argument('--nv21',type=Path,required=True)
    p.add_argument('--size',nargs=2,type=int,default=[1920,1080]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output directory must not already exist')
    image=cv2.imdecode(np.frombuffer(a.photo.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE);w,h=a.size;raw=np.frombuffer(a.nv21.read_bytes(),np.uint8)
    if image is None or raw.size!=w*h*3//2:raise ValueError('Invalid photo/NV21 image')
    sdk=raw[:w*h].reshape(h,w);result=compare(image,sdk)
    result['inputs']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [a.photo,a.nv21]}
    result['algorithm_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    canvas=cv2.cvtColor(np.hstack([cv2.resize(image,(960,540)),cv2.resize(sdk,(960,540))]),cv2.COLOR_GRAY2BGR)
    for x,text in [(0,'APP original photo'),(960,'SDK original NV21 Y')]:
        cv2.rectangle(canvas,(x,0),(x+960,36),(20,20,20),-1);cv2.putText(canvas,text,(x+8,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
    cv2.imwrite(str(a.output/'comparison.jpg'),canvas);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
