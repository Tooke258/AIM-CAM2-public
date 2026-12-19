"""Sampled distortion inverse/forward consistency, not a physical accuracy test."""
import cv2
import numpy as np


def inverse_domain_check(matrix,distortion,size,threshold_px=.1):
    k=np.asarray(matrix,float);d=np.asarray(distortion,float);w,h=size
    points=np.array([[x,y] for y in np.linspace(0,h-1,11) for x in np.linspace(0,w-1,17)],np.float64)
    undistort=getattr(cv2,'undistortPointsIter',cv2.undistortPoints)
    ray=undistort(points.reshape(-1,1,2),k,d,R=None,P=None,
        criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS,1000,1e-12)).reshape(-1,2)
    projected,_=cv2.projectPoints(np.column_stack((ray,np.ones(len(ray)))).reshape(-1,1,3),np.zeros(3),np.zeros(3),k,d)
    errors=np.linalg.norm(points-projected.reshape(-1,2),axis=1);finite=np.isfinite(errors)
    bad=(~finite)|(errors>threshold_px)
    return dict(grid=[17,11],tested_points=len(points),threshold_px=threshold_px,
        sampled_inverse_consistency_passed=bool(not np.any(bad)),bad_points=int(bad.sum()),
        nonfinite_points=int((~finite).sum()),max_round_trip_error_px=float(errors[finite].max()) if finite.any() else None,
        round_trip_p95_px=float(np.quantile(errors[finite],.95)) if finite.any() else None,
        failing_pixels=points[bad].tolist(),not_physical_accuracy=True,continuous_full_domain_not_proven=True)
