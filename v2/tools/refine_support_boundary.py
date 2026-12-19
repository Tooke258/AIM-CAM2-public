"""Current-image circle/ellipse candidates with explicit cross-model disagreement rejection."""
import time

import cv2
import numpy as np

from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse


def refine_support_boundary(gray,seed_xy,radius_range=(32,62),search_px=12.,angles=128,
                            support_ring_radius=None,diagnostics=None):
    started=time.perf_counter();circle_debug={};ellipse_debug={}
    circle,circle_reason=refine_support_circle(gray,seed_xy,radius_range,search_px,angles,
        support_ring_radius=support_ring_radius,diagnostics=circle_debug,angular_policy='balanced')
    ellipse,ellipse_reason=refine_support_ellipse(gray,seed_xy,radius_range,search_px,angles,diagnostics=ellipse_debug)
    if diagnostics is not None:diagnostics.update(circle=circle_debug,ellipse=ellipse_debug,
        circle_reason=circle_reason,ellipse_reason=ellipse_reason)
    c=circle if circle and circle['center'] is not None else None
    e=ellipse if ellipse and ellipse['center'] is not None else None
    # Both model paths must represent a dark object against the white trough.
    # This rejects a large bright reflection that the unsigned circle ridge can fit.
    if c:
        theta=np.arange(128,dtype=np.float32)*(2*np.pi/128)
        radius=c['candidates'][0]['support_ring_radius'];cx,cy=c['center']
        inner=cv2.remap(gray,(cx+(radius-4)*np.cos(theta))[:,None],(cy+(radius-4)*np.sin(theta))[:,None],cv2.INTER_LINEAR).ravel().astype(float)
        outer=cv2.remap(gray,(cx+(radius+4)*np.cos(theta))[:,None],(cy+(radius+4)*np.sin(theta))[:,None],cv2.INTER_LINEAR).ravel().astype(float)
        contrast=float(np.median(outer-inner));positive=float(np.mean(outer-inner>=8))
        if diagnostics is not None:diagnostics.update(circle_outward_contrast=contrast,circle_positive_contrast_fraction=positive)
        if contrast<8 or positive<.60:
            c=None
            if diagnostics is not None:diagnostics['circle_photometric_rejection']=True
    distance=float(np.linalg.norm(np.array(c['center'])-e['center'])) if c and e else None
    if diagnostics is not None:diagnostics['model_center_distance_px']=distance
    if distance is not None and distance>2:
        return None,'CIRCLE ELLIPSE DISAGREEMENT'
    chosen=e or c
    if chosen is None:return None,'NO SUPPORTED BOUNDARY'
    out=dict(chosen)
    out.update(center_source='ellipse_circle_agreement' if c and e else 'ellipse_only' if e else 'balanced_circle_only',
        model_center_distance_px=distance,boundary_status='unverified_image_boundary',
        milliseconds=(time.perf_counter()-started)*1000)
    return out,'BOUNDARY PROPOSAL'
