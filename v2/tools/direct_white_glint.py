"""Direct rectangular-ROI white-glint observation; no YOLO or historical pixels.

This observes a bright component, not a qualified ball identity or ball center.
Geometry bounds must come from installation/ROI configuration, not a detector box.
The frozen YOLO-gated detector in white_glint.py is intentionally unchanged.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class DirectGlintConfig:
    threshold: int = 240
    minimum_peak: int = 245
    minimum_area: int = 3
    maximum_area: int = 4096
    maximum_axis_ratio: float = 6.
    competing_ratio: float = .8
    competing_distance_px: float = 3.
    reject_border: bool = True
    minimum_mean_excess: float = 0.
    batch_component_filter: bool = False
    batch_component_min_count: int = 64

    def __post_init__(self):
        if type(self.batch_component_filter) is not bool:
            raise ValueError('Boolean batch-component selection required')
        if type(self.batch_component_min_count) is not int or self.batch_component_min_count<1:
            raise ValueError('Positive component dispatch count required')
        if not 0 <= self.threshold < self.minimum_peak <= 255:
            raise ValueError('Invalid 8-bit thresholds')
        if not 1 <= self.minimum_area <= self.maximum_area:
            raise ValueError('Invalid component area bounds')
        if not math.isfinite(self.maximum_axis_ratio) or self.maximum_axis_ratio < 1:
            raise ValueError('Invalid axis ratio')
        if not 0 < self.competing_ratio <= 1 or not math.isfinite(self.competing_distance_px) or self.competing_distance_px <= 0:
            raise ValueError('Invalid competition bounds')
        if not math.isfinite(self.minimum_mean_excess) or not 0 <= self.minimum_mean_excess <= 256-self.threshold:
            raise ValueError('Invalid component mean brightness bound')


def detect_direct_glint(image, rect=None, config=DirectGlintConfig()):
    """Return a current component in image coordinates, or explicit ambiguity.

    Rect is integer [x0,y0,x1,y1], half-open; full image when omitted.
    Maximum area is an absolute installation-dependent limit, not a measured size.
    No circular/elliptical support is applied: rectangular ROI ends remain visible.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('8-bit BGR image required')
    height, width = image.shape[:2]
    if rect is None:
        rect = [0, 0, width, height]
    if len(rect) != 4 or any(type(v) is not int for v in rect):
        raise ValueError('Integer rectangular support required')
    x0, y0, x1, y1 = rect
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError('Rect outside image')
    blue, green, red = cv2.split(image[y0:y1, x0:x1])
    white = cv2.min(cv2.min(blue, green), red)
    return detect_white_plane(white,config,(x0,y0))


def eligible_component_ids(stats,width,height,config):
    """Apply only the existing area/border gates, preserving label order."""
    foreground=stats[1:]
    area=foreground[:,cv2.CC_STAT_AREA]
    keep=(area>=config.minimum_area)&(area<=config.maximum_area)
    if config.reject_border:
        x,y,w,h=(foreground[:,k] for k in range(4))
        keep&=(x!=0)&(y!=0)&(x+w!=width)&(y+h!=height)
    return np.flatnonzero(keep)+1


def detect_white_plane(white,config=DirectGlintConfig(),origin=(0,0)):
    """Same component decisions on precomputed min(B,G,R); not luma/gray."""
    if white.dtype!=np.uint8 or white.ndim!=2 or min(white.shape)<1:
        raise ValueError('Nonempty 8-bit white plane required')
    x0,y0=origin
    y1,x1=y0+white.shape[0],x0+white.shape[1]
    mask = (white >= config.threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    # Use central moments per eligible component for stable variance evaluation.
    batch=config.batch_component_filter and n-1>=config.batch_component_min_count
    ids=eligible_component_ids(stats,x1-x0,y1-y0,config) if batch else range(1,n)
    for i in ids:
        bx, by, bw, bh, area = (int(v) for v in stats[i])
        if not batch:
            if not config.minimum_area <= area <= config.maximum_area:
                continue
            if config.reject_border and (bx == 0 or by == 0 or bx+bw == x1-x0 or by+bh == y1-y0):
                continue
        ys, xs = np.nonzero(labels[by:by+bh, bx:bx+bw] == i)
        values = white[by+ys, bx+xs]
        peak = int(values.max())
        if peak < config.minimum_peak:
            continue
        w = values.astype(np.float64) - config.threshold + 1
        mass = float(w.sum())
        if mass/area < config.minimum_mean_excess:
            continue
        cx, cy = float(xs@w/mass), float(ys@w/mass)
        dx, dy = xs-cx, ys-cy
        covariance = np.array([[np.sum(w*dx*dx), np.sum(w*dx*dy)],
                               [np.sum(w*dx*dy), np.sum(w*dy*dy)]])/mass
        eig = np.linalg.eigvalsh(covariance)
        ratio = float(math.sqrt((eig[-1]+.25)/(eig[0]+.25)))
        if ratio > config.maximum_axis_ratio:
            continue
        candidates.append(dict(center=[float(cx+x0+bx), float(cy+y0+by)], area_px=area,
            mass=mass, peak=peak, axis_ratio=ratio,
            radius_proxy_px=math.sqrt(area/math.pi),
            near_encoded_ceiling_fraction=float(np.mean(values >= 250)),
            box=[x0+bx, y0+by, x0+bx+bw, y0+by+bh]))
    candidates.sort(key=lambda c: -c['mass'])
    result = dict(center=None, candidates=candidates, prediction_used=False,
                  measurement_valid=False, angle_valid=False, ball_identity_qualified=False)
    if not candidates:
        return dict(result, reason='no_direct_white_component')
    best = candidates[0]
    if any(c['mass'] >= config.competing_ratio*best['mass'] and
           math.dist(c['center'], best['center']) > config.competing_distance_px for c in candidates[1:]):
        return dict(result, reason='ambiguous_direct_white_components')
    return dict(result, center=best['center'], selected=best, reason='current_direct_white_glint')
