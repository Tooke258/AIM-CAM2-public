"""Shared full-frame ROI geometry; no camera or numeric-library imports."""
FRAME_SIZE=(1920,1080)
DEFAULT_ROI=(400,460,1300,260)
ROI_FIELDS=('roi_x','roi_y','roi_w','roi_h')
ROI_LIMITS=dict(roi_x=(0,1856),roi_y=(0,1016),roi_w=(64,1920),roi_h=(64,1080))


def validate_roi(values):
    if not isinstance(values,(list,tuple)) or len(values)!=4:raise ValueError('ROI requires X Y W H')
    if any(type(v) is not int for v in values):raise ValueError('ROI must use integer pixels')
    x,y,w,h=values
    if any(v%2 for v in values):raise ValueError('ROI X/Y/W/H must be even for NV21')
    if x<0 or y<0 or w<64 or h<64 or x+w>FRAME_SIZE[0] or y+h>FRAME_SIZE[1]:
        raise ValueError('ROI outside 1920x1080; minimum size is 64x64')
    return [x,y,w,h]


def from_settings(settings):return validate_roi([settings[k] for k in ROI_FIELDS])


def edit_roi(values,field,value):
    """Fit an interactive edit while preserving the requested field exactly.

    A larger size moves its origin into the frame. Moving an origin toward
    the frame edge reduces the paired size if needed. Loaded/CLI geometry
    continues to use strict validation instead of implicit adjustments.
    """
    result=validate_roi(values)
    if field not in ROI_FIELDS:raise ValueError('Unknown ROI field: '+str(field))
    low,high=ROI_LIMITS[field]
    if type(value) is not int or not low<=value<=high:
        raise ValueError(field+' must be an integer in '+str(low)+'..'+str(high))
    if value%2:raise ValueError('ROI X/Y/W/H must be even for NV21')
    index=ROI_FIELDS.index(field);result[index]=value
    axis=index%2;origin=axis;size=axis+2;extent=FRAME_SIZE[axis]
    if index>=2:result[origin]=min(result[origin],extent-value)
    else:result[size]=min(result[size],extent-value)
    return validate_roi(result)


def scene_for_roi(values):
    x,y,w,h=validate_roi(values)
    # Preserve the baseline relative inset, including its exact default gate.
    return [x+round(w*40/1300),y+round(h*20/260),x+w-round(w*10/1300),y+h-round(h*10/260)]


def fit_rect(width,height,canvas_width,canvas_height):
    scale=min(canvas_width/width,canvas_height/height)
    w=max(1,min(canvas_width,round(width*scale)));h=max(1,min(canvas_height,round(height*scale)))
    return [(canvas_width-w)//2,(canvas_height-h)//2,w,h]
