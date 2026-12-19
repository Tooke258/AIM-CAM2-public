"""Offline quality warnings for an existing glint; does not change detection.

Reconstructs the frozen threshold/CC support. Boundary contact is conservative
evidence of possible clipping, not a measured centroid bias. No true center or
history enters the diagnostic. Not enabled in the deployed app.
"""
import cv2,numpy as np

def glint_support_quality(image,coarse,glint,config):
    if glint['center'] is None:return dict(available=False,warnings=[],reason='no_glint_output',measurement_valid=False)
    box=np.asarray(coarse['box'],float);cx,cy=(box[:2]+box[2:])/2;bw,bh=box[2:]-box[:2];h,w=image.shape[:2]
    x0,y0=np.maximum(0,np.floor(box[:2]).astype(int));x1,y1=np.minimum([w,h],np.ceil(box[2:]).astype(int));yy,xx=np.mgrid[y0:y1,x0:x1]
    support=((xx-cx)/(config.inner_fraction*bw))**2+((yy-cy)/(config.inner_fraction*bh))**2<=1
    white=image[y0:y1,x0:x1].min(axis=2);raw=(white>=config.threshold)&support;mask=raw.astype(np.uint8)
    if config.close_kernel==3:mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))&support.astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8);counts=np.bincount(labels[raw],minlength=n);selected=glint['selected'];matches=[]
    for i in range(1,n):
        x,y,ww,hh=stats[i,:4];bb=[int(x0+x),int(y0+y),int(x0+x+ww),int(y0+y+hh)]
        if bb==selected['box'] and int(counts[i])==selected['area_px']:matches.append(i)
    if len(matches)!=1:return dict(available=False,warnings=['selected_component_reconstruction_failed'],reason='component_mismatch',measurement_valid=False)
    pixels=(labels==matches[0])&raw;inner=cv2.erode(support.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    contact=int(np.count_nonzero(pixels&(inner==0)));oversized=[int(v) for v in counts[1:] if v>config.maximum_box_area_fraction*bw*bh];warnings=[]
    if contact:warnings.append('support_boundary_contact')
    if oversized:warnings.append('oversized_bright_component_in_roi')
    return dict(available=True,warnings=warnings,reason='diagnostic_only',support_boundary_pixels=contact,selected_area_px=int(selected['area_px']),
        area_fraction_of_box=float(selected['area_px']/(bw*bh)),equivalent_diameter_px=float(2*np.sqrt(selected['area_px']/np.pi)),
        oversized_component_areas=oversized,measurement_valid=False)
