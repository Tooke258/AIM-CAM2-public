"""Experimental boundary identity continuity, without averaging output coordinates.

Template translation only initializes a fresh signed-edge ellipse fit. Nested
supported boundaries prefer the exterior member; this does not prove silhouette
identity, and all size/depth outputs remain invalid.
"""
import cv2
import numpy as np
from refine_support_ellipse import refine_support_ellipse
from support_boundary_tracker import inside


class BoundaryFamilyTracker:
    def __init__(self,band,recovery_radius_range=(32,62),tracking=True,scale_reference=None,scale_context=None,trough_roi=None):
        self.band=band;self.radius_range=recovery_radius_range;self.tracking=tracking
        self.previous=None;self.missing=0
        self.scale_reference=scale_reference;self.scale_context=scale_context
        self.trough_roi=trough_roi;self.trough_frame=None

    def scale_check(self,ellipse,gray):
        if self.scale_reference is None:
            return dict(consistent=False,reason='no_independent_scale_reference',reference_qualified=False,measurement_valid=False,probability=None)
        context=dict(self.scale_context or {},image_size=list(gray.shape[1::-1]))
        return self.scale_reference.evaluate(ellipse,context,self.trough_frame)

    @staticmethod
    def compatible(a,b):
        # Sorted semiaxes handle equivalent angle/axis representations.
        aa=np.sort(a['diameters']);bb=np.sort(b['diameters'])
        return bool(np.max(np.abs(aa/bb-1))<=.10)

    def step(self,gray,candidates):
        self.trough_frame=None
        if self.trough_roi is not None:
            from trough_width_reference import detect_trough_edges
            self.trough_frame=detect_trough_edges(gray,self.trough_roi)
        attempts=[];valid=[];previous=self.previous;path='family_acquire'
        if self.tracking and previous and candidates:
            old_fit,old_coarse,template,origin,mask=previous
            c=min(candidates,key=lambda c:np.linalg.norm(np.asarray(c['center'])-old_coarse['center']))
            delta=np.asarray(c['center'])-old_coarse['center']
            if np.linalg.norm(delta)<=160 and template is not None:
                predicted=np.rint(np.asarray(origin)+delta).astype(int);margin=16
                x,y=predicted-margin;h,w=template.shape
                if x>=0 and y>=0 and x+w+2*margin<=gray.shape[1] and y+h+2*margin<=gray.shape[0]:
                    target=gray[y:y+h+2*margin,x:x+w+2*margin]
                    scores=cv2.matchTemplate(target,template,cv2.TM_CCOEFF_NORMED,mask=mask)
                    scores=np.where(np.isfinite(scores),scores,-1);_,peak,_,loc=cv2.minMaxLoc(scores)
                    attempts.append(dict(mode='template_translation_initialization',correlation=peak))
                    if peak>=.75 and min(loc)>0 and max(loc)<2*margin:
                        shift=np.array([x+loc[0],y+loc[1]])-origin
                        e=dict(old_fit['ellipse']);e['center']=(np.asarray(e['center'])+shift).tolist();diagnostic={}
                        fit,reason=refine_support_ellipse(gray,e['center'],self.radius_range,
                            initial_ellipse=e,continuation_only=True,diagnostics=diagnostic)
                        attempts.append(dict(mode='family_continue',reason=reason,diagnostic=diagnostic))
                        if fit and fit['center'] and inside(fit['center'],self.band) and self.compatible(fit['ellipse'],old_fit['ellipse']) and np.linalg.norm(np.asarray(fit['center'])-c['center'])<=12:
                            check=self.scale_check(fit['ellipse'],gray);attempts.append(dict(mode='continuation_scale_check',**check))
                            if self.scale_reference is None or check['consistent']:
                                valid.append((fit,c));path='family_continue'
        if not valid:
            for c in candidates:
                diagnostic={};fit,reason=refine_support_ellipse(gray,c['center'],self.radius_range,diagnostics=diagnostic)
                attempts.append(dict(mode='family_acquire',reason=reason,diagnostic=diagnostic))
                if not fit:continue
                options=[v for v in fit['candidates'] if inside(v['center'],self.band)]
                if previous and self.tracking and self.missing<5:
                    options=[v for v in options if self.compatible(v['ellipse'],previous[0]['ellipse'])]
                scale_options=[]
                for v in options:
                    check=self.scale_check(v['ellipse'],gray);attempts.append(dict(mode='acquisition_scale_check',center=v['center'],**check))
                    if self.scale_reference is None or check['consistent']:scale_options.append(v)
                options=scale_options
                if not options:continue
                outer=max(options,key=lambda v:v['support_ring_radius'])
                # Distinct, non-nested explanations are ambiguous. A modest
                # eccentric reflection inside a larger supported ring is allowed.
                if any(np.linalg.norm(np.asarray(v['center'])-outer['center'])+v['support_ring_radius']>outer['support_ring_radius']+2 for v in options):continue
                fit=dict(fit,center=outer['center'],ellipse=outer['ellipse'],candidates=[outer])
                valid.append((fit,c))
        fit=chosen=None
        if valid:
            fit,chosen=valid[0]
            if any(np.linalg.norm(np.asarray(v[0]['center'])-fit['center'])>2 for v in valid[1:]):fit=chosen=None
        if fit:
            fit=dict(fit,center_source='boundary_family_ellipse',center_quality='provisional_recovery')
            fit['scale_check']=self.scale_check(fit['ellipse'],gray)
            fit['scale_consistent']=fit['scale_check']['consistent'];fit['measurement_valid']=False
            cx,cy=np.rint(fit['center']).astype(int);half=int(np.ceil(max(fit['ellipse']['diameters'])/2+5))
            x,y=cx-half,cy-half;template=mask=None
            if x>=0 and y>=0 and cx+half<gray.shape[1] and cy+half<gray.shape[0]:
                template=gray[y:cy+half+1,x:cx+half+1].copy();yy,xx=np.mgrid[:template.shape[0],:template.shape[1]]
                mask=(((xx-half)**2+(yy-half)**2)<=(half-2)**2).astype(np.uint8)*255
            self.previous=(fit,chosen,template,np.array([x,y]),mask);self.missing=0
        else:
            self.missing+=1
            # Retain shape identity briefly, but never emit an old position.
            if self.previous:
                f,c,_,o,_=self.previous;self.previous=(f,c,None,o,None)
            if self.missing>=5:self.previous=None
        return dict(fit=fit,chosen=chosen,attempts=attempts,path=path,existing_circle_supported=False,
                    recovery_supported=fit is not None,source_changed=False)
