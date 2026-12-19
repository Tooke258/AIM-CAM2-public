"""Synthetic colored reference experiment: local observations + frozen geometry.

The painter may read full-frame edge labels. Runtime detectors only receive
pixels and a calibration-only model. Neither ball observations nor paint labels
enter runtime inference. Fixed-pose curvature is NOT a dynamic installation LUT.
"""
from copy import deepcopy
import cv2
import numpy as np

EDGES=('top','bottom')
PALETTE=dict(top=[230,70,25],bottom=[200,35,230])  # BGR, deliberately separated hues
OFFSETS=dict(top=-8.,bottom=8.)
HSV=dict(top=([95,80,45],[130,255,255]),bottom=([140,80,45],[175,255,255]))


def initial_model(records):
    """Records are explicitly calibration-only full-edge estimates, not truth."""
    if len(records)<4 or any(r['clip'] not in [2,3] or not r['reference']['valid'] for r in records):raise ValueError('Need clip2/3 calibration references')
    curves={k:np.median([r['reference'][k]['coefficients'] for r in records],axis=0) for k in EDGES}
    xs=[520.,1020.,1510.];patches={}
    for edge in EDGES:
        patches[edge]=[]
        for x in xs:
            cy=np.polyval(curves[edge],x)
            patches[edge].append(dict(x=x,gray_roi=[int(x)-16,int(np.floor((cy-24)/2)*2),32,48],color_roi=[int(x)-16,int(np.floor((cy+OFFSETS[edge]-24)/2)*2),32,48]))
    coverage=[max(r['reference']['x_coverage'][0] for r in records),min(r['reference']['x_coverage'][1] for r in records)]
    return dict(format_version=1,kind='fixed_pose_local_anchor_geometry',synthetic_only=True,reference_qualified=False,measurement_valid=False,
                image_size=[1920,1080],edge_pair_id='white_trough_outer_edges',calibration_ids=[r['id'] for r in records],calibration_clips=[2,3],evaluation_clips=[5],
                curvature={k:float(curves[k][0]) for k in EDGES},nominal_curves={k:curves[k].tolist() for k in EDGES},patches=patches,x_coverage=coverage,
                color_bgr=PALETTE,color_offsets=OFFSETS,hsv_ranges=HSV,gray_bias={k:[0.,0.,0.] for k in EDGES},color_bias={k:[0.,0.,0.] for k in EDGES},
                max_validation_residual_px=1.5,max_anchor_shift_px=12.,minimum_profile_gradient=4.,
                limitation='Frozen single-setup curvature, interpolation/pose range not physically qualified. Never learn from tracking rings.')


def paint_edges(image,reference,variant='clean',frame=0):
    """Only full-edge labels are used; no ball mask, center or trajectory."""
    out=image.copy()
    if not reference.get('valid'):return out
    for edge in EDGES:
        for lo,hi in reference.get('x_support_intervals',[reference['x_coverage']]):
            xx=np.arange(np.ceil(lo),np.floor(hi)+1,2,dtype=float)
            if variant=='stress' and 180<=frame<240 and edge=='top':xx=xx[np.abs(xx-1020)>40]
            # Keep unsupported/removed spans discontinuous instead of bridging.
            groups=np.split(xx,np.flatnonzero(np.diff(xx)>3)+1)
            for group in groups:
                if len(group)<2:continue
                pts=np.c_[group,np.polyval(reference[edge]['coefficients'],group)+OFFSETS[edge]].round().astype(np.int32)
                cv2.polylines(out,[pts],False,PALETTE[edge],6,cv2.LINE_AA)
    if variant=='stress':
        cv2.circle(out,(1000,320),18,PALETTE['top'],-1)  # outside anchor windows
        if 420<=frame<480:
            y=round(np.polyval(reference['top']['coefficients'],520)+OFFSETS['top']+13)
            cv2.line(out,(498,y),(542,y),PALETTE['top'],5,cv2.LINE_AA)
    if variant in ['dim','stress']:
        out=np.rint(out.astype(np.float32)*.6).clip(0,255).astype(np.uint8)
    return out


def bgr_to_nv21_planes(image):
    h,w=image.shape[:2]
    if h%2 or w%2:raise ValueError('Even NV21 dimensions required')
    raw=cv2.cvtColor(image,cv2.COLOR_BGR2YUV_I420).ravel();n=w*h
    y=raw[:n].reshape(h,w);u=raw[n:n+n//4].reshape(h//2,w//2);v=raw[n+n//4:].reshape(h//2,w//2)
    return y,np.ascontiguousarray(np.stack((v,u),axis=2))


class LocalAnchorReference:
    def __init__(self,model):
        self.model=deepcopy(model)
        if model.get('format_version')!=1 or model.get('kind')!='fixed_pose_local_anchor_geometry' or not model.get('synthetic_only'):raise ValueError('Explicit synthetic fixed-pose model required')
        if len(model['patches']['top'])!=3 or len(model['patches']['bottom'])!=3:raise ValueError('Two fitting sections and one validation section required')
        self.pixel_count=sum(p['color_roi'][2]*p['color_roi'][3] for k in EDGES for p in model['patches'][k])

    @staticmethod
    def color_point(patch,roi,bounds):
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV);mask=cv2.inRange(hsv,np.asarray(bounds[0],np.uint8),np.asarray(bounds[1],np.uint8))
        count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
        candidates=[];w,h=roi[2:]
        for i in range(1,count):
            bx,by,bw,bh,area=stats[i]
            if bw>=.75*w and 2<=bh<=18 and area>=2*w and by>0 and by+bh<h:candidates.append(i)
        if len(candidates)!=1:return None,'missing_or_ambiguous_color_component'
        index=candidates[0];cx,cy=centroids[index]
        return [float(roi[0]+cx),float(roi[1]+cy)],'color_component'

    @staticmethod
    def gray_point(patch,roi,edge,minimum):
        smooth=cv2.GaussianBlur(patch,(3,3),.8);profile=smooth.mean(axis=1);gradient=np.gradient(profile)*(1 if edge=='top' else -1)
        gradient[:2]=gradient[-2:]=0.;index=int(np.argmax(gradient));strength=float(gradient[index])
        if strength<minimum:return None,'weak_gray_anchor_gradient'
        second=gradient.copy();second[max(0,index-3):index+4]=0.
        if second.max()>.85*strength:return None,'ambiguous_gray_anchor_gradient'
        a,b,c=gradient[index-1:index+2];den=a-2*b+c;offset=float(.5*(a-c)/den) if abs(den)>1e-9 else 0.
        return [roi[0]+(roi[2]-1)/2,roi[1]+index+offset],'gray_gradient'

    def _infer(self,get_patch,color):
        m=self.model;out=dict(valid=False,edge_pair_id=m['edge_pair_id'],edge_identity_qualified=False,reference_qualified=False,measurement_valid=False,synthetic_only=True,method='calibrated_lookup_with_local_checks',mode='color' if color else 'gray',sampled_pixels=self.pixel_count)
        observations={};curves={};checks=[]
        for edge in EDGES:
            points=[]
            for i,p in enumerate(m['patches'][edge]):
                roi=p['color_roi' if color else 'gray_roi'];patch=get_patch(roi)
                if patch.shape[:2]!=(roi[3],roi[2]):return out|dict(reason='anchor_outside_image')
                point,reason=self.color_point(patch,roi,m['hsv_ranges'][edge]) if color else self.gray_point(patch,roi,edge,m['minimum_profile_gradient'])
                if point is None:return out|dict(reason=reason,failed_anchor=[edge,i])
                point[1]-=(m['color_offsets'][edge]+m['color_bias'][edge][i]) if color else m['gray_bias'][edge][i]
                expected=np.polyval(m['nominal_curves'][edge],point[0])
                if abs(point[1]-expected)>m['max_anchor_shift_px']:return out|dict(reason='outside_calibration_anchor_neighborhood',failed_anchor=[edge,i])
                points.append(point)
            # Curvature comes from the frozen model. End sections determine the
            # two remaining linear parameters; middle section is validation only.
            a=m['curvature'][edge];(x0,y0),(x1,y1)=points[0],points[2]
            b=((y1-a*x1*x1)-(y0-a*x0*x0))/(x1-x0);c=y0-a*x0*x0-b*x0
            residual=abs(float(np.polyval([a,b,c],points[1][0])-points[1][1]));checks.append(residual)
            if residual>m['max_validation_residual_px']:return out|dict(reason='local_model_validation_failed',validation_residual_px=residual,failed_anchor=[edge,1])
            curves[edge]=dict(coefficients=[a,b,c],support_fraction=1.,residual_p95_px=residual);observations[edge]=points
        lo,hi=m['x_coverage'];xx=np.linspace(lo,hi,33);widths=np.polyval(curves['bottom']['coefficients'],xx)-np.polyval(curves['top']['coefficients'],xx)
        if np.any(widths<30) or np.any(widths>416):return out|dict(reason='invalid_model_width')
        return out|dict(valid=True,reason='synthetic_local_anchor_reference',top=curves['top'],bottom=curves['bottom'],x_coverage=[lo,hi],x_support_intervals=[[lo,hi]],
                        model_coverage=[lo,hi],coverage_source='frozen_calibration_model_not_full_current_pixel_scan',observed_anchor_points=observations,
                        directly_observed_x_intervals=[[p['color_roi'][0],p['color_roi'][0]+p['color_roi'][2]-1] for p in m['patches']['top']],validation_residual_px=max(checks))

    def infer_color(self,bgr):
        if bgr.shape!=(self.model['image_size'][1],self.model['image_size'][0],3) or bgr.dtype!=np.uint8:raise ValueError('Image mode mismatch')
        return self._infer(lambda r:bgr[r[1]:r[1]+r[3],r[0]:r[0]+r[2]],True)

    def infer_gray(self,gray):
        if gray.shape!=tuple(self.model['image_size'][::-1]) or gray.dtype!=np.uint8:raise ValueError('Image mode mismatch')
        return self._infer(lambda r:gray[r[1]:r[1]+r[3],r[0]:r[0]+r[2]],False)

    def infer_nv21(self,y,vu):
        if y.shape!=tuple(self.model['image_size'][::-1]) or vu.shape!=(y.shape[0]//2,y.shape[1]//2,2) or y.dtype!=np.uint8 or vu.dtype!=np.uint8:raise ValueError('NV21 mode mismatch')
        def patch(r):
            x,yy,w,h=r
            return cv2.cvtColorTwoPlane(np.ascontiguousarray(y[yy:yy+h,x:x+w]),np.ascontiguousarray(vu[yy//2:(yy+h)//2,x//2:(x+w)//2]),cv2.COLOR_YUV2BGR_NV21)
        return self._infer(patch,True)
