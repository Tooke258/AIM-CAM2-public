"""Explicit CPU circle backend; no silent fallback or installed-app replacement."""
import ctypes as ct
import os
from pathlib import Path
import time
import numpy as np

SAMPLING_PROFILES={
    'baseline':(1,1,6),
    'iter4':(1,1,4),
    'angle64':(2,1,4),
    'radial11':(2,2,3),
    'angle32':(4,2,3),
    'fixed32':(1,1,6),
    'local1':(1,1,6),
}


class Candidate(ct.Structure):
    _fields_=[(name,ct.c_double) for name in ['x','y','r','coverage','p95','condition','score','gap','final_condition']]+[('sectors',ct.c_int)]


class Result(ct.Structure):
    _fields_=[('code',ct.c_int),('count',ct.c_int),('milliseconds',ct.c_double),('spread',ct.c_double),('candidates',Candidate*8)]


class NativeTrackingCircle:
    def __init__(self,library,dll_dirs=(),minimum_strength=None,sampling_profile=None,coordinate_sampling='float'):
        self.dll_dirs=[os.add_dll_directory(str(Path(p).resolve())) for p in dll_dirs] if os.name=='nt' else []
        self.lib=ct.CDLL(str(Path(library).resolve()))
        self.lib.aim_tracking_abi_version.restype=ct.c_int
        self.lib.aim_tracking_result_size.restype=ct.c_int
        if self.lib.aim_tracking_abi_version()!=4 or self.lib.aim_tracking_result_size()!=ct.sizeof(Result):
            raise RuntimeError('Tracking CPU ABI mismatch')
        self.lib.aim_tracking_opencv_version.restype=ct.c_char_p
        self.opencv_version=self.lib.aim_tracking_opencv_version().decode('ascii')
        self.lib.aim_tracking_set_threads.argtypes=[ct.c_int]
        self.lib.aim_tracking_set_threads.restype=None
        self.lib.aim_tracking_set_threads(1)
        self.lib.aim_tracking_circle.argtypes=[ct.POINTER(ct.c_uint8),ct.c_int,ct.c_int,ct.c_int,
            ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,
            ct.POINTER(ct.c_float),ct.POINTER(ct.c_float),ct.POINTER(Result)]
        self.lib.aim_tracking_circle.restype=ct.c_int
        self.minimum_strength=minimum_strength
        self.sampling_profile=sampling_profile
        if coordinate_sampling not in ('float','fixed32'):raise ValueError('Invalid coordinate sampling')
        self.coordinate_sampling=coordinate_sampling
        if coordinate_sampling=='fixed32':
            if not hasattr(self.lib,'aim_tracking_circle_profile_v2'):raise RuntimeError('Native library lacks coordinate sampling profile')
            self.lib.aim_tracking_circle_profile_v2.argtypes=self.lib.aim_tracking_circle.argtypes+[ct.c_float,ct.c_int,ct.c_int,ct.c_int,ct.c_int]
            self.lib.aim_tracking_circle_profile_v2.restype=ct.c_int
        if sampling_profile is not None:
            if len(sampling_profile)!=3 or any(type(v) is not int for v in sampling_profile) or sampling_profile[0] not in (1,2,4) or sampling_profile[1] not in (1,2) or sampling_profile[2] not in range(1,7):raise ValueError('Invalid circle sampling profile')
            self.sampling_profile=tuple(sampling_profile)
            if not hasattr(self.lib,'aim_tracking_circle_profile'):raise RuntimeError('Native library lacks optional sampling profile')
            self.lib.aim_tracking_circle_profile.argtypes=self.lib.aim_tracking_circle.argtypes+[ct.c_float,ct.c_int,ct.c_int,ct.c_int]
            self.lib.aim_tracking_circle_profile.restype=ct.c_int
        if minimum_strength is not None:
            if not np.isfinite(minimum_strength) or minimum_strength<=0:raise ValueError('Invalid gradient strength')
            if not hasattr(self.lib,'aim_tracking_circle_strength'):raise RuntimeError('Native library lacks optional gradient policy')
            self.lib.aim_tracking_circle_strength.argtypes=self.lib.aim_tracking_circle.argtypes+[ct.c_float]
            self.lib.aim_tracking_circle_strength.restype=ct.c_int
        theta=np.arange(128,dtype=np.float32)*np.float32(2*np.pi/128)
        # Share the Python baseline's angle grid to isolate the kernel port from
        # platform sinf/cosf differences. Tables stay alive for all ABI calls.
        self.ux=np.cos(theta);self.uy=np.sin(theta)

    def __call__(self,gray,seed_xy,radius_range=(40,62),search_px=12.,angles=128,
                 support_ring_radius=None,diagnostics=None,angular_policy='sectors',gradient_policy='absolute'):
        started=time.perf_counter();seed=np.asarray(seed_xy,float)
        if gray.ndim!=2 or gray.dtype!=np.uint8 or angles!=128 or seed.shape!=(2,) or not np.isfinite(seed).all():
            raise ValueError('Native circle requires uint8 gray, 128 samples and finite center')
        if np.max(np.abs(seed))>np.iinfo(np.int32).max/4:raise ValueError('Native seed exceeds safe integer coordinates')
        if angular_policy not in ['sectors','balanced'] or gradient_policy not in ['absolute','outward']:
            raise ValueError('Unknown native circle support policy')
        if not np.isfinite(search_px) or search_px<=0 or len(radius_range)!=2 or not 4<=int(radius_range[0])<int(radius_range[1]):
            raise ValueError('Invalid native circle bounds')
        radius=0. if support_ring_radius is None else float(support_ring_radius)
        if support_ring_radius is not None and (not np.isfinite(radius) or not int(radius_range[0])<=radius<=int(radius_range[1])):
            raise ValueError('Invalid continuation support radius')
        # Preserve row-strided ROI views without copying; columns must be dense.
        if gray.strides[1]!=1 or gray.strides[0]<gray.shape[1]:gray=np.ascontiguousarray(gray)
        result=Result()
        function=self.lib.aim_tracking_circle if self.minimum_strength is None else self.lib.aim_tracking_circle_strength
        extra=[] if self.minimum_strength is None else [float(self.minimum_strength)]
        if self.sampling_profile is not None:
            function=self.lib.aim_tracking_circle_profile;extra=[28. if self.minimum_strength is None else float(self.minimum_strength),*self.sampling_profile]
        if self.coordinate_sampling=='fixed32':
            function=self.lib.aim_tracking_circle_profile_v2;extra=[28. if self.minimum_strength is None else float(self.minimum_strength),*(self.sampling_profile or (1,1,6)),1]
        code=function(gray.ctypes.data_as(ct.POINTER(ct.c_uint8)),gray.shape[1],gray.shape[0],gray.strides[0],
            *seed,int(radius_range[0]),int(radius_range[1]),float(search_px),radius,int(angular_policy=='balanced'),int(gradient_policy=='outward'),
            self.ux.ctypes.data_as(ct.POINTER(ct.c_float)),self.uy.ctypes.data_as(ct.POINTER(ct.c_float)),ct.byref(result),*extra)
        if code<0:raise RuntimeError('Tracking CPU error '+str(code))
        if not 0<=result.count<=8 or code not in [1,2,3,4,5]:raise RuntimeError('Invalid tracking CPU result')
        reasons={1:'CENTER PROPOSAL',2:'CLIPPED',3:'NO HOUGH SUPPORT',4:'WEAK RIDGE GEOMETRY',5:'AMBIGUOUS CENTER'}
        if diagnostics is not None:diagnostics.update(proposals=[],backend='native_circle_v4',result=reasons[code])
        if code in [2,3,4]:return None,reasons[code]
        if not result.count:raise RuntimeError('Supported native result lacks candidates')
        candidates=[dict(center=[r.x,r.y],support_ring_radius=r.r,coverage=r.coverage,sectors=r.sectors,
            radial_residual_p95=r.p95,condition=r.condition,score=r.score,maximum_angular_gap_deg=r.gap,
            final_condition=r.final_condition) for r in result.candidates[:result.count]]
        return dict(center=candidates[0]['center'] if code==1 else None,candidates=candidates,
                    competing_center_spread=result.spread,radius_status='unresolved',native_milliseconds=result.milliseconds,
                    milliseconds=(time.perf_counter()-started)*1000),reasons[code]


class Reference(ct.Structure):
    _fields_=[('valid',ct.c_int),('interval_count',ct.c_int),('top',ct.c_double*3),('bottom',ct.c_double*3),
              ('x_coverage',ct.c_double*2),('intervals',ct.POINTER(ct.c_double))]


class Scale(ct.Structure):
    _fields_=[('median',ct.c_double*2),('bounds',ct.c_double*4),('x_coverage',ct.c_double*2),
              ('adaptive_radius',ct.c_int),('seed_lattice',ct.c_int),('outward',ct.c_int)]


class FrameResult(ct.Structure):
    _fields_=[(name,ct.c_int) for name in ['code','family','circle_attempts','ellipse_attempts']]+[
        (name,ct.c_double) for name in ['x','y','diameter0','diameter1','angle_deg','score','spread','radius',
            'coverage','p95','condition','gap','final_condition','unit_scale','contrast','normal_condition','milliseconds']]


class NativeTrackingFrame(NativeTrackingCircle):
    """One C call for all circle/ellipse seeds and current-image accept gates."""
    def __init__(self,library,dll_dirs=()):
        super().__init__(library,dll_dirs)
        self.lib.aim_tracking_frame_result_size.restype=ct.c_int
        if self.lib.aim_tracking_frame_result_size()!=ct.sizeof(FrameResult):raise RuntimeError('Native frame ABI mismatch')
        self.lib.aim_tracking_frame.argtypes=[ct.POINTER(ct.c_uint8),ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_double,
            ct.POINTER(Reference),ct.POINTER(Scale),ct.POINTER(ct.c_float),ct.POINTER(ct.c_float),ct.POINTER(FrameResult)]
        self.lib.aim_tracking_frame.restype=ct.c_int

    def __call__(self,gray,coarse_center,trough_frame,model,adaptive_radius=False,
                 circle_gradient='absolute',seed_policy='coarse',circle_refiner=None):
        started=time.perf_counter();center=np.asarray(coarse_center,float)
        if circle_refiner is not None:raise ValueError('A native frame call cannot mix another circle backend')
        if gray.ndim!=2 or gray.dtype!=np.uint8 or center.shape!=(2,) or not np.isfinite(center).all() or np.max(np.abs(center))>np.iinfo(np.int32).max/4:
            raise ValueError('Invalid native frame input')
        if seed_policy not in ['coarse','image_lattice'] or circle_gradient not in ['absolute','outward']:
            raise ValueError('Unknown native frame search policy')
        if not trough_frame.get('valid'):
            return None,dict(reason='trough_width_unavailable',attempts=[],backend='native_frame_v4',milliseconds=(time.perf_counter()-started)*1000)
        ref=Reference();ref.valid=1
        for name in ['top','bottom']:
            curve=np.asarray(trough_frame[name]['coefficients'],float)
            if curve.shape==(2,):curve=np.r_[0.,curve]
            if curve.shape!=(3,) or not np.isfinite(curve).all():raise ValueError('Native trough needs finite quadratic/linear edges')
            getattr(ref,name)[:]=curve
        coverage=np.asarray(trough_frame['x_coverage'],float)
        if coverage.shape!=(2,) or not np.isfinite(coverage).all() or coverage[0]>coverage[1]:raise ValueError('Invalid trough coverage')
        ref.x_coverage[:]=coverage
        intervals=np.ascontiguousarray(trough_frame.get('x_support_intervals',[]),dtype=float).reshape(-1,2)
        if not np.isfinite(intervals).all() or np.any(intervals[:,0]>intervals[:,1]):raise ValueError('Invalid trough support intervals')
        ref.interval_count=len(intervals) if 'x_support_intervals' in trough_frame else -1
        ref.intervals=intervals.ctypes.data_as(ct.POINTER(ct.c_double))
        median=np.asarray(model['normalized_diameter_median'],float);bounds=np.asarray(model['normalized_diameter_intervals'],float)
        scale_coverage=np.asarray(model['center_x_coverage'],float)
        if median.shape!=(2,) or bounds.shape!=(2,2) or scale_coverage.shape!=(2,) or not all(np.isfinite(v).all() for v in [median,bounds,scale_coverage]) or np.any(median<=0) or np.any(bounds[:,0]>bounds[:,1]) or scale_coverage[0]>scale_coverage[1]:
            raise ValueError('Invalid native scale envelope')
        scale=Scale();scale.median[:]=median;scale.bounds[:]=bounds.ravel();scale.x_coverage[:]=scale_coverage
        scale.adaptive_radius=int(adaptive_radius);scale.seed_lattice=int(seed_policy=='image_lattice');scale.outward=int(circle_gradient=='outward')
        if gray.strides[1]!=1 or gray.strides[0]<gray.shape[1]:gray=np.ascontiguousarray(gray)
        result=FrameResult()
        code=self.lib.aim_tracking_frame(gray.ctypes.data_as(ct.POINTER(ct.c_uint8)),gray.shape[1],gray.shape[0],gray.strides[0],
            *center,ct.byref(ref),ct.byref(scale),self.ux.ctypes.data_as(ct.POINTER(ct.c_float)),self.uy.ctypes.data_as(ct.POINTER(ct.c_float)),ct.byref(result))
        if code<0:raise RuntimeError('Native frame error '+str(code))
        reasons={1:'provisional_current_boundary',2:'trough_width_unavailable',3:'unsupported_scale_for_refiner',4:'no_scale_supported_current_boundary',5:'ambiguous_scale_supported_boundaries'}
        if code not in reasons:raise RuntimeError('Unknown native frame result')
        diagnostic=dict(reason=reasons[code],attempts=[],backend='native_frame_v4',native_circle_attempts=result.circle_attempts,
            native_ellipse_attempts=result.ellipse_attempts,native_milliseconds=result.milliseconds,milliseconds=(time.perf_counter()-started)*1000)
        if code==5:diagnostic['center_spread']=result.spread
        if code!=1:return None,diagnostic
        if result.family not in [1,2]:raise RuntimeError('Native frame accepted without a geometry family')
        family='circle' if result.family==1 else 'ellipse';point=[result.x,result.y]
        ellipse=dict(center=point,diameters=[result.diameter0,result.diameter1],angle_deg=result.angle_deg)
        candidate=dict(center=point,support_ring_radius=result.radius,coverage=result.coverage,radial_residual_p95=result.p95,
            score=result.score,maximum_angular_gap_deg=result.gap)
        if family=='circle':candidate.update(condition=result.condition,final_condition=result.final_condition)
        else:candidate.update(ellipse=ellipse,median_outward_contrast=result.contrast,center_information_condition=result.final_condition,
            unit_edge_noise_center_scale_px=result.unit_scale,normal_balance_condition=result.normal_condition)
        fit=dict(center=point,ellipse=ellipse,candidates=[candidate],geometry_family=family,
                 center_source='provisional_scale_guided_'+family,measurement_valid=False,radius_status='unresolved',
                 milliseconds=diagnostic['milliseconds'],native_backend='native_frame_v4')
        return fit,diagnostic
