"""Experimental glint-first hierarchy. History defines search, never a measurement.

An optional nonblocking NPU cache is consulted after local search fails. Older
boxes locate a fresh pixel search; they never supply a current measurement.
The legacy same-frame synchronous callback remains available after full search.
Opt-in direct_yolo returns separately typed, source-timestamped box centers and
never runs a broad scan. They are not current glint measurements.
No device, camera, NPU or network side effects occur on import.
"""
from dataclasses import dataclass
import math
from direct_white_glint import DirectGlintConfig, detect_direct_glint


@dataclass(frozen=True)
class GlintPriorityConfig:
    local_half_width: int = 48
    local_half_height: int = 24
    local_max_age_s: float = .25
    maximum_speed_px_s: float = 2500.
    motion_slack_px: float = 8.
    nearest_margin_px: float = 3.
    coast_s: float = .12
    acquire_hits: int = 3
    minimum_yolo_confidence: float = .35
    nominal_frame_interval_s: float = 1/30
    maximum_async_age_s: float = .1
    maximum_async_frame_lag: int = 2
    recovery_policy: str = 'full_search'

    def __post_init__(self):
        if self.recovery_policy not in ('full_search','direct_yolo'):raise ValueError('Unknown recovery policy')
        if min(self.local_half_width, self.local_half_height) < 4 or self.acquire_hits < 1:
            raise ValueError('Invalid search/acquisition limits')
        for value in [self.local_max_age_s, self.maximum_speed_px_s, self.motion_slack_px,
                      self.nearest_margin_px, self.coast_s, self.nominal_frame_interval_s, self.maximum_async_age_s]:
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid finite tracking limits')
        if self.coast_s > self.local_max_age_s or not 0 < self.minimum_yolo_confidence <= 1:
            raise ValueError('Invalid coast/YOLO limits')
        if type(self.maximum_async_frame_lag) is not int or self.maximum_async_frame_lag<0:
            raise ValueError('Invalid asynchronous frame lag')


class GlintPriorityTracker:
    def __init__(self, corridor, detector_config=None, config=None, detector=detect_direct_glint,coarse_filter=None):
        if len(corridor) != 4 or any(type(v) is not int for v in corridor):
            raise ValueError('Integer corridor required')
        if min(corridor[:2]) < 0 or corridor[2] <= corridor[0] or corridor[3] <= corridor[1]:
            raise ValueError('Invalid corridor')
        self.corridor = list(corridor)
        self.detector_config = detector_config or DirectGlintConfig(maximum_area=256, minimum_mean_excess=12.)
        self.config = config or GlintPriorityConfig()
        self.detector = detector
        self.last_frame = self.last_pts = self.observed_pts = self.point = self.selected = None
        self.observed_frame = None
        self.velocity = [0., 0.]
        self.hits = 0
        self.locked = False
        self.coarse_search_hint=None;self.coarse_filter=coarse_filter

    def rebase_frame_sequence(self, next_frame_id=0):
        """Rebase only local history numbering after unexported warmup.

        Timestamps/points/velocity/lock are untouched. The next step still
        requires a fresh image and increasing read time. Do not use with an
        asynchronous cache from the old sequence; warmup must not submit NPU
        requests in that sequence. Private history IDs may become negative.
        """
        if type(next_frame_id) is not int or next_frame_id<0:
            raise ValueError('Nonnegative next frame required')
        if self.last_frame is None:return 0
        offset=next_frame_id-1-self.last_frame
        self.last_frame+=offset
        if self.observed_frame is not None:self.observed_frame+=offset
        return offset

    def step(self, frame, frame_id, read_ns, yolo=None, async_yolo=None):
        if type(frame_id) is not int or frame_id < 0 or type(read_ns) is not int or read_ns < 0:
            raise ValueError('Nonnegative integer frame/time required')
        if self.last_frame is not None and (frame_id <= self.last_frame or read_ns <= self.last_pts):
            raise ValueError('Strictly increasing frame/time required')
        self.last_frame, self.last_pts = frame_id, read_ns
        cfg = self.config
        age = (read_ns-self.observed_pts)/1e9 if self.observed_pts is not None else None
        recent = age is not None and age <= cfg.local_max_age_s
        predicted = [p+v*age for p,v in zip(self.point,self.velocity)] if recent else None
        # Read-return times can bunch after slow processing. This is only a
        # conservative spatial/search-velocity heuristic; timestamps themselves
        # stay untouched and this is not an inferred exposure interval.
        motion_interval = max(age,(frame_id-self.observed_frame)*cfg.nominal_frame_interval_s) if recent else None
        audit = []
        called = False
        provider_error = None
        last_reason = 'no_direct_white_component'
        async_audit=dict(status='not_needed',used=False,source_frame=None,source_pts=None)
        async_probed=set()

        def motion_ok(c):
            return not recent or math.dist(self.point,c['center']) <= cfg.maximum_speed_px_s*motion_interval+cfg.motion_slack_px

        def scan(rect, stage):
            result = self.detector(frame,rect,self.detector_config)
            audit.append(dict(stage=stage,rect=list(rect),reason=result['reason'],candidates=result['candidates']))
            return result

        def accept(c, stage,reacquired=False):
            if recent and not reacquired:
                instant = [(p-q)/motion_interval for p,q in zip(c['center'],self.point)]
                speed = math.hypot(*instant)
                if speed > cfg.maximum_speed_px_s:
                    instant = [v*cfg.maximum_speed_px_s/speed for v in instant]
                self.velocity = [.65*a+.35*b for a,b in zip(self.velocity,instant)]
                self.hits += 1
            else:
                self.velocity = [0.,0.]
                self.hits = 1
                self.locked = False
            self.locked = self.locked or self.hits>=cfg.acquire_hits
            self.point, self.selected = list(c['center']), c
            self.observed_pts = read_ns
            self.observed_frame = frame_id
            return dict(frame=frame_id,pts=read_ns,raw_glint_center=list(self.point),current_observed=True,
                state='TRACKING' if self.locked else 'ACQUIRING',stage=stage,reason='current_glint',
                selected=c,searches=audit,yolo_called=called,yolo_error=provider_error,
                prediction_used=False,predicted_search_center=predicted,observation_age_s=0.,
                motion_gate_interval_s=motion_interval,
                async_yolo=dict(async_audit),
                measurement_valid=False,angle_valid=False,ball_identity_qualified=False)

        def probe_boxes(response,stage,padding=0):
            identities={}
            for c in response.get('candidates',[]):
                box=c.get('box',[]);score=c.get('confidence',0.)
                if not math.isfinite(score) or score<cfg.minimum_yolo_confidence:
                    continue
                if len(box)!=4 or not all(math.isfinite(v) for v in box):
                    continue
                rect=[max(self.corridor[0],math.floor(box[0]-padding)),max(self.corridor[1],math.floor(box[1]-padding)),
                      min(self.corridor[2],math.ceil(box[2]+padding)),min(self.corridor[3],math.ceil(box[3]+padding))]
                if rect[2]<=rect[0] or rect[3]<=rect[1]:continue
                probe=scan(rect,stage)
                if probe['center'] is None or not motion_ok(probe['selected']):continue
                selected=probe['selected']
                key=(*selected['box'],selected['area_px'],selected['peak'],round(selected['mass'],6))
                identities[key]=selected
            return identities

        def cached_assist():
            if async_yolo is None:return None
            snapshot=async_yolo(frame_id,read_ns)
            async_audit['status']=snapshot.get('status','empty')
            response=snapshot.get('result')
            if response is None:return None
            f,p=response.get('frame'),response.get('pts')
            if type(f) is not int or type(p) is not int:
                async_audit['status']='invalid_source';return None
            lag,elapsed=frame_id-f,(read_ns-p)/1e9
            if lag<0 or elapsed<0:
                async_audit['status']='future';return None
            if lag==0 and elapsed!=0:
                async_audit['status']='frame_mismatch';return None
            if lag>cfg.maximum_async_frame_lag or elapsed>cfg.maximum_async_age_s:
                async_audit['status']='stale';return None
            if response.get('error') or response.get('truncated'):
                async_audit['status']='invalid_result';return None
            key=(f,p)
            if key in async_probed:return None
            async_probed.add(key)
            exact=lag==0
            padding=0 if exact else cfg.motion_slack_px+cfg.maximum_speed_px_s*max(elapsed,lag*cfg.nominal_frame_interval_s)
            stage='ASYNC_YOLO_EXACT' if exact else 'ASYNC_YOLO_HINT'
            async_audit.update(status='exact' if exact else 'hint',source_frame=f,source_pts=p,
                               frame_lag=lag,source_age_s=elapsed,search_padding_px=padding)
            identities=probe_boxes(response,stage,padding)
            if len(identities)==1:
                async_audit['used']=True
                return accept(next(iter(identities.values())),stage)
            return None

        hint=self.coarse_search_hint if cfg.recovery_policy=='direct_yolo' else None
        hint_recent=hint is not None and 0<frame_id-hint['source_frame_id']<=cfg.maximum_async_frame_lag and 0<(read_ns-hint['source_read_ns'])/1e9<=cfg.maximum_async_age_s
        if recent or hint_recent:
            x,y = hint['pixel_roi'] if hint_recent else predicted
            x0,y0,x1,y1 = self.corridor
            local = [max(x0,math.floor(x-cfg.local_half_width)),max(y0,math.floor(y-cfg.local_half_height)),
                     min(x1,math.ceil(x+cfg.local_half_width+1)),min(y1,math.ceil(y+cfg.local_half_height+1))]
            if local[2]>local[0] and local[3]>local[1]:
                result = scan(local,'LOCAL_YOLO_SEED' if hint_recent else 'LOCAL')
                if hint_recent:
                    if result['center'] is not None:
                        self.coarse_search_hint=None
                        return accept(result['selected'],'LOCAL_YOLO_SEED',reacquired=True)
                # The dominant component can change with illumination. Associate
                # by an isolated nearest innovation and broad support continuity.
                eligible = [c for c in result['candidates'] if not hint_recent and motion_ok(c) and
                            c['mass'] >= .15*self.selected['mass'] and
                            .2 <= c['area_px']/self.selected['area_px'] <= 5]
                ordered = sorted(eligible,key=lambda c:math.dist(c['center'],predicted))
                if ordered and (len(ordered)==1 or math.dist(ordered[1]['center'],predicted)-math.dist(ordered[0]['center'],predicted)>=cfg.nearest_margin_px):
                    return accept(ordered[0],'LOCAL')
                last_reason = 'ambiguous_local_glints' if ordered else result['reason']

        if cfg.recovery_policy=='direct_yolo':
            from direct_yolo_fallback import select_coarse
            snapshot=async_yolo(frame_id,read_ns) if async_yolo is not None else dict(status='empty',result=None)
            coarse,status=select_coarse(snapshot,frame_id,read_ns,self.corridor,cfg,self.coarse_filter)
            async_audit.update(status=status,used=coarse is not None)
            self.hits=0;self.locked=False
            if coarse is not None:
                self.coarse_search_hint=coarse
                async_audit.update(source_frame=coarse['source_frame_id'],source_pts=coarse['source_read_ns'])
                return dict(frame=frame_id,pts=read_ns,raw_glint_center=None,current_observed=False,state='COARSE',
                    stage='YOLO_COARSE',reason='yolo_box_center_fallback',coarse_observation=coarse,
                    selected=None,searches=audit,yolo_called=False,yolo_error=None,prediction_used=False,
                    predicted_search_center=predicted,observation_age_s=coarse['source_age_at_current_read_ms']/1000,
                    motion_gate_interval_s=motion_interval,async_yolo=async_audit,
                    measurement_valid=False,angle_valid=False,ball_identity_qualified=False)
            self.coarse_search_hint=None
            return dict(frame=frame_id,pts=read_ns,raw_glint_center=None,current_observed=False,state='LOST',
                stage='NONE',reason=status,coarse_observation=None,selected=None,searches=audit,
                yolo_called=False,yolo_error=None,prediction_used=False,predicted_search_center=predicted,
                observation_age_s=age,motion_gate_interval_s=motion_interval,async_yolo=async_audit,
                measurement_valid=False,angle_valid=False,ball_identity_qualified=False)

        cached=cached_assist()
        if cached is not None:return cached
        full = scan(self.corridor,'CORRIDOR')
        if full['center'] is not None and motion_ok(full['selected']):
            return accept(full['selected'],'CORRIDOR')
        last_reason = full['reason'] if full['center'] is None else 'direct_motion_rejected'
        # Inference can finish while the full-region scan runs. Recheck once,
        # without waiting or rescanning the same cached source twice.
        cached=cached_assist()
        if cached is not None:return cached

        if yolo is not None:
            called = True
            response = yolo(frame,frame_id,read_ns)
            if response.get('frame') != frame_id or response.get('pts') != read_ns:
                provider_error = 'yolo_frame_mismatch'
            else:
                identities=probe_boxes(response,'YOLO_ASSIST')
                if len(identities)==1:
                    return accept(next(iter(identities.values())),'YOLO_ASSIST')
                last_reason='ambiguous_yolo_glints' if len(identities)>1 else 'no_yolo_supported_glint'

        self.hits=0
        coasting = self.locked and age is not None and age<=cfg.coast_s
        if not coasting:
            self.locked = False
        return dict(frame=frame_id,pts=read_ns,raw_glint_center=None,current_observed=False,
            state='COAST' if coasting else 'LOST',stage='NONE',
            reason=provider_error or last_reason,selected=None,searches=audit,yolo_called=called,yolo_error=provider_error,
            prediction_used=False,predicted_search_center=predicted,observation_age_s=age,
            motion_gate_interval_s=motion_interval,
            async_yolo=dict(async_audit),
            measurement_valid=False,angle_valid=False,ball_identity_qualified=False)
