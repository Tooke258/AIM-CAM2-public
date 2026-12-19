"""Experimental near-axis glint association with explicit unresolved identity.

Current detector boxes are support, not center measurements. A retained box can
only seed a bounded fresh-pixel search. No old centroid fills a missing output.
Near-axis geometry is an installation prior, not proof of light-source identity.
This module is opt-in; the deployed V3 and frozen App are unchanged.
"""
from dataclasses import dataclass
import math

from direct_white_glint import DirectGlintConfig, detect_direct_glint
from glint_priority_tracker import GlintPriorityTracker,GlintPriorityConfig


@dataclass(frozen=True)
class GlintIdentityConfig:
    minimum_yolo_confidence: float = .35
    continuation_yolo_confidence: float = .20
    maximum_box_age_s: float = .10
    maximum_box_lag: int = 2
    nominal_frame_interval_s: float = 1/30
    maximum_speed_px_s: float = 2500.
    box_motion_slack_px: float = 12.
    central_radius_fraction: float = .28
    geometry_scale: float = .15
    score_margin: float = .35
    area_score_weight: float = .25
    maximum_score: float = 3.
    minimum_relative_area: float = .25
    maximum_relative_area: float = 4.
    maximum_identity_offset_change: float = .12
    prototype_lifetime_s: float = .5
    acquire_hits: int = 3
    use_history: bool = True

    def __post_init__(self):
        positive = ('maximum_box_age_s', 'nominal_frame_interval_s', 'maximum_speed_px_s',
                    'box_motion_slack_px', 'central_radius_fraction', 'geometry_scale',
                    'score_margin', 'area_score_weight', 'maximum_score', 'minimum_relative_area',
                    'maximum_relative_area', 'maximum_identity_offset_change', 'prototype_lifetime_s')
        if any(not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError('Positive finite identity limits required')
        if not 0 < self.minimum_yolo_confidence <= 1 or not self.minimum_relative_area < 1 < self.maximum_relative_area:
            raise ValueError('Invalid confidence/area limits')
        if not 0 < self.continuation_yolo_confidence <= self.minimum_yolo_confidence:
            raise ValueError('Invalid continuation confidence')
        if self.central_radius_fraction > .5 or self.prototype_lifetime_s < self.maximum_box_age_s:
            raise ValueError('Invalid identity geometry/lifetime')
        if type(self.maximum_box_lag) is not int or self.maximum_box_lag < 0 or type(self.acquire_hits) is not int or self.acquire_hits < 1:
            raise ValueError('Invalid identity frame/hit limits')
        if type(self.use_history) is not bool:
            raise ValueError('History mode must be explicit boolean')


class GlintIdentityTracker:
    def __init__(self, corridor, config=None, detector_config=None, detector=detect_direct_glint):
        if (len(corridor) != 4 or any(type(v) is not int for v in corridor)
                or min(corridor[:2]) < 0 or corridor[2] <= corridor[0] or corridor[3] <= corridor[1]):
            raise ValueError('Integer corridor required')
        self.corridor = list(corridor)
        self.config = config or GlintIdentityConfig()
        self.detector_config = detector_config or DirectGlintConfig(maximum_area=256, minimum_mean_excess=12.)
        self.detector = detector
        self.last_frame = self.last_pts = self.box = self.box_frame = self.box_pts = None
        self.box_velocity = [0., 0.]
        self.trusted_box_frame = None
        self.profile = self.profile_pts = self.last_observation_pts = None
        self.hits = self.epoch = 0

    def step(self, image, frame_id, read_ns, proposal=None):
        if type(frame_id) is not int or frame_id < 0 or type(read_ns) is not int or read_ns < 0:
            raise ValueError('Nonnegative frame/time required')
        if self.last_frame is not None and (frame_id <= self.last_frame or read_ns <= self.last_pts):
            raise ValueError('Strictly increasing frame/time required')
        self.last_frame, self.last_pts = frame_id, read_ns
        c = self.config
        result = dict(frame=frame_id, pts=read_ns, raw_glint_center=None, selected=None,
            current_observed=False, prediction_used=False, measurement_valid=False, angle_valid=False,
            ball_identity_qualified=False, light_identity_qualified=False, state='LOST', stage='NONE',
            reason='no_fresh_ball_support', searches=[], identity_epoch=self.epoch,
            identity_prior='near optical axis, uncalibrated', proposal_status='empty',
            identity_candidates=[], confidence_margin=None)
        # A long gap ends continuity; reacquisition starts a new, unqualified epoch.
        if self.profile_pts is not None and (read_ns-self.profile_pts)/1e9 > c.prototype_lifetime_s:
            self.profile = self.profile_pts = None
            self.hits = 0
        prior = self._hint(frame_id, read_ns)
        boxes = [];weak_boxes=[];weak_continuation=False
        if proposal is not None:
            f, p = proposal.get('frame'), proposal.get('pts')
            if type(f) is not int or type(p) is not int or f < 0 or p < 0:
                result['proposal_status'] = 'invalid_source'
            elif f > frame_id or p > read_ns:
                result['proposal_status'] = 'future'
            elif (f == frame_id) != (p == read_ns):
                result['proposal_status'] = 'frame_time_mismatch'
            elif proposal.get('error') or proposal.get('truncated'):
                result['proposal_status'] = 'invalid_result'
            elif frame_id-f > c.maximum_box_lag or (read_ns-p)/1e9 > c.maximum_box_age_s:
                result['proposal_status'] = 'stale'
            elif f != frame_id:
                # Current-box experiment deliberately does not extrapolate old NPU
                # coordinates as if they were a current, calibrated sphere center.
                result['proposal_status'] = 'old_box_not_consumed'
            else:
                result['proposal_status'] = 'current'
                for item in proposal.get('candidates', []):
                    b, score = item.get('box'), item.get('confidence', 0.)
                    if (not isinstance(b, (list, tuple)) or len(b) != 4
                            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)
                            or not isinstance(score, (int, float)) or not math.isfinite(score)
                            or score < c.continuation_yolo_confidence or b[2] <= b[0] or b[3] <= b[1]):
                        continue
                    center = [(b[0]+b[2])/2, (b[1]+b[3])/2]
                    x0,y0,x1,y1 = self.corridor
                    if not x0 <= center[0] < x1 or not y0 <= center[1] < y1:
                        continue
                    if prior is not None:
                        pc = [(prior[0]+prior[2])/2, (prior[1]+prior[3])/2]
                        dt = max((read_ns-self.box_pts)/1e9, (frame_id-self.box_frame)*c.nominal_frame_interval_s)
                        if math.dist(pc, center) > c.maximum_speed_px_s*dt+c.box_motion_slack_px:
                            continue
                    if score >= c.minimum_yolo_confidence:
                        boxes.append(list(b))
                    elif prior is not None and self.trusted_box_frame is not None and frame_id-self.trusted_box_frame<=c.maximum_box_lag:
                        pw,ph=prior[2]-prior[0],prior[3]-prior[1]
                        bw,bh=b[2]-b[0],b[3]-b[1]
                        if (.65<=bw/pw<=1.5 and .65<=bh/ph<=1.5
                                and math.dist(pc,center)<=.5*min(pw,ph)):
                            weak_boxes.append(list(b))
                if not boxes and weak_boxes:
                    boxes=weak_boxes;weak_continuation=True
                    result['proposal_status']='weak_current_continuation'
        # NMS duplicates represent one support region, not independent identities.
        unique = []
        for b in boxes:
            if not any(self._iou(b, v) > .7 for v in unique):
                unique.append(b)
        if len(unique) > 1:
            if prior is not None:
                pc=[(prior[0]+prior[2])/2,(prior[1]+prior[3])/2]
                ordered=sorted(unique,key=lambda b:math.dist(pc,[(b[0]+b[2])/2,(b[1]+b[3])/2]))
                distances=[math.dist(pc,[(b[0]+b[2])/2,(b[1]+b[3])/2]) for b in ordered[:2]]
                if distances[1]-distances[0] >= .2*min(prior[2]-prior[0],prior[3]-prior[1]):
                    unique=ordered[:1]
                    result['support_association']='isolated_nearest_predicted_box'
            if len(unique)>1:
                self.hits = 0
                return dict(result, state='AMBIGUOUS', reason='ambiguous_ball_support')
        if unique:
            b = unique[0]
            if self.box is not None:
                dt = max((read_ns-self.box_pts)/1e9, (frame_id-self.box_frame)*c.nominal_frame_interval_s)
                self.box_velocity = [((b[a]+b[a+2])-(self.box[a]+self.box[a+2]))/(2*dt) for a in (0,1)]
                speed = math.hypot(*self.box_velocity)
                if speed > c.maximum_speed_px_s:
                    self.box_velocity = [v*c.maximum_speed_px_s/speed for v in self.box_velocity]
            self.box, self.box_frame, self.box_pts = b, frame_id, read_ns
            if not weak_continuation:self.trusted_box_frame=frame_id
            support, stage = b, 'CURRENT_BALL_BOX'
        elif prior is not None:
            support, stage = prior, 'PREDICTED_BOX_FRESH_PIXELS'
        else:
            self.hits = 0
            return result
        result.update(stage=stage, support_box=list(support), support_source_frame=self.box_frame,
                      support_source_age_s=(read_ns-self.box_pts)/1e9)
        x0,y0,x1,y1 = self.corridor
        rect = [max(x0, math.floor(support[0])), max(y0, math.floor(support[1])),
                min(x1, math.ceil(support[2])), min(y1, math.ceil(support[3]))]
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            self.hits = 0
            return dict(result, reason='ball_support_outside_corridor')
        detected = self.detector(image, rect, self.detector_config)
        result['searches'] = [dict(stage=stage, rect=rect, reason=detected['reason'], candidates=detected['candidates'])]
        bw,bh = support[2]-support[0], support[3]-support[1]
        center = [(support[0]+support[2])/2, (support[1]+support[3])/2]
        ranked = []
        for item in detected['candidates']:
            offset = [(item['center'][0]-center[0])/bw, (item['center'][1]-center[1])/bh]
            area = item['area_px']/(bw*bh)
            record = dict(candidate=item, normalized_offset=offset, normalized_area=area, accepted=False)
            if math.hypot(*offset) > c.central_radius_fraction:
                record['rejection'] = 'off_axis_candidate'
            else:
                score = math.hypot(*offset)/c.geometry_scale + .15*math.log(max(1.,item['axis_ratio']))
                if self.profile is not None and c.use_history:
                    relative = area/self.profile['area']
                    record['relative_area'] = relative
                    if math.dist(offset,self.profile['offset']) > c.maximum_identity_offset_change:
                        record['rejection'] = 'identity_offset_discontinuity'
                    elif not c.minimum_relative_area <= relative <= c.maximum_relative_area:
                        record['rejection'] = 'identity_area_discontinuity'
                    else:
                        score += .5*math.dist(offset,self.profile['offset'])/c.geometry_scale + .25*abs(math.log(relative))
                if 'rejection' not in record:
                    record['score'] = score
                    ranked.append(record)
            result['identity_candidates'].append(record)
        # Only compare areas AFTER geometry/identity rejection. A large off-axis
        # room reflection cannot gain a score advantage over the primary.
        if ranked:
            largest=max(r['normalized_area'] for r in ranked)
            for record in ranked:
                record['score']+=c.area_score_weight*math.log(largest/record['normalized_area'])
        ranked.sort(key=lambda r:r['score'])
        if not ranked:
            self.hits = 0
            return dict(result, state='AMBIGUOUS' if detected['candidates'] else 'LOST',
                        reason='no_identity_supported_component')
        best = ranked[0]
        gap = ranked[1]['score']-best['score'] if len(ranked)>1 else None
        result['confidence_margin'] = gap
        if best['score'] > c.maximum_score or gap is not None and gap < c.score_margin:
            self.hits = 0
            return dict(result, state='AMBIGUOUS', reason='ambiguous_light_identity')
        best['accepted'] = True
        selected = best['candidate']
        if self.profile is None:
            self.epoch += 1
            self.profile = dict(offset=list(best['normalized_offset']),area=best['normalized_area'])
        elif c.use_history:
            # Small bounded adaptation; do not let brightness domination select
            # a new prototype. Every update follows the identity/margin gates.
            self.profile['offset'] = [.97*a+.03*b for a,b in zip(self.profile['offset'],best['normalized_offset'])]
            self.profile['area'] = .97*self.profile['area']+.03*best['normalized_area']
        consecutive = self.last_observation_pts is not None and (read_ns-self.last_observation_pts)/1e9 <= c.maximum_box_age_s
        self.hits = self.hits+1 if consecutive else 1
        self.last_observation_pts = self.profile_pts = read_ns
        return dict(result, raw_glint_center=list(selected['center']), selected=selected, current_observed=True,
                    state='TRACKING' if self.hits >= c.acquire_hits else 'ACQUIRING', reason='current_identity_supported_glint',
                    identity_epoch=self.epoch, identity_profile=dict(self.profile))

    def _hint(self, frame, pts):
        c = self.config
        if self.box is None or frame-self.box_frame > c.maximum_box_lag or (pts-self.box_pts)/1e9 > c.maximum_box_age_s:
            return None
        age = (pts-self.box_pts)/1e9
        return [p+self.box_velocity[i%2]*age for i,p in enumerate(self.box)]

    @staticmethod
    def _iou(a,b):
        w=max(0.,min(a[2],b[2])-max(a[0],b[0]));h=max(0.,min(a[3],b[3])-max(a[1],b[1]))
        inter=w*h
        return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


class GlintIdentityGuard:
    """Diagnostic policy: prefer separated near-axis evidence; expose uncertainty.

    Retained V3 points are explicitly UNRESOLVED candidates, never qualified
    active-light observations. This policy does not claim to identify a lamp
    from white pixels when the observation is inherently ambiguous.
    """
    def __init__(self,corridor,nominal_frame_interval_s=1/30):
        self.config=GlintIdentityConfig(use_history=False,nominal_frame_interval_s=nominal_frame_interval_s)
        self.geometry=GlintIdentityTracker(corridor,config=self.config)
        self.base=GlintPriorityTracker(corridor,config=GlintPriorityConfig(nominal_frame_interval_s=nominal_frame_interval_s))

    def step(self,image,frame_id,read_ns,proposal=None):
        lookup=(lambda *_:dict(status='exact_cached',result=proposal)) if proposal is not None else None
        baseline=self.base.step(image,frame_id,read_ns,async_yolo=lookup)
        geometry=self.geometry.step(image,frame_id,read_ns,proposal)
        common=dict(geometry_evidence=geometry,baseline_evidence=baseline,
                    identity_epoch=geometry['identity_epoch'],
                    measurement_valid=False,angle_valid=False,ball_identity_qualified=False,
                    light_identity_qualified=False,prediction_used=False)
        if geometry['current_observed']:
            return dict(geometry,**common,identity_status='near_axis_supported',
                        stage='IDENTITY_GEOMETRY',reason='current_near_axis_supported_glint',
                        output_type='near_axis_bright_component_candidate')
        if baseline['current_observed']:
            # A point is kept for research continuity, with an explicit output
            # type that an active-light-only consumer MUST reject.
            return dict(baseline,**common,identity_status='unresolved',
                        state='IDENTITY_UNRESOLVED',stage='V3_CANDIDATE_ONLY',
                        reason='identity_unresolved:'+geometry['reason'],
                        output_type='unresolved_bright_component',support_box=geometry.get('support_box'))
        return dict(geometry,**common,identity_status='missing',output_type='missing')
