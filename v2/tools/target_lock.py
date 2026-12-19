"""Target identity continuity, separate from subpixel center measurement.

COARSE is a current detector observation, COAST is explicitly prediction only.
Neither state provides a precise center or a qualified angle. Ambiguity is not
resolved by confidence ranking. Thresholds are provisional pixel association
limits, not measured physical motion bounds.
"""
import numpy as np


class TargetLock:
    def __init__(self, acquire_hits=3, max_coast_s=.12, max_gap_s=.2):
        if acquire_hits<1 or not 0<max_coast_s<=max_gap_s:raise ValueError('Invalid lock limits')
        self.acquire_hits=acquire_hits;self.max_coast_s=max_coast_s;self.max_gap_s=max_gap_s
        self.last_t=None;self.observed_t=None;self.center=None;self.velocity=np.zeros(2)
        self.diameter=80.;self.hits=0;self.locked=False

    def step(self,t,candidates,fine_center=None,geometry_known=True):
        if not np.isfinite(t) or self.last_t is not None and t<=self.last_t:raise ValueError('Strictly increasing finite timestamps required')
        self.last_t=t
        if fine_center is not None and (np.asarray(fine_center).shape!=(2,) or not np.isfinite(fine_center).all()):raise ValueError('Invalid fine center')
        for c in candidates:
            if np.asarray(c['center']).shape!=(2,) or not np.isfinite(c['center']).all() or not np.isfinite(c['box']).all():raise ValueError('Invalid coarse proposal')
        age=t-self.observed_t if self.observed_t is not None else float('inf')
        recent=self.center is not None and age<=self.max_gap_s
        predicted=self.center+self.velocity*min(age,self.max_gap_s) if recent else None
        eligible=[c for c in candidates if c['confidence']>=.35]
        if fine_center is not None:
            eligible=[c for c in eligible if np.linalg.norm(np.asarray(c['center'])-fine_center)<=12]
        if recent:
            eligible=[c for c in eligible if np.linalg.norm(np.asarray(c['center'])-predicted)<=max(25.,2*self.diameter)]
        elif fine_center is None and not geometry_known:
            eligible=[]
        chosen=eligible[0] if len(eligible)==1 else None
        reason='unique_current_detection' if chosen else ('ambiguous_current_detections' if len(eligible)>1 else 'no_associated_current_detection')
        if chosen is None and len(eligible)>1 and recent and self.locked:
            # Associate by an isolated innovation minimum, never detector score.
            # The narrow inner gate and runner-up margin both have to hold;
            # two nearby plausible objects remain ambiguous.
            distances=sorted([(float(np.linalg.norm(np.asarray(c['center'])-predicted)),j) for j,c in enumerate(eligible)])
            if distances[0][0]<=.2*self.diameter and distances[1][0]-distances[0][0]>=.15*self.diameter:
                chosen=eligible[distances[0][1]];reason='unique_motion_consistent_current_detection'
        if chosen is not None:
            point=np.asarray(chosen['center'],float)
            if recent:
                instant=(point-self.center)/age
                self.velocity=.65*self.velocity+.35*instant
                self.hits+=1
            else:self.velocity[:]=0;self.hits=1;self.locked=False
            self.center=point;self.observed_t=t
            box=chosen['box'];self.diameter=float((box[2]-box[0]+box[3]-box[1])/2)
            self.locked=self.locked or fine_center is not None or self.hits>=self.acquire_hits
            state=('FINE' if fine_center is not None else 'COARSE') if self.locked else 'ACQUIRING'
            return dict(state=state,target_locked=self.locked,current_target_observed=True,
                precise_center_available=fine_center is not None,coarse_center=point.tolist(),
                precise_center=fine_center, predicted_center=None,observation_age_s=0.,reason=reason,
                measurement_valid=False,angle_valid=False)
        self.hits=0
        coasting=self.locked and age<=self.max_coast_s
        if not coasting:self.locked=False
        return dict(state='COAST' if coasting else 'LOST',target_locked=False,
            current_target_observed=False,precise_center_available=False,coarse_center=None,precise_center=None,
            predicted_center=predicted.tolist() if coasting else None,
            observation_age_s=age if np.isfinite(age) else None,reason=reason,measurement_valid=False,angle_valid=False)
