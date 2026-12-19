"""Explicit, epoch-scoped software horizontal reference; no actuator access."""
import math


class ControllerPitchReference:
    def __init__(self, reference, *, nominal_sign):
        if reference.get('schema') != 'aim-cboard-user-horizontal-reference-v1':
            raise ValueError('Unsupported horizontal-reference schema')
        zero=reference['reference_reported_angle_rad']
        if isinstance(zero,bool) or not isinstance(zero,(int,float)) or not math.isfinite(zero):
            raise ValueError('Finite reported angle at horizontal required')
        calibrated_sign=reference.get('signed_scale')
        if nominal_sign not in (-1,1) or isinstance(nominal_sign,bool):
            raise ValueError('Explicit nominal sign required')
        if calibrated_sign is not None and (isinstance(calibrated_sign,bool) or calibrated_sign not in (-1,1)):
            raise ValueError('Invalid calibrated sign')
        self.zero=float(zero)
        self.sign=calibrated_sign if calibrated_sign is not None else nominal_sign
        self.reference=reference

    def estimate(self, reported_angle_rad, *, reference_epoch_confirmed):
        out=dict(estimate_available=False,theta_rad=None,beta_rad=None,
                 pitch_calibrated_valid=False,reference_reported_angle_rad=self.zero,
                 applied_sign=self.sign,sign_qualified=self.reference.get('signed_scale') is not None)
        if reference_epoch_confirmed is not True:
            return out | dict(reason='controller epoch/reference continuity unconfirmed')
        if isinstance(reported_angle_rad,bool) or not isinstance(reported_angle_rad,(int,float)) or not math.isfinite(reported_angle_rad):
            return out | dict(reason='missing or invalid current controller angle')
        theta=self.sign*(reported_angle_rad-self.zero)
        reason=('user-horizontal software reference with identified pitch direction; precision calibration pending'
                if out['sign_qualified'] else 'user-horizontal software reference, physical sign qualification pending')
        return out | dict(estimate_available=True,theta_rad=theta,beta_rad=theta+math.pi/2,reason=reason)
