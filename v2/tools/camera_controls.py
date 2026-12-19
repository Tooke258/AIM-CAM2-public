"""Keep constructor channel rate separate from the SDK exposure-derived fps cache."""
import math


def configure_capture(cam, fps, exposure_us=None, gain=None):
    if exposure_us is not None:
        cam.exposure(exposure_us)
        cam.gain(gain)
    # On this SC850SL runtime set_fps() rewrites exposure instead of changing
    # channel cadence. Set the rate in Camera(..., fps=...) and never call that
    # setter here. exposure() still changes the fps getter cache; ignore it.
    if exposure_us is not None or fps != 60:
        cam.skip_frames(15)
    if exposure_us is not None:
        actual_exposure, actual_gain = cam.exposure(), cam.gain()
        if not math.isfinite(actual_exposure) or abs(actual_exposure-exposure_us)>max(100,exposure_us*.01):
            raise RuntimeError(('Exposure readback mismatch',actual_exposure,exposure_us))
        # SC850SL SDK gain(value) writes nAGain; gain() reads nSysTotalGain.
        # Record both quantities instead of claiming an equality verification.
        if not math.isfinite(actual_gain) or actual_gain<=0:
            raise RuntimeError(('Invalid system gain readback',actual_gain))
        return dict(exposure_us_requested=exposure_us,exposure_us_reported=actual_exposure,
                    analog_gain_requested=gain,system_total_gain_reported=actual_gain,
                    exposure_readback_verified=True,analog_gain_equality_verified=False)
    return dict(exposure_us_requested=None,analog_gain_requested=None,exposure_readback_verified=False,
                analog_gain_equality_verified=False)
