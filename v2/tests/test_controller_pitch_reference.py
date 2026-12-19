from pathlib import Path
import sys,json,math,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from controller_pitch_reference import ControllerPitchReference


class PitchReferenceTests(unittest.TestCase):
    def reference(self):
        reference=json.loads((Path(__file__).resolve().parents[1]/'configs/cboard-horizontal-reference-20261203.json').read_text())
        return reference | dict(signed_scale=None)

    def test_current_reference_is_zero_for_both_signs(self):
        for sign in (-1,1):
            model=ControllerPitchReference(self.reference(),nominal_sign=sign)
            out=model.estimate(-.037,reference_epoch_confirmed=True)
            self.assertEqual(out['theta_rad'],0)
            self.assertEqual(out['beta_rad'],math.pi/2)
            self.assertFalse(out['pitch_calibrated_valid'])

    def test_reference_is_subtracted_before_sign(self):
        for sign in (-1,1):
            out=ControllerPitchReference(self.reference(),nominal_sign=sign).estimate(-.027,reference_epoch_confirmed=True)
            self.assertAlmostEqual(out['theta_rad'],sign*.01)

    def test_identified_sign_overrides_nominal_sign_without_qualifying_pitch(self):
        model=ControllerPitchReference(self.reference() | dict(signed_scale=-1),nominal_sign=1)
        out=model.estimate(-.027,reference_epoch_confirmed=True)
        self.assertAlmostEqual(out['theta_rad'],-.01)
        self.assertTrue(out['sign_qualified'])
        self.assertFalse(out['pitch_calibrated_valid'])

    def test_invalid_identified_sign_rejected(self):
        for sign in (True,0,2):
            with self.assertRaises(ValueError):
                ControllerPitchReference(self.reference() | dict(signed_scale=sign),nominal_sign=1)

    def test_unknown_epoch_or_missing_angle_does_not_fabricate_zero(self):
        model=ControllerPitchReference(self.reference(),nominal_sign=1)
        for v in (None,float('nan'),float('inf'),True):
            self.assertFalse(model.estimate(v,reference_epoch_confirmed=True)['estimate_available'])
        self.assertFalse(model.estimate(-.037,reference_epoch_confirmed=False)['estimate_available'])


if __name__=='__main__':unittest.main()
