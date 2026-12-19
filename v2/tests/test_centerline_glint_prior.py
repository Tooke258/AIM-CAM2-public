from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from centerline_glint_prior import fit_white_centerline,CenterlineGlintDetector
from direct_white_glint import DirectGlintConfig


class CenterlineTests(unittest.TestCase):
    def reference(self):
        image=np.zeros((120,400,3),np.uint8)
        for x in range(10,390):
            y=int(25+.025*x);image[y:y+60,x]=255
        image[43:67,170:194]=0  # dark ball-like interruption must not steer fit
        return image

    def test_fits_slanted_reference_despite_dark_object(self):
        prior=fit_white_centerline(self.reference())
        for x in (50,200,350):self.assertLess(abs(prior.y(x)-(25+.025*x+29.5)),1.0)
        self.assertTrue(prior.accepts([200,prior.y(200)+5]))
        self.assertFalse(prior.accepts([200,prior.y(200)+30]))

    def test_filters_without_projecting_raw_observation(self):
        prior=fit_white_centerline(self.reference());point=[200.25,prior.y(200.25)+4.5]
        def detect(*_):return dict(center=None,candidates=[dict(center=point,mass=100),dict(center=[300,110],mass=200)])
        out=CenterlineGlintDetector(prior,detect)(None,None,DirectGlintConfig())
        self.assertEqual(out['center'],point)
        self.assertEqual(out['centerline_rejected'],1)

    def test_no_white_reference_rejected(self):
        with self.assertRaises(ValueError):fit_white_centerline(np.zeros((120,400,3),np.uint8))


if __name__=='__main__':unittest.main()
