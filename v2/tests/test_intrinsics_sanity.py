"""Numerical forward-inverse failure is distinct from reprojection fit quality."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from intrinsics_sanity import inverse_domain_check


class Domain(unittest.TestCase):
    def test_zero_distortion_is_consistent(self):
        r=inverse_domain_check([[1200.,0,960],[0,1200,540],[0,0,1]],np.zeros(5),[1920,1080])
        self.assertTrue(r['sampled_inverse_consistency_passed']);self.assertLess(r['max_round_trip_error_px'],1e-8)

    def test_folding_polynomial_rejected_even_with_finite_parameters(self):
        r=inverse_domain_check([[1216.,0,957],[0,1219,607],[0,0,1]],[-.33,.23,-.001,.00055,-.1075],[1920,1080])
        self.assertFalse(r['sampled_inverse_consistency_passed']);self.assertGreater(r['bad_points'],0)


if __name__=='__main__':unittest.main()
