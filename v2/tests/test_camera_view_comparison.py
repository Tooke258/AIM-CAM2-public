"""Collapsed repeated-pattern fits must not look like high-confidence alignment."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from compare_camera_views import homography_controls


class Controls(unittest.TestCase):
    def test_degenerate_collapse_rejected(self):
        matrix=np.array([[0.,0.,600.],[0.,0.,200.],[0.,0.,1.]])
        self.assertIsNone(homography_controls(matrix,[1920,1080]))

    def test_small_translation_has_true_control_displacements(self):
        shifts=homography_controls([[1.,0.,.3],[0.,1.,.4],[0.,0.,1.]],[1920,1080])
        np.testing.assert_allclose(shifts,[.5]*9,atol=1e-10)


if __name__=='__main__':unittest.main()
