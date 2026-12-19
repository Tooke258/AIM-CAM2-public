"""Photo support rejects clamp/edge points without using a fitted camera model."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from checkerboard_support import checker_saddle_support


def fixture():
    image=np.full((420,480),240,np.uint8)
    for y in range(6):
        for x in range(7):image[30+y*60:30+(y+1)*60,30+x*60:30+(x+1)*60]=30 if (x+y)%2==0 else 240
    points=np.array([[30+x*60-.5,30+y*60-.5] for y in range(1,6) for x in range(1,7)],float)
    return cv2.GaussianBlur(image,(0,0),1.),points


class Saddle(unittest.TestCase):
    def test_true_blurred_checker_corners_have_alternating_support(self):
        image,points=fixture();r=checker_saddle_support(image,points,[6,5])
        self.assertTrue(all(r['supported']));self.assertFalse(r['coordinates_modified'])

    def test_clamp_occlusion_is_rejected(self):
        image,points=fixture();x,y=np.rint(points[14]).astype(int);image[y-20:y+21,x-20:x+21]=128
        r=checker_saddle_support(image,points,[6,5]);self.assertFalse(r['supported'][14]);self.assertEqual(sum(r['supported']),len(points)-1)

    def test_displaced_point_does_not_borrow_the_nearby_true_corner(self):
        image,points=fixture();points[14]+=[25.,0.]
        r=checker_saddle_support(image,points,[6,5]);self.assertFalse(r['supported'][14]);self.assertFalse(r['calibration_residuals_used'])


if __name__=='__main__':unittest.main()
