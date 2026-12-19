"""Reject skipped/folded grid indexing and preserve full-image ROI coordinates."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from checkerboard_observations import grid_topology,same_image_pose,detect_checkerboard


class Grid(unittest.TestCase):
    def points(self):return np.mgrid[:4,:6].T.reshape(-1,2).astype(float)*30+[200,100]

    def test_known_perspective_grid_passes(self):
        grid=np.zeros((24,3),np.float32);grid[:,:2]=np.mgrid[:4,:6].T.reshape(-1,2)*24
        points,_=cv2.projectPoints(grid,np.array([.3,-.2,.15]),np.array([-.04,-.05,300.]),np.array([[1000.,0,960],[0,1000,540],[0,0,1]]),np.zeros(5))
        self.assertTrue(grid_topology(points.reshape(-1,2),[4,6]))

    def test_skipped_corner_or_folded_grid_rejected(self):
        points=self.points();points[-4,0]-=30
        self.assertFalse(grid_topology(points,[4,6]))
        points=self.points();points[8:12]=points[8:12][::-1]
        self.assertFalse(grid_topology(points,[4,6]))

    def test_repeated_pose_detected_across_different_subgrids(self):
        points=self.points()
        self.assertTrue(same_image_pose(points,points.reshape(6,4,2)[:,1:].reshape(-1,2)+.2))
        self.assertFalse(same_image_pose(points,points+[13.,14.]))

    def test_synthetic_detection_coordinates_remain_in_full_image(self):
        image=np.full((480,640),240,np.uint8);square=40
        for y in range(7):
            for x in range(9):image[80+y*square:80+(y+1)*square,120+x*square:120+(x+1)*square]=20 if (x+y)%2==0 else 240
        result=detect_checkerboard(image);self.assertTrue(result['found'],result)
        expected=np.array([[120+x*square-.5,80+y*square-.5] for y in range(1,7) for x in range(1,9)])
        observed=np.asarray(result['corners'])
        self.assertGreaterEqual(len(observed),20)
        nearest=np.linalg.norm(observed[:,None,:]-expected[None,:,:],axis=2).min(axis=1)
        self.assertLess(float(nearest.max()),1.)


if __name__=='__main__':unittest.main()
