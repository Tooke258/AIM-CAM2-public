"""Pose fitting must not see withheld corners or unprepared-scene captures."""
from pathlib import Path
import sys
import json
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_calibration_residuals import pose_residuals,reject_invalid_scene


class Audit(unittest.TestCase):
    def fixture(self):
        objects=np.zeros((30,3),np.float64);objects[:,:2]=np.mgrid[:6,:5].T.reshape(-1,2)*24.
        k=np.array([[1200.,0,960],[0,1200.,540],[0,0,1.]])
        points,_=cv2.projectPoints(objects,np.array([.2,-.1,.05]),np.array([-60.,-48.,400.]),k,np.zeros(5))
        indices=np.arange(30);parity=(indices//6+indices%6)%2
        return objects,points.reshape(-1,2),parity,k

    def test_exact_projection_is_consistent_in_both_folds(self):
        obj,p,parity,k=self.fixture();a,b=pose_residuals(obj,p,parity,k,np.zeros(5))
        self.assertLess(float(np.abs(a).max()),1e-5);self.assertLess(float(np.abs(b).max()),1e-5)

    def test_withheld_outlier_is_not_absorbed_into_its_pose(self):
        obj,p,parity,k=self.fixture();index=13;p[index,0]+=8.
        a,b=pose_residuals(obj,p,parity,k,np.zeros(5))
        self.assertAlmostEqual(float(np.linalg.norm(b[index])),8.,places=4)
        self.assertGreater(np.linalg.norm(b[index]),np.linalg.norm(a[index])+.1)

    def test_unprepared_scene_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'scene-validation.json').write_text(json.dumps(dict(usable_for_camera_calibration=False)))
            with self.assertRaises(ValueError):reject_invalid_scene(folder)


if __name__=='__main__':unittest.main()
