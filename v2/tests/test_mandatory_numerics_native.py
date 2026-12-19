"""Native hot loops must preserve detection, rejection and support boundaries."""
import os
from pathlib import Path
import sys
import unittest
from functools import partial
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from mandatory_numerics_native import NativeMandatoryNumerics
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from trough_width_reference import local_trough_width
from test_trough_strip_reference import scene


@unittest.skipUnless(os.environ.get('AIM_MANDATORY_NUMERICS_LIBRARY'),'Set explicit mandatory library')
class MandatoryNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.native=NativeMandatoryNumerics(os.environ['AIM_MANDATORY_NUMERICS_LIBRARY'])

    def test_reference_acceptance_and_rejection_are_identical(self):
        images=[scene(tool_width=w) for w in [0,24,280]]
        images.extend([np.full((420,1440),30,np.uint8),np.full((420,1440),220,np.uint8)])
        for image in images:
            baseline=detect_trough_strip(image,[0,0,1440,420],edge_refiner=robust_edge_batch)
            result=detect_trough_strip(image,[0,0,1440,420],edge_refiner=partial(robust_edge_batch,proposal_engine=self.native.proposals),column_sampler=self.native.columns)
            self.assertEqual(result,baseline)

    def test_random_and_threshold_near_curve_support(self):
        rng=np.random.default_rng(214)
        for count in [19,20,63,173]:
            x=np.sort(rng.choice(np.arange(400,1800),count,replace=False)).astype(float)
            for slope in [.03,.29999999999,.30000000001]:
                y=400+slope*(x-x.mean())+rng.normal(0,.5,count)
                y[::7]+=6
                for points in [np.c_[x,y],np.c_[x,np.full(count,500.)+np.where(np.arange(count)%7==0,2.,0.)]]:
                    self.assertEqual(robust_edge_batch(points),robust_edge_batch(points,proposal_engine=self.native.proposals))

    def test_width_on_curved_edges_and_gaps(self):
        rng=np.random.default_rng(72)
        for _ in range(50):
            a=rng.uniform(-.0001,.0001);b=rng.uniform(-.2,.2)
            frame=dict(valid=True,top=dict(coefficients=[a,b,400.]),bottom=dict(coefficients=[a*1.1,b,560.]),x_coverage=[350.,1720.],x_support_intervals=[[350.,950.],[1080.,1720.]])
            width=self.native.prepare_width(frame)
            for x in [349.,350.,360.,800.,950.,1000.,1080.,1500.,1720.,1721.]:
                y=a*x*x+b*x+480
                for center in [[x,y],[x,y-300]]:
                    expected=local_trough_width(frame,center);actual=width(center)
                    if expected is None:self.assertIsNone(actual)
                    else:self.assertAlmostEqual(expected,actual,places=9)

    def test_linear_degenerate_and_invalid_width(self):
        for frame in [dict(valid=False),dict(valid=True,top=dict(coefficients=[.1,100.]),bottom=dict(coefficients=[.1,260.]),x_coverage=[0.,1000.]),dict(valid=True,top=dict(coefficients=[0.,0.,100.]),bottom=dict(coefficients=[0.,0.,260.]),x_coverage=[0.,1000.],x_support_intervals=[])]:
            width=self.native.prepare_width(frame)
            for center in [[500.,200.],[0.,100.],[500.,400.]]:
                expected=local_trough_width(frame,center);actual=width(center)
                if expected is None:self.assertIsNone(actual)
                else:self.assertAlmostEqual(expected,actual,places=9)


if __name__=='__main__':unittest.main()
