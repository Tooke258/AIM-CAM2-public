from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from trough_reference_batch import robust_edge_batch
from trough_width_reference import robust_edge


class BatchedReferenceTests(unittest.TestCase):
    def test_identical_results_for_noisy_curves_and_outliers(self):
        for seed in range(12):
            rng=np.random.default_rng(seed);x=np.arange(350,1730,8,dtype=float);y=np.rint(460-.02*x+.00001*x*x+rng.normal(0,.6,len(x)))
            corrupt=rng.choice(len(x),20,replace=False);y[corrupt]+=rng.integers(-8,9,len(corrupt))
            points=np.c_[x,y];self.assertEqual(robust_edge(points),robust_edge_batch(points))

    def test_threshold_ties_and_short_input_match_baseline(self):
        x=np.arange(350,1730,8,dtype=float);y=np.full_like(x,500.);y[::8]+=2;y[1::13]-=2
        for points in [np.c_[x,y],np.c_[x[:19],y[:19]]]:self.assertEqual(robust_edge(points),robust_edge_batch(points))


if __name__=='__main__':unittest.main()
