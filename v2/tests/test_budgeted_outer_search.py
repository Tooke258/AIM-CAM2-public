from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from budgeted_outer_search import FrameCircleCache,BudgetedOuterSearch
from outer_first_tracking import OuterFirstTracker
from test_outer_first_tracking import outer,LocalStub
from test_scale_guided_boundary import frame,scale_model


class BudgetedSearchTests(unittest.TestCase):
    def test_cache_reuses_raw_fits_without_sharing_mutable_result_objects(self):
        calls=[]
        def circle(gray,seed,**kwargs):calls.append(tuple(seed));return dict(center=list(seed)), 'supported'
        cache=FrameCircleCache(circle);gray=np.zeros((16,16),np.uint8);options=dict(radius_range=(32,62),support_ring_radius=45.,angular_policy='balanced')
        small=[(x,y) for x in [-4,0,4] for y in [-4,0,4]];large=[(x,y) for x in [-8,-4,0,4,8] for y in [-8,-4,0,4,8]]
        first=cache.batch(gray,small,**options);first[0][0]['center'][0]=999
        second=cache.batch(gray,large,**options)
        self.assertEqual(len(calls),25);self.assertEqual(cache.hits,9);self.assertEqual([r[0]['center'] for r in second],[list(s) for s in large])
        with self.assertRaises(RuntimeError):cache.batch(gray.copy(),small,**options)
        cache.reset();cache.batch(gray.copy(),small,**options);self.assertEqual(cache.calls,9)

    def test_partial_success_has_separate_source_and_never_claims_full_coverage(self):
        search=BudgetedOuterSearch(scale_model(),{},None,mode='tiered');gray=np.zeros((16,16),np.uint8);search.begin_frame(gray,frame())
        with patch('budgeted_outer_search.refine_scale_guided',return_value=(outer(),dict(reason='provisional_current_boundary',attempts=[]))):
            fit,info=search(gray,dict(center=[158.,130.]),frame())
        self.assertFalse(fit['search_complete']);self.assertFalse(fit['unsearched_competitors_excluded']);self.assertEqual(info['search_scope'],'limited')
        tracker=OuterFirstTracker(LocalStub(),lambda *a:(fit,info));result=tracker.step(gray,0.,dict(center=[158.,130.]),frame())
        self.assertEqual(result['source'],'OUTER_LIMITED');self.assertFalse(result['measurement_valid'])

    def test_budget_failure_never_enters_full_search(self):
        search=BudgetedOuterSearch(scale_model(),{},None,mode='bounded');gray=np.zeros((16,16),np.uint8);search.begin_frame(gray,frame())
        with patch('budgeted_outer_search.refine_scale_guided',return_value=(None,dict(reason='no_scale_supported_current_boundary',attempts=[]))),patch('outer_first_tracking.FullOuterSearch.__call__',side_effect=AssertionError('full search forbidden')):
            fit,info=search(gray,dict(center=[158.,130.]),frame())
        self.assertIsNone(fit);self.assertEqual(info['reason'],'budget_exhausted_without_supported_boundary')

    def test_tiered_failure_escalates_without_converting_ambiguity_to_success(self):
        search=BudgetedOuterSearch(scale_model(),{},None,mode='tiered');gray=np.zeros((16,16),np.uint8);search.begin_frame(gray,frame())
        with patch('budgeted_outer_search.refine_scale_guided',return_value=(None,dict(reason='ambiguous_scale_supported_boundaries',attempts=[]))),patch('outer_first_tracking.FullOuterSearch.__call__',return_value=(None,dict(reason='ambiguous_scale_supported_boundaries'))) as full:
            fit,info=search(gray,dict(center=[158.,130.]),frame())
        self.assertIsNone(fit);self.assertEqual(info['search_scope'],'full');full.assert_called_once()

if __name__=='__main__':unittest.main()
