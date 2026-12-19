from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from outer_first_tracking import OuterFirstTracker,OuterLocalRefiner,LocalGatePolicy
from outer_first_tracking import PseudoMappedFallback
from unittest.mock import Mock,patch
from test_profile_boundary_continuation import image
from test_scale_guided_boundary import frame,scale_model


def outer():return dict(center=[158.3,129.7],ellipse=dict(center=[158.3,129.7],diameters=[90.,90.],angle_deg=0.),geometry_family='circle',prediction_used=False)


class LocalStub:
    def __init__(self,fit=None):self.fit=fit;self.remembered=[];self.previous=None
    def recover(self,*args):return self.fit,dict(reason='stub')
    def remember(self,t,fit,*args):self.remembered.append(fit);self.previous=dict(t=t,ellipse=fit['ellipse'])


class FallbackSpy:
    def __init__(self):self.calls=0;self.resets=0
    def __call__(self,*args):self.calls+=1;return dict(center=[159.,130.],ellipse=None,geometry_family='mapped_internal_reflection'),dict(reason='stub_fallback')
    def reset(self):self.resets+=1


class OuterFirstTests(unittest.TestCase):
    def test_local_success_calls_neither_full_search_nor_pseudo(self):
        fallback=FallbackSpy();full=[]
        tracker=OuterFirstTracker(LocalStub(outer()),lambda *a:full.append(a),fallback)
        row=tracker.step(image(),0.,dict(center=[158.,130.]),frame())
        self.assertEqual(row['source'],'OUTER_LOCAL');self.assertEqual(fallback.calls,0);self.assertFalse(full)
        self.assertEqual(row['times_ms']['pseudo_ms'],0)

    def test_full_success_still_never_runs_pseudo(self):
        local=LocalStub();fallback=FallbackSpy();tracker=OuterFirstTracker(local,lambda *a:(outer(),dict(reason='full')),fallback)
        row=tracker.step(image(),0.,dict(center=[158.,130.]),frame())
        self.assertEqual(row['source'],'OUTER_FULL');self.assertEqual(len(local.remembered),1);self.assertEqual(fallback.calls,0)

    def test_pseudo_is_lazy_and_cannot_initialize_outer_then_is_cleared_on_restore(self):
        local=LocalStub();fallback=FallbackSpy();full_result=[None]
        tracker=OuterFirstTracker(local,lambda *a:(full_result[0],dict(reason='full')),fallback)
        row=tracker.step(image(),0.,dict(center=[158.,130.]),frame())
        self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertEqual(fallback.calls,1);self.assertEqual(local.remembered,[])
        full_result[0]=outer();row=tracker.step(image(),.033,dict(center=[158.,130.]),frame())
        self.assertEqual(row['source'],'OUTER_FULL');self.assertEqual(fallback.calls,1);self.assertEqual(fallback.resets,1)
        self.assertEqual(local.remembered[0]['geometry_family'],'circle')

    def test_no_current_association_or_scale_cannot_start_fallback(self):
        fallback=FallbackSpy();full=[];tracker=OuterFirstTracker(LocalStub(),lambda *a:full.append(a),fallback)
        self.assertEqual(tracker.step(image(),0.,None,frame())['source'],'NO_OBSERVATION')
        self.assertEqual(tracker.step(image(),.033,dict(center=[158.,130.]),dict(valid=False))['source'],'COARSE_ONLY')
        self.assertFalse(full);self.assertEqual(fallback.calls,0)
        with self.assertRaises(ValueError):tracker.step(image(),.033,None,frame())

    def test_existing_direct_recovery_precedes_pseudo_and_does_not_refresh_anchor(self):
        local=LocalStub();fallback=FallbackSpy();recovery=[]
        def recover(*args):recovery.append(args);return outer(),dict(reason='existing_direct_recovery')
        tracker=OuterFirstTracker(local,lambda *a:(None,dict(reason='no_support')),fallback,recover)
        row=tracker.step(image(),0.,dict(center=[158.,130.]),frame())
        self.assertEqual(row['source'],'OUTER_RECOVERY');self.assertEqual(len(recovery),1);self.assertEqual(fallback.calls,0);self.assertEqual(local.remembered,[])

    def test_real_local_fit_uses_current_outer_pixels_and_keeps_anchor_clock(self):
        local=OuterLocalRefiner(scale_model());local.remember(0.,outer(),dict(center=[158.,130.]),frame())
        fit,_=local.recover(image((161.3,127.7)),.033,dict(center=[162.,128.]),frame())
        self.assertIsNotNone(fit);self.assertLess(np.linalg.norm(np.asarray(fit['center'])-[161.3,127.7]),.5)
        fit,_=local.recover(np.full((260,320),220,np.uint8),.066,dict(center=[162.,128.]),frame());self.assertIsNone(fit)
        fit,info=local.recover(image(),.201,dict(center=[158.,130.]),frame());self.assertIsNone(fit);self.assertEqual(info['reason'],'outer_anchor_missing_or_expired')
        with self.assertRaises(ValueError):local.remember(.1,dict(geometry_family='mapped_internal_reflection'),{},frame())

    def test_disagreeing_current_seeds_force_full_search(self):
        calls=[]
        def circle(*args,**kwargs):
            point=[158.3+(3 if calls else 0),129.7];calls.append(point)
            return dict(center=point,candidates=[dict(support_ring_radius=45.,score=.8)]),'test'
        local=OuterLocalRefiner(scale_model(),circle_refiner=circle);local.remember(0.,outer(),dict(center=[158.,130.]),frame())
        fit,detail=local.recover(image(),.033,dict(center=[158.,130.]),frame())
        self.assertIsNone(fit);self.assertEqual(len(calls),2);self.assertEqual(detail['reason'],'ambiguous_outer_local_seeds')

    def test_ellipse_anchor_uses_full_search_in_conservative_fast_policy(self):
        fit=outer();fit['geometry_family']='ellipse';fit['ellipse']['diameters']=[83.,89.]
        local=OuterLocalRefiner(scale_model());local.remember(0.,fit,dict(center=[158.,130.]),frame())
        result,detail=local.recover(image(),.033,dict(center=[158.,130.]),frame())
        self.assertIsNone(result);self.assertEqual(detail['reason'],'outer_ellipse_requires_full_search')

    def test_two_seed_policy_still_checks_both_perturbations_and_rejects_disagreement(self):
        for last_shift,accepted in [(0.,True),(3.,False)]:
            calls=[]
            def circle(*args,**kwargs):
                calls.append(1)
                if len(calls)==2:return None,'WEAK RIDGE GEOMETRY'
                point=[158.3+(last_shift if len(calls)==3 else 0),129.7]
                return dict(center=point,candidates=[dict(support_ring_radius=45.,score=.8)]),'test'
            local=OuterLocalRefiner(scale_model(),circle_refiner=circle,gate_policy=LocalGatePolicy(minimum_seed_successes=2));local.remember(0.,outer(),dict(center=[158.,130.]),frame())
            fit,detail=local.recover(image(),.033,dict(center=[158.,130.]),frame())
            self.assertEqual(fit is not None,accepted);self.assertEqual(len(calls),3)
            if not accepted:self.assertEqual(detail['reason'],'ambiguous_outer_local_seeds')

    def test_two_seed_policy_cannot_accept_one_seed_or_ignore_current_contrast(self):
        calls=[]
        def circle(*args,**kwargs):
            calls.append(1)
            if len(calls)>1:return None,'WEAK RIDGE GEOMETRY'
            return dict(center=[158.3,129.7],candidates=[dict(support_ring_radius=45.,score=.8)]),'test'
        local=OuterLocalRefiner(scale_model(),circle_refiner=circle,gate_policy=LocalGatePolicy(minimum_seed_successes=2));local.remember(0.,outer(),dict(center=[158.,130.]),frame())
        fit,detail=local.recover(image(),.033,dict(center=[158.,130.]),frame());self.assertIsNone(fit)
        self.assertEqual(detail['reason'],'outer_local_perturbation_failed')
        calls.clear();fit,detail=local.recover(np.full((260,320),220,np.uint8),.033,dict(center=[158.,130.]),frame());self.assertIsNone(fit)
        self.assertEqual(detail['reason'],'weak_outer_current_contrast')

    def test_invalid_research_gates_are_rejected(self):
        for options in [dict(center_spread_px=float('nan')),dict(minimum_seed_successes=1),dict(circle_diameter_difference_px=-1)]:
            with self.assertRaises(ValueError):LocalGatePolicy(**options)

    def test_single_seed_research_still_requires_current_contrast_and_scale(self):
        calls=[];radius=[45.]
        def circle(*args,**kwargs):
            calls.append(1);return dict(center=[158.3,129.7],candidates=[dict(support_ring_radius=radius[0],score=.8)]),'test'
        local=OuterLocalRefiner(scale_model(),circle_refiner=circle,require_consensus=False);local.remember(0.,outer(),dict(center=[158.,130.]),frame())
        fitted,detail=local.recover(image(),.033,dict(center=[158.,130.]),frame());self.assertIsNotNone(fitted);self.assertEqual(len(calls),1)
        self.assertIsNone(detail['local_seed_center_spread_px']);self.assertFalse(fitted['measurement_valid'])
        fitted,detail=local.recover(np.full((260,320),220,np.uint8),.066,dict(center=[158.,130.]),frame());self.assertIsNone(fitted);self.assertEqual(detail['reason'],'weak_outer_current_contrast')
        radius[0]=36.;fitted,detail=local.recover(image(),.099,dict(center=[158.,130.]),frame());self.assertIsNone(fitted);self.assertEqual(detail['reason'],'scale_mismatch')


    def test_pseudo_only_never_calls_outer_or_renews_its_anchor(self):
        def forbidden(*args):raise AssertionError('Outer search must not execute')
        local=LocalStub();local.recover=forbidden;fallback=FallbackSpy()
        tracker=OuterFirstTracker(local,forbidden,fallback,forbidden,outer_policy='pseudo-only')
        for t in [0.,.3]:
            row=tracker.step(image(),t,dict(center=[158.,130.]),frame())
            self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertEqual(row['times_ms']['full_ms'],0)
            self.assertNotIn('local',row['attempts']);self.assertFalse(row['prediction_used'])
        self.assertIsNone(local.previous);self.assertEqual(fallback.calls,2)

    def test_local_pseudo_bootstraps_then_skips_full_and_recovery(self):
        local=LocalStub();calls=[];fallback=FallbackSpy()
        def full(*args):calls.append(1);return outer(),dict(reason='bootstrap')
        def forbidden(*args):raise AssertionError('Recovery must not execute')
        tracker=OuterFirstTracker(local,full,fallback,forbidden,outer_policy='local-pseudo')
        self.assertEqual(tracker.step(image(),0.,dict(center=[158.,130.]),frame())['source'],'OUTER_FULL')
        row=tracker.step(image(),.033,dict(center=[158.,130.]),frame())
        self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertNotIn('full',row['attempts'])
        self.assertEqual(len(calls),1);self.assertEqual(local.previous['t'],0.)

    def test_expired_local_pseudo_anchor_cannot_be_refreshed_by_mapping(self):
        local=OuterLocalRefiner(scale_model());local.remember(0.,outer(),dict(center=[158.,130.]),frame())
        def forbidden(*args):raise AssertionError('Full search must not execute')
        fallback=FallbackSpy();tracker=OuterFirstTracker(local,forbidden,fallback,outer_policy='local-pseudo')
        for t in [.201,.4]:
            row=tracker.step(image(),t,dict(center=[158.,130.]),frame())
            self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertEqual(row['attempts']['local']['reason'],'outer_anchor_missing_or_expired')
        self.assertEqual(local.previous['t'],0.)

    def test_pseudo_bypass_preserves_current_coarse_and_reference_gates(self):
        for policy in ['local-pseudo','pseudo-only']:
            fallback=FallbackSpy();tracker=OuterFirstTracker(LocalStub(),None,fallback,outer_policy=policy)
            self.assertEqual(tracker.step(image(),0.,None,frame())['source'],'NO_OBSERVATION')
            self.assertEqual(tracker.step(image(),.1,dict(center=[158.,130.]),dict(valid=False))['source'],'COARSE_ONLY')
            self.assertEqual(fallback.calls,0)
        with self.assertRaises(ValueError):OuterFirstTracker(LocalStub(),None,outer_policy='unknown')


    def test_pseudo_first_failed_cascade_returns_current_yolo_box_center_once(self):
        events=[];local=LocalStub()
        def pseudo(*args):events.append('pseudo');return None,dict(reason='no_pseudo')
        def full(*args):events.append('full');return None,dict(reason='no_support')
        def recovery(*args):events.append('recovery');return None,dict(reason='no_recovery')
        tracker=OuterFirstTracker(local,full,pseudo,recovery,outer_policy='pseudo-first',yolo_fallback=True)
        coarse=dict(center=[1.,1.],box=[148.,120.,168.,140.],confidence=.7)
        row=tracker.step(image(),0.,coarse,frame())
        self.assertEqual(events,['pseudo','full','recovery']);self.assertEqual(row['source'],'YOLO_CENTER')
        self.assertEqual(row['center'],[158.,130.]);self.assertEqual(row['observation_quality'],'coarse_yolo')
        self.assertEqual(row['fit']['geometry_family'],'detector_box_center');self.assertIsNone(local.previous)
        self.assertFalse(row['measurement_valid']);self.assertFalse(row['angle_valid']);self.assertFalse(row['prediction_used'])
        row=tracker.step(image(),.033,None,frame());self.assertIsNone(row['center']);self.assertEqual(row['source'],'NO_OBSERVATION')
        self.assertEqual(events,['pseudo','full','recovery'])

    def test_pseudo_first_success_skips_all_outer_searches(self):
        def forbidden(*args):raise AssertionError('Outer search must not run')
        for policy in ['pseudo-first','pseudo-first-trusted']:
            fallback=FallbackSpy();local=LocalStub();tracker=OuterFirstTracker(local,forbidden,fallback,forbidden,outer_policy=policy,yolo_fallback=True)
            row=tracker.step(image(),0.,dict(center=[158.,130.],box=[148.,120.,168.,140.]),frame())
            self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertEqual(fallback.calls,1);self.assertIsNone(local.previous)

    def test_trusted_pseudo_rejects_extrapolation_then_reacquires_outer(self):
        events=[];local=LocalStub()
        def pseudo(*args):events.append('pseudo');return dict(center=[159.,130.],mapping_outside_empirical_box=True),dict(reason='outside')
        def full(*args):events.append('full');return outer(),dict(reason='current_outer')
        tracker=OuterFirstTracker(local,full,pseudo,outer_policy='pseudo-first-trusted',yolo_fallback=True)
        row=tracker.step(image(),0.,dict(center=[158.,130.],box=[148.,120.,168.,140.]),frame())
        self.assertEqual(events,['pseudo','full']);self.assertEqual(row['source'],'OUTER_FULL');self.assertEqual(len(local.remembered),1)
        self.assertEqual(row['attempts']['pseudo']['rejected_for_output'],'mapping_outside_empirical_box')

    def test_trusted_extrapolation_failure_ends_at_yolo_not_mapped_candidate(self):
        def pseudo(*args):return dict(center=[200.,180.],mapping_outside_empirical_box=True),dict(reason='outside')
        def full(*args):return None,dict(reason='no_support')
        coarse=dict(center=[158.,130.],box=[148.,120.,168.,140.])
        tracker=OuterFirstTracker(LocalStub(),full,pseudo,outer_policy='pseudo-first-trusted',yolo_fallback=True)
        row=tracker.step(image(),0.,coarse,frame());self.assertEqual(row['source'],'YOLO_CENTER');self.assertEqual(row['center'],[158.,130.])
        tracker=OuterFirstTracker(LocalStub(),full,pseudo,outer_policy='pseudo-first',yolo_fallback=True)
        row=tracker.step(image(),0.,coarse,frame());self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertEqual(row['observation_quality'],'mapped_extrapolated')

    def test_yolo_fallback_is_independent_of_reference_but_rejects_invalid_boxes(self):
        def forbidden(*args):raise AssertionError('Fine search needs current reference')
        tracker=OuterFirstTracker(LocalStub(),forbidden,forbidden,outer_policy='pseudo-first',yolo_fallback=True)
        row=tracker.step(image(),0.,dict(center=[158.,130.],box=[148.,120.,168.,140.]),dict(valid=False))
        self.assertEqual(row['source'],'YOLO_CENTER');self.assertEqual(row['center'],[158.,130.])
        for i,box in enumerate([None,[1,2,3],[1,2,float('nan'),4],[20,20,10,30],[400,300,420,320]]):
            row=tracker.step(image(),i+.1,dict(center=[158.,130.],box=box),dict(valid=False))
            self.assertIsNone(row['center']);self.assertEqual(row['source'],'COARSE_ONLY')


    def test_early_pseudo_local_miss_defers_full_pseudo_until_outer_failure(self):
        events=[]
        def pseudo(*args,mode='auto'):
            events.append('pseudo_'+mode)
            return (dict(center=[159.,130.]),dict(reason='mapped')) if mode=='full' else (None,dict(reason='local_miss'))
        def full(*args):events.append('outer');return None,dict(reason='no_support')
        def recovery(*args):events.append('recovery');return None,dict(reason='no_support')
        tracker=OuterFirstTracker(LocalStub(),full,pseudo,recovery,outer_policy='pseudo-local-first',yolo_fallback=True)
        row=tracker.step(image(),0.,dict(center=[158.,130.],box=[148.,120.,168.,140.]),frame())
        self.assertEqual(events,['pseudo_local','outer','recovery','pseudo_full']);self.assertEqual(row['source'],'PSEUDO_MAPPED')
        self.assertIn('pseudo_local',row['attempts']);self.assertIn('pseudo',row['attempts'])

    def test_early_pseudo_local_success_does_not_start_complete_searches(self):
        modes=[]
        def pseudo(*args,mode='auto'):modes.append(mode);return dict(center=[159.,130.]),dict(reason='local_hit')
        def forbidden(*args):raise AssertionError('Full search must not run')
        local=LocalStub();tracker=OuterFirstTracker(local,forbidden,pseudo,forbidden,outer_policy='pseudo-local-first',yolo_fallback=True)
        row=tracker.step(image(),0.,dict(center=[158.,130.],box=[148.,120.,168.,140.]),frame())
        self.assertEqual(modes,['local']);self.assertEqual(row['source'],'PSEUDO_MAPPED');self.assertIsNone(local.previous)


    def test_real_pseudo_mode_local_cannot_start_hidden_full_detection(self):
        fallback=PseudoMappedFallback.__new__(PseudoMappedFallback);fallback.local=Mock();fallback.envelope={}
        fallback.local.recover.return_value=(None,dict(reason='no_anchor'))
        with patch('outer_first_tracking.detect_pseudo_boundary',return_value=(None,dict(reason='full_miss'))) as detect:
            fit,info=fallback(image(),0.,{},frame(),mode='local');self.assertIsNone(fit);detect.assert_not_called()
            fit,info=fallback(image(),.1,{},frame(),mode='full');self.assertIsNone(fit);detect.assert_called_once()
            fallback.local.recover.assert_called_once()


if __name__=='__main__':unittest.main()
