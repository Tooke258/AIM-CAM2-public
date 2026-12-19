"""Independent analytic scale truth; no real-world calibration is invented."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from boundary_scale_reference import BoundaryScaleReference
from boundary_family_tracker import BoundaryFamilyTracker
from trough_width_reference import detect_trough_edges,local_trough_width
from test_support_boundary import fixture


def calibration(unit='pixels'):
    context=dict(image_size=[320,260],coordinate_space='delivered_raw_pixels',optics_state_id='analytic-fixed',rail_pose_id='analytic-level',sensor_roi_px=[0,0,320,260])
    keys=('minor_diameter_px','major_diameter_px') if unit=='pixels' else ('minor_diameter_ratio','major_diameter_ratio')
    interval=[88.,92.] if unit=='pixels' else [.88,.92]
    knots=[dict(q_px=q,evidence='Independent analytic silhouette radius 45 px',**{k:interval[:] for k in keys}) for q in [40.,280.]]
    return dict(format_version=1,reference_id='analytic-only',context=context,scale_unit=unit,edge_pair_id='white_trough_outer_edges',
        qualification=dict(outer_boundary_reviewed=True,independent_of_tracker=True,interpolation_validated=True,trough_edge_pair_reviewed=True),
        rail_image=dict(origin_px=[0.,130.],direction=[1.,0.],perpendicular_interval_px=[-20.,20.]),
        max_interpolation_gap_px=240.,knots=knots)


def ellipse(d=90.,x=158.3,y=129.7):return dict(center=[x,y],diameters=[d,d],angle_deg=0.)


class ScaleReference(unittest.TestCase):
    def test_true_scale_and_pseudocircle(self):
        c=calibration();ref=BoundaryScaleReference(c)
        self.assertTrue(ref.evaluate(ellipse(),c['context'])['consistent'])
        for d in [72.,110.]:self.assertEqual(ref.evaluate(ellipse(d),c['context'])['reason'],'scale_mismatch')
        # Correct size alone must not qualify a ball center or give a probability.
        result=ref.evaluate(ellipse(x=164.),c['context'])
        self.assertTrue(result['consistent']);self.assertFalse(result['measurement_valid']);self.assertIsNone(result['probability'])

    def test_context_mismatch_and_coverage_are_rejected(self):
        c=calibration();ref=BoundaryScaleReference(c)
        for key,value in [('image_size',[640,520]),('optics_state_id','refocused'),('sensor_roi_px',[10,0,320,260]),('rail_pose_id','tilted')]:
            context=c['context']|{key:value}
            self.assertEqual(ref.evaluate(ellipse(),context)['reason'],'scale_context_mismatch')
        self.assertEqual(ref.evaluate(ellipse(x=300),c['context'])['reason'],'outside_scale_coverage')
        self.assertEqual(ref.evaluate(ellipse(y=155),c['context'])['reason'],'outside_reference_corridor')

    def test_no_extrapolation_across_unvalidated_gaps(self):
        c=calibration();c['max_interpolation_gap_px']=100;ref=BoundaryScaleReference(c)
        self.assertEqual(ref.evaluate(ellipse(),c['context'])['reason'],'unvalidated_interpolation_gap')
        self.assertTrue(ref.evaluate(ellipse(x=40),c['context'])['consistent'])

    def test_reference_is_not_updated_by_mutating_caller_data(self):
        c=calibration();ref=BoundaryScaleReference(c);c['knots'][0]['minor_diameter_px']=[70.,74.]
        self.assertTrue(ref.evaluate(ellipse(),ref.context)['consistent'])
        self.assertFalse(ref.evaluate(ellipse(72.),ref.context)['consistent'])

    def test_pending_real_configuration_never_passes(self):
        path=Path(__file__).resolve().parents[1]/'configs/cam2-white-10mm-scale-pending.json'
        import json
        c=json.loads(path.read_text());ref=BoundaryScaleReference(c)
        self.assertEqual(ref.evaluate(ellipse(),c['context'])['reason'],'unqualified_scale_reference')

    def test_local_width_normalization_and_missing_edges(self):
        c=calibration('local_trough_width');ref=BoundaryScaleReference(c)
        frame=dict(valid=True,edge_pair_id=c['edge_pair_id'],top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[20,300])
        self.assertTrue(ref.evaluate(ellipse(),c['context'],frame)['consistent'])
        self.assertFalse(ref.evaluate(ellipse(72.),c['context'],frame)['consistent'])
        self.assertEqual(ref.evaluate(ellipse(),c['context'])['reason'],'no_supported_trough_width')
        wrong=frame|dict(edge_pair_id='inner_edges')
        self.assertEqual(ref.evaluate(ellipse(),c['context'],wrong)['reason'],'no_supported_trough_width')

    def test_independent_white_trough_edge_geometry(self):
        image=np.full((260,640),30,np.uint8);image[80:181,20:621]=220
        cv2.circle(image,(320,130),45,65,-1)
        frame=detect_trough_edges(image,[0,0,640,260]);self.assertTrue(frame['valid'],frame)
        self.assertFalse(frame['edge_identity_qualified'])
        self.assertAlmostEqual(local_trough_width(frame,[320,130]),100.,delta=1.)
        self.assertIsNone(local_trough_width(frame,[5,130]));self.assertIsNone(local_trough_width(frame,[320,30]))
        cropped=detect_trough_edges(image,[0,100,640,140]);self.assertFalse(cropped['valid'])

    def test_curved_trough_edges_and_normalized_tracker(self):
        yy,xx=np.mgrid[:260,:640];curve=.0001*(xx-320.)**2
        image=np.where((yy>=80+curve)&(yy<=180+curve)&(xx>=20)&(xx<=620),220,30).astype(np.uint8)
        cv2.circle(image,(320,130),45,65,-1)
        frame=detect_trough_edges(image,[0,0,640,260]);self.assertTrue(frame['valid'],frame)
        self.assertAlmostEqual(local_trough_width(frame,[320,130]),100.,delta=1.5)
        c=calibration('local_trough_width');c['context']['image_size']=[640,260];c['context']['sensor_roi_px']=[0,0,640,260]
        c['knots'][1]['q_px']=600;c['max_interpolation_gap_px']=560
        tracker=BoundaryFamilyTracker([40,40,560,200],scale_reference=BoundaryScaleReference(c),scale_context=c['context'],trough_roi=[0,0,640,260])
        result=tracker.step(image,[dict(center=[320.,130.])]);self.assertIsNotNone(result['fit'])
        self.assertTrue(result['fit']['scale_consistent']);self.assertFalse(result['fit']['measurement_valid'])

    def test_unreviewed_trough_pair_cannot_qualify_ratios(self):
        c=calibration('local_trough_width');c['qualification']['trough_edge_pair_reviewed']=False
        self.assertFalse(BoundaryScaleReference(c).evaluate(ellipse(),c['context'])['consistent'])

    def test_stable_wrong_ring_never_becomes_new_scale_reference(self):
        c=calibration();tracker=BoundaryFamilyTracker([40,40,240,200],scale_reference=BoundaryScaleReference(c),scale_context=c['context'])
        image,truth=fixture(a=36.,b=36.,shadow=False)
        for i in range(12):
            result=tracker.step(image,[dict(center=truth.tolist())]);self.assertIsNone(result['fit'],i)
        image,truth=fixture(a=45.,b=45.,shadow=False)
        result=tracker.step(image,[dict(center=truth.tolist())]);self.assertIsNotNone(result['fit'])
        self.assertTrue(result['fit']['scale_consistent']);self.assertFalse(result['fit']['measurement_valid'])

    def test_gate_applies_to_continuation_as_well_as_acquisition(self):
        c=calibration();tracker=BoundaryFamilyTracker([40,40,240,200],scale_reference=BoundaryScaleReference(c),scale_context=c['context'])
        big,truth=fixture(a=45.,b=45.,shadow=False)
        self.assertIsNotNone(tracker.step(big,[dict(center=truth.tolist())])['fit'])
        small,_=fixture(a=36.,b=36.,shadow=False)
        for _ in range(10):self.assertIsNone(tracker.step(small,[dict(center=truth.tolist())])['fit'])

    def test_independent_mode_does_not_use_previous_shape(self):
        tracker=BoundaryFamilyTracker([40,40,240,200],tracking=False)
        image,truth=fixture(a=45.,b=45.,shadow=False);self.assertIsNotNone(tracker.step(image,[dict(center=truth.tolist())])['fit'])
        small,_=fixture(a=36.,b=36.,shadow=False);self.assertIsNotNone(tracker.step(small,[dict(center=truth.tolist())])['fit'])


if __name__=='__main__':unittest.main(verbosity=2)
