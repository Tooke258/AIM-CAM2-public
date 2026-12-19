"""Known endcap edges, incomplete evidence and non-metric chart checks."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends,image_strip_coordinate
from prepare_image_chart_calibration import prepare


def scene():
    image=np.full((420,1600),30,np.uint8);image[110:271,180:1421]=220
    strip=detect_trough_strip(image,[100,0,1400,420])
    return image,strip


class Ends(unittest.TestCase):
    def test_signed_end_evidence_is_not_curve_support_boundary(self):
        image,strip=scene();strip['x_coverage']=[208.,1384.]
        ends=detect_trough_ends(image,strip);self.assertTrue(ends['valid'],ends)
        self.assertAlmostEqual(ends['left']['center_x'],179.5,delta=.8)
        self.assertAlmostEqual(ends['right']['center_x'],1420.5,delta=.8)
        self.assertFalse(ends['endpoint_identity_qualified']);self.assertFalse(ends['measurement_valid'])
        q=image_strip_coordinate(strip,ends,[800.,190.]);self.assertTrue(q['valid'])
        self.assertAlmostEqual(q['q_image'],.5,places=4);self.assertFalse(q['metric_valid'])

    def test_ball_and_touching_mid_tool_do_not_drive_endpoints(self):
        values=[]
        for center,radius in [((500,190),28),((1100,190),55)]:
            image,strip=scene();cv2.circle(image,center,radius,60,-1);image[:200,800:824]=230
            ends=detect_trough_ends(image,strip);self.assertTrue(ends['valid'],ends)
            values.append([ends[k]['center_x'] for k in ['left','right']])
        np.testing.assert_allclose(values[0],values[1],atol=.01)

    def test_no_end_step_cannot_supply_an_endpoint(self):
        image,strip=scene();image[110:271,:240]=220
        ends=detect_trough_ends(image,strip);self.assertFalse(ends['valid'])

    def test_occluded_end_and_missing_side_reference_rejected(self):
        image,strip=scene();image[135:250,160:230]=30
        self.assertFalse(detect_trough_ends(image,strip)['valid'])
        self.assertEqual(detect_trough_ends(image,dict(valid=False))['reason'],'side_reference_unavailable')

    def test_two_supported_signed_edges_are_ambiguous(self):
        image,strip=scene();image[110:271,148:159]=220
        ends=detect_trough_ends(image,strip)
        self.assertFalse(ends['valid']);self.assertEqual(ends['left']['reason'],'ambiguous_endcap_edges')

    def test_internal_tool_step_cannot_replace_outer_rim_endpoint(self):
        image,strip=scene();image[125:256,160:215]=30
        ends=detect_trough_ends(image,strip)
        self.assertFalse(ends['valid'])

    def test_chart_cannot_bridge_a_long_side_gap(self):
        image,strip=scene();ends=detect_trough_ends(image,strip)
        strip['x_support_intervals']=[[180.,600.],[1000.,1420.]]
        q=image_strip_coordinate(strip,ends,[800.,190.])
        self.assertFalse(q['valid']);self.assertEqual(q['reason'],'local_side_support_unavailable')

    def test_reference_at_image_border_rejected(self):
        image,strip=scene();strip['x_coverage'][0]=40.
        ends=detect_trough_ends(image,strip);self.assertFalse(ends['valid'])
        self.assertEqual(ends['left']['reason'],'end_search_clipped')

    def test_chart_rejects_points_outside_and_has_no_metric_conversion(self):
        image,strip=scene();ends=detect_trough_ends(image,strip)
        for point in [[100.,190.],[800.,10.],[float('nan'),190.]]:
            q=image_strip_coordinate(strip,ends,point);self.assertFalse(q['valid']);self.assertFalse(q['metric_valid'])

    def test_chart_is_invariant_to_uniform_image_scale_and_translation(self):
        image,strip=scene();ends=detect_trough_ends(image,strip)
        expected=image_strip_coordinate(strip,ends,[500.,190.])['q_image']
        factor=.6;dx=80.;dy=25.
        transformed=dict(valid=True,top=dict(coefficients=[0.,110*factor+dy]),
            bottom=dict(coefficients=[0.,270*factor+dy]),x_coverage=[180*factor+dx,1420*factor+dx])
        shifted=dict(valid=True,**{key:dict(x_by_strip_fraction=[factor*ends[key]['x_by_strip_fraction'][0],factor*ends[key]['x_by_strip_fraction'][1]+dx]) for key in ['left','right']})
        q=image_strip_coordinate(transformed,shifted,[500*factor+dx,190*factor+dy])
        self.assertTrue(q['valid']);self.assertAlmostEqual(q['q_image'],expected,places=8)

    def test_perspective_image_fraction_is_not_physical_length_fraction(self):
        source=np.array([[0,0],[0,1],[1,0],[1,1]],np.float32)
        target=np.array([[180,80],[180,320],[1420,130],[1420,230]],np.float32)
        h=cv2.getPerspectiveTransform(source,target)
        point=cv2.perspectiveTransform(np.array([[[.5,.5]]],np.float32),h).reshape(2)
        strip=dict(valid=True,top=dict(coefficients=[50/1240,80-180*50/1240]),
            bottom=dict(coefficients=[-90/1240,320+180*90/1240]),x_coverage=[180.,1420.])
        ends=dict(valid=True,left=dict(x_by_strip_fraction=[0.,180.]),right=dict(x_by_strip_fraction=[0.,1420.]))
        q=image_strip_coordinate(strip,ends,point)
        self.assertTrue(q['valid']);self.assertFalse(q['metric_valid'])
        self.assertGreater(abs(q['q_image']-.5),.1)


class Worksheet(unittest.TestCase):
    def inputs(self):
        image,strip=scene();ends=detect_trough_ends(image,strip)
        fit=dict(id='C2-fixture',role='calibration_review',scale_table_candidate=True,source_sha256='source',
            ellipse=dict(center=[500.,190.],diameters=[90.,92.]),diameter_to_width_ratios=[.56,.575])
        observed=dict(id=fit['id'],role=fit['role'],source_sha256='source',image_sha256='image',reference=strip,end_reference=ends)
        return fit,observed

    def test_evaluation_fit_cannot_enter_calibration_worksheet(self):
        fit,observed=self.inputs()
        evaluation=fit|dict(id='C5-evaluation',role='evaluation_review',diameter_to_width_ratios=[100.,100.])
        result=prepare(dict(records=[fit,evaluation]),[observed])
        self.assertEqual(result['reviewed_calibration_records'],1)
        self.assertFalse(result['evaluation_records_used']);self.assertFalse(result['dynamic_model_generated'])
        self.assertIsNone(result['records'][0]['relative_pitch_rad'])

    def test_mismatched_source_or_role_is_rejected(self):
        fit,observed=self.inputs()
        for change in [dict(source_sha256='different'),dict(role='evaluation_review')]:
            with self.assertRaises(ValueError):prepare(dict(records=[fit]),[observed|change])


if __name__=='__main__':unittest.main()
