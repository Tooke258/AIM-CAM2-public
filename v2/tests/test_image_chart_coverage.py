from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from image_chart_coverage import make_image_chart_coverage,ImageChartFrameCoverage
from scale_guided_boundary import scale_compatible


def fixture(shift=0.,scale=1.):
    strip=dict(valid=True,top=dict(coefficients=[0.,80.*scale]),bottom=dict(coefficients=[0.,180.*scale]),
               x_coverage=[shift,shift+320*scale],x_support_intervals=[[shift,shift+320*scale]])
    ends=dict(valid=True,left=dict(x_by_strip_fraction=[0.,shift]),right=dict(x_by_strip_fraction=[0.,shift+320*scale]))
    model=dict(calibration_ids=['A','B','C'],center_x_coverage=[32.,288.],normalized_diameter_intervals=[[.88,.92],[.88,.92]])
    worksheet=dict(kind='unqualified_image_chart_calibration_worksheet',evaluation_records_used=False,
        records=[dict(id=name,role='calibration_review',image_coordinate=dict(valid=True,
            coordinate_system='distorted_image_strip_fraction',q_image=q)) for name,q in zip(['A','B','C'],[.1,.5,.9])])
    coverage=ImageChartFrameCoverage(make_image_chart_coverage(worksheet,model),ends)
    ellipse=dict(center=[shift+160*scale,130*scale],diameters=[90*scale,90*scale])
    return strip,ends,model,worksheet,coverage,ellipse


class Coverage(unittest.TestCase):
    def test_same_reviewed_position_after_translation_and_scale(self):
        for shift,scale in [(0.,1.),(500.,1.),(700.,1.5)]:
            strip,ends,model,ws,coverage,e=fixture(shift,scale)
            check=scale_compatible(e,strip,model,coverage)
            self.assertTrue(check['consistent']);self.assertAlmostEqual(check['position_coverage']['image_coordinate']['q_image'],.5)
            self.assertFalse(check['measurement_valid'])
            if shift:self.assertFalse(scale_compatible(e,strip,model)['consistent'])

    def test_missing_ends_and_local_side_support_are_not_bypassed(self):
        strip,ends,model,ws,coverage,e=fixture()
        self.assertFalse(scale_compatible(e,strip,model,ImageChartFrameCoverage(coverage.model,dict(valid=False)))['consistent'])
        strip['x_support_intervals']=[[0,80],[240,320]]
        self.assertEqual(scale_compatible(e,strip,model,coverage)['reason'],'trough_width_unavailable')

    def test_coverage_and_pseudo_ring_scale_remain_independent_gates(self):
        strip,ends,model,ws,coverage,e=fixture()
        e['center'][0]=300.
        self.assertEqual(scale_compatible(e,strip,model,coverage)['reason'],'outside_reviewed_image_chart_coverage')
        e['center'][0]=160.;e['diameters']=[60.,60.]
        self.assertEqual(scale_compatible(e,strip,model,coverage)['reason'],'scale_mismatch')

    def test_evaluation_mismatched_and_unavailable_evidence_cannot_build_coverage(self):
        _,_,model,ws,coverage,_=fixture()
        for change in ['role','ids','invalid','duplicate']:
            bad=deepcopy(ws)
            if change=='role':bad['records'][0]['role']='evaluation_review'
            if change=='ids':bad['records'][0]['id']='new'
            if change=='invalid':bad['records'][0]['image_coordinate']['valid']=False
            if change=='duplicate':bad['records'][0]['id']='B'
            with self.assertRaises(ValueError):make_image_chart_coverage(bad,model)
        bad=deepcopy(coverage.model);bad['position_margin']=.01
        with self.assertRaises(ValueError):ImageChartFrameCoverage(bad,{})

    def test_additional_manual_position_evidence_does_not_change_size_model(self):
        _,_,model,ws,_,_=fixture();saved=deepcopy(model)
        ws['position_only_calibration_ids']=['D']
        ws['records'].append(dict(id='D',role='calibration_review',image_coordinate=dict(valid=True,
            coordinate_system='distorted_image_strip_fraction',q_image=.95)))
        revised=make_image_chart_coverage(ws,model)
        self.assertEqual(revised['q_image_coverage'],[.1,.95]);self.assertEqual(model,saved)
        self.assertEqual(revised['scale_calibration_ids'],['A','B','C'])
        ws['records'][-1]['role']='evaluation_review'
        with self.assertRaises(ValueError):make_image_chart_coverage(ws,model)


if __name__=='__main__':unittest.main()
