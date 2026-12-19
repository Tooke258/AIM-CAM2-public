"""Review provenance and calibration/evaluation separation protect scale baselines."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import json
import subprocess
import tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fit_boundary_review import fit_reviews


def example():
    points=np.column_stack((160+45*np.cos(np.arange(16)*np.pi/8),130+42*np.sin(np.arange(16)*np.pi/8))).tolist()
    frame=dict(valid=True,top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[0,320])
    sample=dict(id='cal',role='calibration_review',crop=dict(origin=[0,0],size=[320,260]),image_size=[320,260],trough_frame=frame,source_sha256='analytic',frame=0,
                observations=dict(family=dict(center=[170,130],support_ring_radius=36)))
    other=deepcopy(sample);other.update(id='eval',role='evaluation_review')
    pack=dict(pack_id='test',samples=[sample,other]);record=dict(id='cal',reviewed=True,visibility='clear',outer_points_full_px=points)
    second=deepcopy(record);second['id']='eval'
    return pack,dict(format_version=1,pack_id='test',reviewer='analytic test fixture',samples=[record,second])


class Review(unittest.TestCase):
    def test_cli_accepts_utf8_bom_and_chinese_reviewer(self):
        pack,annotations=example();annotations['reviewer']='中文审核人'
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'pack.json').write_text(json.dumps(pack),encoding='utf-8')
            (root/'annotations.json').write_text(json.dumps(annotations,ensure_ascii=False),encoding='utf-8-sig')
            run=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'tools/fit_boundary_review.py'),
                '--pack',str(root/'pack.json'),'--annotations',str(root/'annotations.json'),'--output',str(root/'out.json')],capture_output=True)
            self.assertEqual(run.returncode,0,run.stderr)
            result=json.loads((root/'out.json').read_text(encoding='utf-8'))
            self.assertEqual(result['records'][0]['reviewer'],'中文审核人')

    def test_manual_points_not_existing_wrong_ring_determine_fit(self):
        pack,annotations=example();out=fit_reviews(pack,annotations)
        self.assertEqual(len(out['calibration_candidates']),1)
        self.assertEqual(sum(r['fit_valid'] for r in out['records']),2)
        self.assertLess(np.linalg.norm(np.array(out['records'][0]['ellipse']['center'])-[160,130]),.01)
        self.assertFalse(out['real_scale_reference_qualified']);self.assertEqual(out['qualified_knots'],[])
        self.assertFalse(out['records'][1]['scale_table_candidate'])

    def test_unreviewed_and_uncertain_cannot_build_candidates(self):
        pack,annotations=example();annotations['samples'][0]['reviewed']=False;annotations['samples'][1]['visibility']='uncertain'
        out=fit_reviews(pack,annotations);self.assertEqual(out['calibration_candidates'],[]);self.assertFalse(any(r['fit_valid'] for r in out['records']))

    def test_provenance_and_points_cannot_be_forged_by_accident(self):
        pack,annotations=example()
        for change in ['pack','duplicate','outside','reviewer']:
            bad=deepcopy(annotations)
            if change=='pack':bad['pack_id']='other'
            if change=='duplicate':bad['samples'].append(bad['samples'][0])
            if change=='outside':bad['samples'][0]['outer_points_full_px'][0]=[500,130]
            if change=='reviewer':bad['reviewer']=''
            with self.assertRaises(ValueError,msg=change):fit_reviews(pack,bad)


if __name__=='__main__':unittest.main()
