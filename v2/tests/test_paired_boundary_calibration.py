from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from paired_boundary_calibration import PairGeometry,fit_manual_ellipse,process_annotations
from fit_yolo_bearing_bias import fit_bias,predict_bias


def camera():
    c=json.loads((Path(__file__).resolve().parents[1]/'configs/cam2-bearing-brown4-candidate-20261119.json').read_text())
    c['camera'].update(image_size=[320,260],matrix=[[100.,0.,160.],[0.,100.,130.],[0.,0.,1.]],distortion=[0.]*5);return c


def points(center):
    t=np.arange(16)*np.pi/8;return (np.asarray(center)+np.c_[30*np.cos(t),28*np.sin(t)]).tolist()


def fixture():
    c=camera();geometry=PairGeometry(c);crop=dict(origin=[80,50],size=[160,160])
    outer=dict(center=[160.,130.],diameters=[60.,56.],angle_deg=0.)
    samples=[dict(id=str(i),clip=i+2,frame=0,role=role,crop=crop,image_size=[320,260],pts=0,time_base=[1,30],context={},image_sha256='image',source_sha256='video',
        yolo=dict(center=[164.,131.]),existing_outer_reference=dict(ellipse=outer,provenance=dict(source='previous manual reference'))) for i,role in enumerate(['calibration_review','evaluation_review'])]
    pack=dict(pack_id='test',camera_model_fingerprint=geometry.fingerprint,samples=samples)
    annotations=dict(format_version=1,pack_id='test',reviewer='test fixture',samples=[dict(id=s['id'],reviewed=True,outer_mode='reuse',pseudo_visibility='clear',pseudo_kind='internal_reflection',pseudo_points_full_px=points([164.,132.]),outer_points_full_px=[]) for s in samples])
    return c,pack,annotations


class PairTests(unittest.TestCase):
    def test_angle_definition_and_principal_point(self):
        g=PairGeometry(camera());a=g.center([260,130]);self.assertAlmostEqual(a['alpha_x_rad'],np.pi/4)
        self.assertAlmostEqual(a['offaxis_rad'],np.pi/4);self.assertFalse(a['angle_valid'])
        d=g.residual([160,130],[162,132]);self.assertIsNone(d['radial_delta_normalized']);self.assertIsNone(d['tangential_delta_normalized'])

    def test_unknown_distance_is_not_invented_from_ball_size(self):
        f=PairGeometry(camera()).ellipse(dict(center=[160,130],diameters=[60.,56.],angle_deg=0.))
        self.assertIsNone(f['estimated_metric_distance_m']);self.assertGreater(f['angular_radius_proxy_rad'],0)

    def test_manual_pair_geometry_and_split_are_kept_separate(self):
        c,p,a=fixture();out=process_annotations(p,a,c)
        self.assertEqual(out['calibration_pair_ids'],['0']);self.assertEqual(out['evaluation_pair_ids'],['1'])
        row=out['records'][0];self.assertLess(np.linalg.norm(np.asarray(row['pseudo_ellipse']['center'])-[164,132]),1e-3)
        self.assertAlmostEqual(row['pseudo_to_outer']['delta_pixel'][0],-4,places=3)
        self.assertFalse(row['measurement_valid']);self.assertFalse(row['pseudo_features']['angle_valid'])

    def test_unreviewed_partial_and_ambiguous_pseudo_cannot_create_pairs(self):
        for mode in ['unreviewed','partial','multiple','uncertain']:
            c,p,a=fixture()
            for r in a['samples']:
                if mode=='unreviewed':r['reviewed']=False
                else:r['pseudo_visibility']=mode
            result=process_annotations(p,a,c);self.assertFalse(any(r['pair_available'] for r in result['records']))

    def test_cannot_reuse_a_missing_outer_reference(self):
        c,p,a=fixture();p['samples'][0]['existing_outer_reference']=None
        with self.assertRaises(ValueError):process_annotations(p,a,c)

    def test_pseudo_bearing_survives_an_uncertain_outer_without_becoming_a_pair(self):
        c,p,a=fixture();a['samples'][0]['outer_mode']='uncertain'
        row=process_annotations(p,a,c)['records'][0]
        self.assertFalse(row['pair_available']);self.assertTrue(row['pseudo_features']['available'])

    def test_camera_change_duplicate_ids_and_missing_reviewer_are_rejected(self):
        c,p,a=fixture();changed=deepcopy(c);changed['camera']['matrix'][0][0]=101.
        with self.assertRaises(ValueError):process_annotations(p,a,changed)
        a['samples'][1]['id']='0'
        with self.assertRaises(ValueError):process_annotations(p,a,c)
        c,p,a=fixture();a['reviewer']=''
        with self.assertRaises(ValueError):process_annotations(p,a,c)

    def test_sparse_arc_and_invalid_points_do_not_become_an_ellipse(self):
        crop=dict(origin=[0,0],size=[320,260]);t=np.linspace(0,.5,10)
        e,_=fit_manual_ellipse(np.c_[160+30*np.cos(t),130+28*np.sin(t)].tolist(),crop,[320,260]);self.assertIsNone(e)
        for p in [[[float('nan'),1]]*8,[[500,500]]*8,3]:
            with self.assertRaises(ValueError):fit_manual_ellipse(p,crop,[320,260])

    def test_evaluation_labels_cannot_fit_a_bias_model(self):
        row=dict(role='evaluation_review',yolo_features=dict(normalized_xy=[.1,0]),outer_features=dict(normalized_xy=[.09,.01]))
        with self.assertRaises(ValueError):fit_bias('constant',[row])

    def test_model_prediction_needs_only_observable_detector_coordinates(self):
        rows=[dict(role='calibration_review',yolo_features=dict(normalized_xy=[x,.02]),outer_features=dict(normalized_xy=[x+.01+.03*x,.015])) for x in [-.3,0.,.4]]
        model=fit_bias('linear_x',rows);predicted=predict_bias(model,[.2,.02])
        np.testing.assert_allclose(predicted,[.216,.015],atol=1e-12)


if __name__=='__main__':unittest.main()
