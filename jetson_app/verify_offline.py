"""Frozen capture replay, with no networking and no serial/camera access."""
import hashlib
import json
import math
from bootstrap import ROOT
from math_core import ScalarBearing,ScalarGeometry,load
from controller_pitch_reference import ControllerPitchReference
from rig_observation_joiner import RigObservationJoiner
from glint_result_protocol import HEADER,decode_frame
from velocity import RailVelocity


def verify():
    configs=ROOT/'configs'
    joiner=RigObservationJoiner(ScalarBearing(load(configs/'cam2-bearing-brown4-baseline-20261129.json')),
        ControllerPitchReference(load(configs/'cboard-horizontal-reference-20261203.json'),nominal_sign=-1),
        ScalarGeometry(configs/'tv-aim-static-candidate-20261203.json'))
    samples=load(ROOT/'fixtures/observations.json')['samples'];errors=[]
    for sample in samples:
        frame=decode_frame(bytes.fromhex(sample['packet_hex'])[HEADER.size:],sample['session_id'],-1)
        assert frame['pixel']==sample['expected_pixel']
        out=joiner.solve(sample['frame'],sample['controller_samples'],sample['offset_bounds'],reference_epoch_confirmed=True)
        assert out['candidate_available']==sample['expected_candidate_available']
        if out['candidate_available']:
            error=abs(out['candidate_position_mm']-sample['expected_candidate_mm']);errors.append(error)
            assert error<=1e-6
            assert abs(out['candidate_alpha_deg']-sample['expected_alpha_deg'])<=1e-8
        assert out['metric_valid'] is False and out['ball_center_valid'] is False
    checked=0
    b=joiner.bearing;g=joiner.geometry;grid_count=0
    for row in load(ROOT/'fixtures/bearing-grid.json'):
        assert abs(b.estimate(row['pixel'])['alpha_x_deg']-row['alpha_deg'])<=1e-8
        grid_count+=1
    for row in load(ROOT/'fixtures/geometry-grid.json'):
        result=g.solve(row['alpha_rad'],row['beta_rad'],timestamp_ns=1,clock_id='offline')
        assert abs(result['candidate_from_far_face_mm']-row['position_mm'])<=1e-6
        grid_count+=1
    derivative_checks=0
    for fps in (30,60):
        e=RailVelocity()
        for i in range(30):
            t=i/fps
            result=e.update(('offline',fps),i,round(t*1e9),20+3*t+5*t*t,
                            valid=True,clock_id='offline-camera')
            if i==1:
                assert result['velocity_candidate_available'] and result['velocity_quality']=='preliminary'
                derivative_checks+=1
            if i>=4:
                assert abs(result['velocity_candidate_mm_s']-(3+10*t))<1e-5
                derivative_checks+=1
        rejected=e.update(('offline',fps),30,round(30/fps*1e9),None,valid=False)
        assert rejected['velocity_candidate_available'] is False
    e=RailVelocity()
    for i in range(5):e.update('short-gap',i,i*33_333_333,float(i),valid=True)
    missed=e.update('short-gap',5,5*33_333_333,None,valid=False,soft_missing=True)
    assert missed['velocity_prediction_available'] and not missed['velocity_candidate_available']
    resumed=e.update('short-gap',6,6*33_333_333,6.,valid=True)
    assert resumed['velocity_quality']=='fitted' and resumed['velocity_sample_count']==5
    if (ROOT/'manifest.json').exists():
        for name,sha in load(ROOT/'manifest.json')['files'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
            checked+=1
    return dict(frozen_samples=len(samples),grid_vectors=grid_count,velocity_derivative_checks=derivative_checks,
                max_position_difference_mm=max(errors,default=0),
                manifest_files_verified=checked,hardware_accessed=False,network_opened=False,passed=True)
