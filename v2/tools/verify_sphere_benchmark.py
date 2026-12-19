import argparse
import json
from pathlib import Path


def verify(data):
    assert data['synthetic_only'] and data['experimental']
    for name,r in data['cases'].items():
        assert r['hidden_accepted']==0 and r['partial_accepted']==0,(name,'unobservable target accepted')
        assert r['position_m']['p95']<.001,(name,'conditional position precision')
        assert r['center_projection_px']['p95']<.5,(name,'sphere center projection')
        assert r['velocity_m_s']['p95']<.015,(name,'velocity error')
        assert r['acceleration_m_s2']['p95']<.2,(name,'acceleration error')
        assert r['algorithm_ms']['p95']<10,(name,'PC algorithm budget')
        if name!='occlusion':assert r['accurate_observation_rate_2mm']==1,(name,'accurate observation coverage')
    assert data['cases']['occlusion']['accepted_visible_frames']==145
    assert data['uncorrected_distortion_control']['position_m']['p95']>data['cases']['off_axis_distorted']['position_m']['p95']*5
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('report',type=Path)
    verify(json.loads(p.parse_args().report.read_text()))
    print('PASS: independent off-axis images, metric states, visibility rejection and distortion control.')
