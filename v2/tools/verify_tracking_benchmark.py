"""Regression gates for the versioned synthetic stress fixtures, not hardware specifications."""
import argparse
import json
from pathlib import Path


def verify(report):
    for name,case in report['cases'].items():
        for run in case['repeats']:
            assert run['hidden_accepted_frames']==0,(name,'accepted an invisible target')
            assert run['inaccurate_accepted_frames']==0,(name,'accepted position outside configured threshold')
            if name!='arcs_and_loss':
                assert run['accurate_visible_observation_rate']>=.99,(name,'observation coverage')
                assert run['accepted_position_error_px']['p95']<.7,(name,'position error')
            else:
                assert run['accurate_visible_observation_rate']>=.85,(name,'arc coverage')
            if name in ['smooth','fast_start','reversal','motion_blur','low_contrast','clutter']:
                assert run['next_position_error_px']['p95']<1,(name,'next-position error')
            for recovery in run['reacquisition']:
                assert recovery['delay_frames'] is not None and recovery['delay_frames']<=2,(name,'recovery')
            if run['latency']:
                assert run['latency']['steady_state']['algorithm_ms']['p95']<10,(name,'PC algorithm latency reference')
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    args=p.parse_args()
    data=json.loads(args.report.read_text())
    verify(data)
    print('PASS: accurate observation coverage, hidden/wrong updates, prediction, recovery and PC latency references.')
