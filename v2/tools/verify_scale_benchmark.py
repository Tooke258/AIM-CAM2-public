import argparse
import json
from pathlib import Path


def verify(report):
    assert report['synthetic_only'] and not report['physical_kinematics_enabled']
    for name in ['gentle_height','rapid_height','height_and_lateral']:
        data=report['cases'][name]
        assert data['accurate_visible_observation_rate']==1,(name,'coverage')
        assert data['inaccurate_accepted_frames']==0,(name,'incorrect observations')
        assert data['accepted_position_error_px']['p95']<.1,(name,'center accuracy')
        assert data['scale_by_arc']['360']['radius_error']['p95']<.1,(name,'radius accuracy')
    arcs=report['cases']['height_with_arcs']
    assert arcs['inaccurate_accepted_frames']==0,'Weak scale geometry must not be reported as an accurate observation'
    assert arcs['scale_by_arc']['360']['accepted']==60
    for angle in ['180','120']:assert arcs['scale_by_arc'][angle]['accepted']==30
    for angle in ['90','60','45','30']:assert arcs['scale_by_arc'][angle]['accepted']==0
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('report',type=Path)
    verify(json.loads(p.parse_args().report.read_text()))
    print('PASS: height/scale center and radius accuracy; weak changing-scale arcs rejected; no fixed-plane metric claim.')
