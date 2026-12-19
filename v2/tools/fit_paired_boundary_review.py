"""Process reviewed pseudo/outer points; does not silently fit distance terms."""
import argparse
import json
from pathlib import Path
from paired_boundary_calibration import process_annotations,write_frame_features
from replay_bearing_output import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['pack','annotations','camera-config','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--csv-output',type=Path)
    a=p.parse_args();read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'));pack=read(a.pack)
    result=process_annotations(pack,read(a.annotations),read(a.camera_config))
    result['input_sha256']={str(q):sha(q) for q in [a.pack,a.annotations,a.camera_config]}
    result['algorithm_sha256']={n:sha(Path(__file__).parent/n) for n in ['fit_paired_boundary_review.py','paired_boundary_calibration.py']}
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    if a.csv_output:write_frame_features(a.csv_output,pack,result)
    print(json.dumps(dict(records=len(result['records']),calibration_pairs=len(result['calibration_pair_ids']),evaluation_pairs=len(result['evaluation_pair_ids']),qualified_angles=0,distance_dependence_identified=False)),flush=True)


if __name__=='__main__':main()
