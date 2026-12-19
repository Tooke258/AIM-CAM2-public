"""Streaming, offline geometry equivalence audit of a saved wire/solutions pair.

Reuses the recorded past-controller selection and clock bounds. Does not open
a device/socket or establish new ground truth, timing or controller pairing.
"""
import argparse
import json
from pathlib import Path
import time
from rig_result_processor import RigResultProcessor


def audit(wire_path,solutions_path,configs):
    class RecordedController:
        sample=None
        def snapshot(self):return ([] if self.sample is None else [self.sample]),dict(epoch=0,error=None)
    controller=RecordedController()
    processor=RigResultProcessor(configs/'cam2-bearing-brown4-baseline-20261129.json',
        configs/'cboard-horizontal-reference-20261203.json',configs/'tv-aim-static-candidate-20261203.json',
        controller,reference_epoch_confirmed=True)
    count=valid=disagreements=0;maximum_error=0.;examples=[];hello=None;total_ns=0;max_ns=0
    with Path(wire_path).open(encoding='utf-8') as wire,Path(solutions_path).open(encoding='utf-8') as solutions:
        for line in wire:
            event=json.loads(line)
            if event['event']=='hello':hello=event['metadata']
            if event['event']!='frame':continue
            expected=json.loads(next(solutions))
            if hello is None or event['frame_id']!=expected['frame_id']:raise ValueError('Replay pairing mismatch')
            controller.sample=expected.get('controller_snapshot')
            event['clock_offset_interval_ns']=expected.get('clock_offset_interval_ns')
            event['clock_id']=hello['clock']['clock_id']
            began=time.perf_counter_ns();actual=processor(event,hello);elapsed=time.perf_counter_ns()-began
            total_ns+=elapsed;max_ns=max(max_ns,elapsed);count+=1;valid+=actual['candidate_available']
            mismatch=actual['candidate_available']!=expected['candidate_available']
            if actual['candidate_available'] and expected['candidate_available']:
                error=abs(actual['candidate_position_mm']-expected['candidate_position_mm'])
                maximum_error=max(maximum_error,error);mismatch=mismatch or error>1e-9
            mismatch=mismatch or actual['metric_valid'] is not False or actual['ball_center_valid'] is not False
            if mismatch:
                disagreements+=1
                if len(examples)<16:examples.append(dict(frame_id=event['frame_id'],actual=actual,expected=expected))
        if next(solutions,None) is not None:raise ValueError('Unmatched solutions remain')
    return dict(frames=count,position_candidates=valid,disagreements=disagreements,
        max_position_difference_mm=maximum_error,examples=examples,config_sha256=processor.config_hashes,
        offline_processor_mean_ms=total_ns/count/1e6 if count else None,offline_processor_max_ms=max_ns/1e6,
        scope='same recorded pixels, selected past controller snapshot and clock bounds; no new accuracy or live latency claim',
        hardware_access=False,motor_commands_sent=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wire',type=Path,required=True);p.add_argument('--solutions',type=Path,required=True)
    p.add_argument('--configs',type=Path,default=Path(__file__).resolve().parents[1]/'configs')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.wire,a.solutions,a.configs)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,allow_nan=False,indent=2);f.write('\n')
    print(json.dumps(result,allow_nan=False),flush=True)
    if result['disagreements']:raise SystemExit(1)


if __name__=='__main__':main()
