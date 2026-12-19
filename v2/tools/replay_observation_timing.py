"""Replay saved AIMO wire/solution JSONL on a fixed host control clock.

Offline only. Never loads camera SDK, serial, SSH or motor entry points.
Inputs are streamed; output must be a new directory. Timing state is bounded.
"""
import argparse,json,math
from pathlib import Path
from collections import deque
from observation_timing import ObservationTiming


def records(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def replay(solutions,wire,output,*,rate_hz=30.,first_frame=0,last_frame=None):
    if not math.isfinite(rate_hz) or rate_hz<=0:raise ValueError('Positive finite control rate required')
    if first_frame<0 or (last_frame is not None and last_frame<first_frame):raise ValueError('Invalid frame range')
    output.mkdir(parents=True,exist_ok=False)
    iterator=iter(records(solutions));clocks=deque(maxlen=128);hello=None;timing=None
    tick_index=0;reference=None;frames=ticks=0;last_tick_frame=None
    counts={k:0 for k in ('current_pixel','position_candidate','qualified_position')}
    tick_summary={k:dict(samples=0,max_upper_ms=None,max_midpoint_ms=None,max_age_frame_id=None) for k in counts}
    phase_end=None
    with (output/'timing.jsonl').open('x',encoding='utf-8',buffering=65536) as detail:
        def emit_tick(now):
            nonlocal ticks,last_tick_frame
            state=timing.tick(now)
            state.update(event='control_tick',tick_index=tick_index,new_packet_since_previous_tick=state['latest_frame_id']!=last_tick_frame)
            for name,age in state['ages'].items():
                if age is None:continue
                s=tick_summary[name];s['samples']+=1
                if s['max_upper_ms'] is None or age['age_upper_ms']>s['max_upper_ms']:
                    s['max_upper_ms']=age['age_upper_ms'];s['max_age_frame_id']=age['frame_id']
                s['max_midpoint_ms']=max(age['age_midpoint_estimate_ms'],s['max_midpoint_ms'] if s['max_midpoint_ms'] is not None else -math.inf)
            last_tick_frame=state['latest_frame_id'];ticks+=1
            detail.write(json.dumps(state,allow_nan=False)+'\n')
        for event in records(wire):
            kind=event['event']
            if kind=='hello':
                if hello is not None:raise ValueError('One session per replay; reset clock epoch explicitly')
                hello=event['metadata']
            elif kind=='clock_exchange':clocks.append(event)
            elif kind=='frame':
                solution=next(iterator)
                if solution['frame_id']!=event['frame_id']:raise ValueError('Wire and solutions must have matching frame identities')
                fid=event['frame_id']
                if fid<first_frame:continue
                if last_frame is not None and fid>last_frame:break
                if hello is None:raise ValueError('HELLO clock/session identity required')
                ready=solution['position_ready_pc_ns']
                if timing is None:
                    reference=ready
                    timing=ObservationTiming(session_id=hello['session_id'],device_clock_id=hello['clock']['clock_id'],
                                             reference_pc_ns=reference,reference_frame_id=fid,rate_hz=rate_hz)
                while reference+round(tick_index*1e9/rate_hz)<ready:
                    emit_tick(reference+round(tick_index*1e9/rate_hz));tick_index+=1
                recent=[c for c in clocks if 0<=event['receiver_ns']-c['receiver_ns']<=3_000_000_000]
                best=min(recent,key=lambda c:c['network_rtt_ns']) if recent else None
                bounds=[best['offset_low_ns'],best['offset_high_ns']] if best else None
                state=timing.observe(event,solution,ready_pc_ns=ready,offset_bounds=bounds,
                    exchange_pc_ns=best['receiver_ns'] if best else None,session_id=hello['session_id'],device_clock_id=hello['clock']['clock_id'])
                for name,value in state['latest_frame_accepted'].items():counts[name]+=int(value)
                state.update(event='observation',source_reason=solution['reason'])
                detail.write(json.dumps(state,allow_nan=False)+'\n');frames+=1;phase_end=state['last_output_phase_error_ms']
                while reference+round(tick_index*1e9/rate_hz)<=ready:
                    emit_tick(reference+round(tick_index*1e9/rate_hz));tick_index+=1
    if timing is None:raise ValueError('No matching source frames')
    summary=dict(frames=frames,control_ticks=ticks,rate_hz=rate_hz,accepted_observations=counts,
                 control_tick_age=tick_summary,last_output_phase_error_ms=phase_end,
                 clock_reference='host monotonic; first selected output anchors phase for replay only',
                 timestamp_reference='camera.read return, not exposure',
                 metric_qualification_upgraded=False,hardware_access=False,
                 memory_policy='three retained measurements, at most 128 exchanges; streamed input/output',
                 solutions=str(solutions.resolve()),wire=str(wire.resolve()))
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--solutions',type=Path,required=True);p.add_argument('--wire',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rate-hz',type=float,default=30.)
    p.add_argument('--first-frame',type=int,default=0);p.add_argument('--last-frame',type=int)
    a=p.parse_args()
    print(json.dumps(replay(a.solutions,a.wire,a.output,rate_hz=a.rate_hz,first_frame=a.first_frame,last_frame=a.last_frame),indent=2))

if __name__=='__main__':main()
