"""Replay native glints + signed encoder snapshots; truth is evaluation-only.

The fixed-pitch encoder input is synthesized from a declared angle, not inferred
from the per-frame ball truth. Fault replay verifies that prediction is bounded
and invalid/stale/unhomed angles cannot masquerade as current observations.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comparison_metrics import describe


def main():
    parser=argparse.ArgumentParser()
    for name in ['video','fixture','rig','timestamps','timing-profile','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--track-rig',type=Path,default=Path(__file__).resolve().parents[1]/'configs/bearing-track-pitch45-synthetic.json')
    parser.add_argument('--theta-rad',type=float,default=-math.pi/4)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];exe=root/'build/Release/ball_tracker_glint.exe'
    cfg=json.loads(args.track_rig.read_text());enc=cfg['encoder']
    ticks=list(csv.DictReader(args.timestamps.open()));step=2*math.pi/(enc['pulses_per_revolution']*enc['decode_multiplier']*enc['encoder_revolutions_per_rail_revolution'])
    count=int(enc['zero_count'])+round((args.theta_rad-enc['zero_angle_rad'])/step/enc['positive_count_sign'])
    invalid_homed=set(range(20,23));invalid_direction=set(range(35,37));missing=set(range(50,53))
    for name in ['normal','faults']:
        with (out/(name+'-encoder.csv')).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_ticks','count','homed','direction_valid'])
            for i,row in enumerate(ticks):
                if name=='faults' and (i in missing or i>=70):continue
                writer.writerow([row['timestamp_ticks'],count,int(name!='faults' or i not in invalid_homed),int(name!='faults' or i not in invalid_direction)])
    # Inject timestamped index metadata to exercise the native input boundary.
    # This does not simulate physical index optics/AB waveforms or actual homing.
    index_config=json.loads(json.dumps(cfg));index_config['encoder'].update(reference_mode='z_index',index_count_direction=1,index_tolerance_counts=2,
        zero_angle_rad=enc['zero_angle_rad']+(count-int(enc['zero_count']))*step*enc['positive_count_sign'])
    (out/'index-config.json').write_text(json.dumps(index_config,indent=2));anchor=9007199254740993
    with (out/'index-encoder.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['timestamp_ticks','count','homed','direction_valid'])
        writer.writerows([r['timestamp_ticks'],anchor,1,1] for r in ticks)
    for name in ['index_normal','index_fault']:
        with (out/(name+'-events.csv')).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_ticks','count','direction','valid']);writer.writerow([ticks[3]['timestamp_ticks'],anchor,1,1])
            if name=='index_fault':writer.writerow([ticks[70]['timestamp_ticks'],anchor+10,1,1])
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    for name in ['normal','faults','legacy_compatibility','index_normal','index_fault']:
        destination=out/name
        command=[str(exe),'--input',str(args.video.resolve()),'--rig',str(args.rig.resolve()),'--output',str(destination),
                 '--timestamps',str(args.timestamps.resolve()),'--timing-profile',str(args.timing_profile.resolve())]
        if name.startswith('index_'):command+=['--track-rig',str(out/'index-config.json'),'--encoder',str(out/'index-encoder.csv'),'--encoder-index',str(out/(name+'-events.csv'))]
        elif name!='legacy_compatibility':command+=['--track-rig',str(args.track_rig.resolve()),'--encoder',str(out/(name+'-encoder.csv'))]
        result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace');destination.mkdir(exist_ok=True)
        (destination/'command.json').write_text(json.dumps(command,indent=2));(destination/'native.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    # No later trajectory positions/velocities have been read by the replay code.
    truth=np.loadtxt(args.fixture/'ball_track.txt',encoding='utf-8-sig')
    rows=list(csv.DictReader((out/'normal/rail_state.csv').open()));native=list(csv.DictReader((out/'normal/glints.csv').open()))
    faults=list(csv.DictReader((out/'faults/rail_state.csv').open()));legacy=list(csv.DictReader((out/'legacy_compatibility/glints.csv').open()))
    assert len(rows)==len(native)==len(faults)==len(legacy)==len(truth)==120
    assert all(None not in r for r in rows+native+faults+legacy),'CSV field count mismatch'
    u=np.array([math.cos(args.theta_rad),math.sin(args.theta_rad)]);n=np.array([-u[1],u[0]])
    true_s=(truth[:,[2,4]]-np.array(cfg['pivot_m'])-cfg['normal_offset_m']*n)@u
    observed=[];filtered=[];velocity=[];acceleration=[];prediction=[]
    for i,(row,stamp) in enumerate(zip(rows,ticks)):
        assert row['timestamp_ticks']==stamp['timestamp_ticks'] and row['frame_id']==stamp['frame_id']
        assert row['angle_reference']=='configured_zero' and row['index_reference_valid']=='0'
        assert row['observation_accepted']=='1' and row['observation_used']=='1'
        observed.append(abs(float(row['s_observed_m'])-true_s[i])*1000)
        filtered.append(abs(float(row['s_m'])-true_s[i])*1000)
        if row['derivatives_valid']=='1':
            velocity.append(abs(float(row['velocity_m_s'])-truth[i,7])*1000)
            acceleration.append(abs(float(row['acceleration_m_s2'])+.025)*1000)
        else:assert not row['velocity_m_s'] and not row['acceleration_m_s2'] and not row['direction']
        if row['prediction_valid']=='1' and i+1<len(rows):prediction.append(abs(float(row['s_next_m'])-true_s[i+1])*1000)
        elif row['prediction_valid']=='0':assert not row['s_next_m'] and not row['next_sigma_m']
    invalid=invalid_homed|invalid_direction|missing|set(range(70,120))
    for i,row in enumerate(faults):
        if i in invalid:assert row['theta_valid']=='0' and row['observation_accepted']=='0' and row['observation_used']=='0'
    assert faults[20]['status']=='prediction_only' and faults[35]['status']=='prediction_only' and faults[50]['status']=='prediction_only'
    assert faults[-1]['status']=='lost' and not faults[-1]['s_m'] and not faults[-1]['s_next_m']
    assert all(row['accepted']=='1' for row in legacy),'Default free-XYZ compatibility regressed'
    indexed=list(csv.DictReader((out/'index_normal/rail_state.csv').open()));index_fault=list(csv.DictReader((out/'index_fault/rail_state.csv').open()))
    assert len(indexed)==len(index_fault)==120 and all(None not in r for r in indexed+index_fault)
    assert all(r['theta_reason']=='waiting_for_index' and r['observation_accepted']=='0' for r in indexed[:3])
    assert all(r['theta_valid']=='1' and r['observation_accepted']=='1' and r['index_reference_valid']=='1' and r['reference_count']==str(anchor) for r in indexed[3:])
    indexed_pixels=list(csv.DictReader((out/'index_normal/glints.csv').open()))
    assert all(None not in r for r in indexed_pixels)
    assert all(r['image_accepted']=='1' and r['accepted']=='0' and not r['camera_x_m'] and r['p1x'] for r in indexed_pixels[:3])
    assert all(r['theta_reason']=='index_mismatch' and r['observation_accepted']=='0' for r in index_fault[70:])
    assert index_fault[-1]['status']=='lost' and not index_fault[-1]['s_next_m']
    # Fixed synthetic acceptance limits are smoke-test limits, not hardware requirements.
    assert max(observed)<.2 and max(filtered)<.2
    result=dict(status='PASS',frames=len(rows),encoder=dict(ppr=enc['pulses_per_revolution'],multiplier=enc['decode_multiplier'],count=count,step_deg=step*180/math.pi),
        accepted=sum(r['observation_accepted']=='1' for r in rows),updated=sum(r['observation_used']=='1' for r in rows),
        observed_position_mm=describe(observed),filtered_position_mm=describe(filtered),velocity_mm_s=describe(velocity),acceleration_mm_s2=describe(acceleration),
        next_frame_position_mm=describe(prediction),native_process_ms_after_first10=describe([float(r['process_ms']) for r in native[10:]]),
        warmup_frames=sum(r['status']=='warming_up' for r in rows),
        fault_expected_invalid_frames=len(invalid),fault_final_state=faults[-1]['status'],legacy_compatibility_accepted=sum(r['accepted']=='1' for r in legacy),
        z_index=dict(waiting_frames=3,accepted_after_reference=sum(r['observation_accepted']=='1' for r in indexed),reference_count=str(anchor),fault_first_frame=70,fault_final_state=index_fault[-1]['status']),
        input_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        qualification='One fixed-pitch synthetic replay. Derivatives are along-rail relative to the carrier. Encoder counts and timestamp stream are synthetic, exposure unmapped, exact preset calibration. Position/velocity truth has rounded text precision. No real sensor/encoder/Jetson validation.')
    (out/'validation.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True,layout='constrained');t=np.array([float(r['time_s']) for r in rows])
    axes[0].plot(t,observed,label='Raw along-rail position');axes[0].plot(t,filtered,label='Filtered position');axes[0].set(ylabel='Absolute error (mm)',title='Native glints + x4 encoder counts + along-rail CVA filter');axes[0].legend()
    v=[float(r['velocity_m_s']) if r['derivatives_valid']=='1' else np.nan for r in rows];a=[float(r['acceleration_m_s2']) if r['derivatives_valid']=='1' else np.nan for r in rows]
    axes[1].plot(t,np.array(v)*1000,label='Estimated');axes[1].plot(t,truth[:,7]*1000,'--',label='Truth');axes[1].set(ylabel='Velocity (mm/s)');axes[1].legend()
    axes[2].plot(t,np.array(a)*1000,label='Estimated');axes[2].axhline(-25,ls='--',color='orange',label='Truth');axes[2].set(ylabel='Acceleration (mm/s²)',xlabel='Frame reference time (s)');axes[2].legend()
    fig.savefig(out/'native-rail.png',dpi=160);plt.close(fig);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
