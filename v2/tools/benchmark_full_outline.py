"""Matched comparison of partial/full silhouette fitting and guarded glint recovery."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark_outline_fallback import EMPTY, HALF, SHORT
from benchmark_rail_recovery import digest
from comparison_metrics import describe


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def run(exe, video, rig, encoder, timestamps, timing, track, out, flags):
    subprocess.run([str(exe), '--input', str(video), '--rig', str(rig), '--output', str(out),
                    '--encoder', str(encoder), '--timestamps', str(timestamps),
                    '--timing-profile', str(timing), '--track-rig', str(track),
                    '--rail-recovery', *flags], check=True)
    return rows(out / 'glints.csv'), rows(out / 'rail_state.csv')


def outline_metrics(trace, truth, hidden_glints):
    selected = {i for i, row in enumerate(trace)
                if row['observation_source'] == 'outline' and row['observation_used'] == '1'}
    errors = [abs(float(trace[i]['s_observed_m']) - truth[i])*1000 for i in sorted(selected)]
    prediction = [abs(float(trace[i]['s_next_m']) - truth[i+1])*1000 for i in sorted(hidden_glints)
                  if trace[i]['prediction_valid'] == '1']
    return dict(outline_updates=len(selected), within_test_window=len(selected & hidden_glints),
                accepted_indices=sorted(selected), raw_mm=describe(errors), next_mm=describe(prediction),
                outline_ms=describe([float(r['outline_ms']) for r in trace if float(r['outline_ms'])>0]))


def guard_metrics(pixels, states, truth, eligible):
    accepted = {i for i, row in enumerate(states) if row['observation_accepted'] == '1'}
    return dict(valid_window_accepts=len(accepted & eligible),
                false_accepts=sum(i not in eligible or abs(float(states[i]['s_observed_m'])-float(truth[i]))>.001
                                  for i in accepted),
                false_updates=sum(states[i]['observation_used']=='1' for i in accepted - eligible),
                confirmed_frames=[i for i, row in enumerate(pixels) if row['tracking_source']=='rail_recovery'],
                unverified_frames=[i for i, row in enumerate(pixels) if row['recovery_status']=='outline_unverified'],
                recovery_ms=describe([float(r['recovery_ms']) for r in pixels if float(r['recovery_ms'])>0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('partial', 'full', 'dynamic', 'steel', 'steel-truth', 'fixed-rig', 'fixed-encoder',
                 'fixed-timestamps', 'fixed-timing', 'recovery-fixtures', 'clean', 'track', 'output'):
        p.add_argument('--'+name, required=True, type=lambda v: Path(v).resolve())
    args = p.parse_args()
    out = args.output
    cfg = json.loads(args.track.read_text())
    fixed_truth = ((np.loadtxt(args.steel_truth, encoding='utf-8-sig')[:, [2,4]] - cfg['pivot_m'])
                   @ np.array([2**-.5, -2**-.5]))
    dynamic_truth = np.array([float(r['s_m']) for r in rows(args.dynamic / 'truth.csv')])
    inputs = [
        ('dynamic', args.dynamic / 'input.mkv', args.dynamic / 'rig.json', args.dynamic / 'encoder.csv',
         args.dynamic / 'timestamps.csv', args.dynamic / 'timing.json', dynamic_truth, SHORT),
        ('steel', args.steel, args.fixed_rig, args.fixed_encoder, args.fixed_timestamps, args.fixed_timing,
         fixed_truth, {i for j in (20,55,80) for i in range(j,j+4)}),
    ]
    result = {'partial_sha256':digest(args.partial), 'full_sha256':digest(args.full)}
    for name, video, rig, enc, ticks, timing, truth, hidden_glints in inputs:
        data = result[name] = {'input_sha256':digest(video)}
        traces = {}
        for mode, exe in [('partial',args.partial), ('full',args.full)]:
            _, states = run(exe, video, rig, enc, ticks, timing, args.track, out / name / mode, ['--outline-fallback'])
            assert len(states)==len(truth) and all(None not in r for r in states)
            data[mode] = outline_metrics(states, truth, hidden_glints)
            traces[mode] = states
            if name=='dynamic':
                assert not any(states[i]['observation_used']=='1' for i in EMPTY | HALF)
                assert all(states[i]['state']=='invalid' and not states[i]['s_next_m'] for i in range(84,90))
        common = sorted(set(data['partial']['accepted_indices']) & set(data['full']['accepted_indices']))
        data['common_raw_mm'] = {
            mode: describe([abs(float(states[i]['s_observed_m']) - truth[i])*1000 for i in common])
            for mode, states in traces.items()
        }
    for name, video, rig, eligible in [
        ('single_reflection', args.recovery_fixtures / 'single_reflection.mkv', args.fixed_rig, set(range(120))-set(range(6,56))),
        ('wrong_seed', args.clean, args.recovery_fixtures / 'wrong-seed.json', set(range(120))),
    ]:
        data = result[name] = {'input_sha256':digest(video)}
        for mode, options in [('unguarded',[]),('guarded',['--outline-verify-recovery'])]:
            pixels, states = run(args.full, video, rig, args.fixed_encoder, args.fixed_timestamps,
                                 args.fixed_timing, args.track, out / name / mode, options)
            data[mode] = guard_metrics(pixels, states, fixed_truth, eligible)
    out.mkdir(parents=True, exist_ok=True)
    assert result['dynamic']['full']['within_test_window'] == 4
    assert result['steel']['full']['within_test_window'] >= 8
    assert result['single_reflection']['unguarded']['false_accepts'] > 0
    assert result['single_reflection']['guarded']['false_accepts'] == 0
    assert result['single_reflection']['guarded']['valid_window_accepts'] >= 60
    assert result['wrong_seed']['guarded']['valid_window_accepts'] >= 105
    assert result['wrong_seed']['guarded']['false_accepts'] == 0
    (out / 'summary.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
