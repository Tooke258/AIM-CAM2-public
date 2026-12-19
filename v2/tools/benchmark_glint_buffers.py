"""Paired fixed dual-process buffer/FFI tests; actual same-frame NPU, GC enabled.

Same timing exclusions as benchmark_glint_pipeline. Input preparation is checked
byte-for-byte before timing. Baseline uses old pointer marshalling, per-frame
input allocation, and copied temporary heads. Profiles add one change at a time.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from benchmark_glint_pipeline import run_process, sha
from benchmark_glint_native import stats
from reusable_yolo_input import ReusableYoloInput


PROFILES = {
    'legacy': dict(address_arguments=False, reuse_input=False, transport='queue'),
    'address': dict(address_arguments=True, reuse_input=False, transport='queue'),
    'reuse': dict(address_arguments=True, reuse_input=True, transport='queue'),
    'borrow': dict(address_arguments=True, reuse_input=True, borrow_heads=True, transport='queue'),
    'mailbox': dict(address_arguments=True, reuse_input=True, transport='mailbox'),
    'mailbox_memmove': dict(address_arguments=True, reuse_input=True, transport='mailbox', copy_method='memmove'),
}


def reference_rgb(frame):
    tile = np.full((320, 320, 3), 114, np.uint8)
    tile[128:192] = cv2.resize(frame, (320, 64))
    return cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)


def check_outputs(reference, rows):
    assert len(reference) == len(rows)
    for x, y in zip(reference, rows):
        for key in ['frame', 'pts', 'time_base', 'npu_signature', 'npu_candidates',
                    'scene_candidates', 'gate_applied', 'state', 'lock_reason', 'reason',
                    'glint_calls', 'coarse_center', 'raw_glint_center']:
            assert x[key] == y[key], (x['frame'], key, x[key], y[key])


def repeat_trace(inputs, repetitions):
    """Keep source pixels/PTS; shift only tracking time across replay boundaries.

    A one-second tracking gap resets stale state at each repeat. This is a load
    endurance test using repeated evidence, not new motion or camera sampling.
    """
    if repetitions < 1 or not inputs:
        raise ValueError('Positive replay count and nonempty inputs required')
    period = inputs[-1][0]['time_s']-inputs[0][0]['time_s']+1.
    return [(dict(s, time_s=s['time_s']+index*period,
                  source_time_s=s['time_s'], replay_pass=index), im)
            for index in range(repetitions) for s, im in inputs]


def annotate_gc(run):
    first, last = run['rows'][0]['offer_ns'], run['rows'][-1]['done_ns']
    summary = {}
    for worker, profile in run['gc_profiles'].items():
        events = [e for e in profile['events'] if first <= e['begin_ns'] and e['end_ns'] <= last]
        summary[worker] = dict(collections=len(events), collected=sum(e['collected'] for e in events),
                               milliseconds=sum(e['ms'] for e in events), max_ms=max([e['ms'] for e in events], default=0.),
                               generations={str(g): sum(e['generation'] == g for e in events) for g in range(3)})
        for row in run['rows']:
            begin, end = (row['offer_ns'], row['a_done_ns']) if worker == 'a' else (row['a_done_ns']+round(row['queue_ms']*1e6), row['done_ns'])
            row['gc_'+worker+'_ms'] = sum(max(0, min(end, e['end_ns'])-max(begin, e['begin_ns'])) for e in events)/1e6
    run['gc_summary'] = summary
    return run


def summarize(runs):
    result = {}
    for profile in sorted({r['profile'] for r in runs}):
        selected = [r for r in runs if r['profile'] == profile]
        rows = [row for r in selected for row in r['rows']]
        keys = list(selected[0]['summary']) + ['gc_a_ms', 'gc_b_ms']
        result[profile] = dict(frames=len(rows), throughput_hz=len(rows)*1000/sum(r['wall_ms'] for r in selected),
                               metrics={k: stats([row[k] for row in rows]) for k in keys},
                               completion_interval_ms=stats([(b['done_ns']-a['done_ns'])/1e6 for r in selected for a, b in zip(r['rows'], r['rows'][1:])]),
                               gc={worker: dict(collections=sum(r['gc_summary'][worker]['collections'] for r in selected),
                                                collected=sum(r['gc_summary'][worker]['collected'] for r in selected),
                                                milliseconds=sum(r['gc_summary'][worker]['milliseconds'] for r in selected),
                                                max_ms=max(r['gc_summary'][worker]['max_ms'] for r in selected)) for worker in ['a', 'b']},
                               cpu_ms_per_frame={worker: sum(r['worker_thread_cpu_ms'][worker] for r in selected)/len(rows) for worker in ['a', 'b']})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['bundle', 'library', 'npu-model', 'reference', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cycles', type=int, default=2)
    p.add_argument('--source-hz', type=float, default=0.)
    p.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    p.add_argument('--trace-repeats', type=int, default=1, help='Reuse saved pixels; shift tracking time across replay boundaries, keep source PTS')
    a = p.parse_args()
    if a.output.exists() or a.cycles < 1 or a.trace_repeats < 1 or not np.isfinite(a.source_hz) or a.source_hz < 0 or len(set(a.profiles)) != len(a.profiles):
        raise ValueError('New output, unique profiles and valid repeat/rate required')
    available = os.sched_getaffinity(0)
    assert {0, 1} <= available
    os.sched_setaffinity(0, {0})
    cv2.setNumThreads(1)
    fixture = json.loads((a.bundle/'fixture.json').read_text())
    reference = json.loads(a.reference.read_text())
    assert fixture['crop_xywh'] == [400, 440, 1300, 260]
    assert sha(a.npu_model) == fixture['npu_model_sha256']
    inputs = []
    reusable = ReusableYoloInput(1300, 260)
    for sample in fixture['frames']:
        path = a.bundle/sample['path']
        assert sha(path) == sample['sha256']
        frame = cv2.imread(str(path))
        frame.setflags(write=False)
        np.testing.assert_array_equal(reusable.prepare(frame), reference_rgb(frame))
        inputs.append((sample, frame))
    unique_source_frames = len(inputs)
    inputs = repeat_trace(inputs, a.trace_repeats)
    reference = reference*a.trace_repeats
    from maix import image
    from maixcam2_yolo_raw import RawYOLO26
    mud = a.bundle/'native-glint-npu.mud'
    # The independently verified baseline bundle already owns this model config.
    assert a.npu_model.as_posix() in mud.read_text()
    detector = RawYOLO26(str(mud), integer_boxes=False)
    sdk_image = image.cv2image(reusable.prepare(inputs[0][1]), bgr=False, copy=False)
    for _ in range(12):
        detector.detect(sdk_image, conf_th=.2, iou_th=.7)
    runs = []
    for cycle in range(a.cycles):
        for profile in list(a.profiles)+list(reversed(a.profiles)):
            tuning = dict(PROFILES[profile], gc_profile=True, collect_before=True)
            run = run_process(inputs, fixture, detector, a.library, 0, 1, split=True, source_hz=a.source_hz, tuning=tuning)
            check_outputs(reference, run['rows'])
            run.update(profile=profile, cycle=cycle)
            annotate_gc(run)
            runs.append(run)
            print(json.dumps(dict(profile=profile, cycle=cycle, hz=run['throughput_hz'],
                                  age=run['summary']['age_ms'], prep=run['summary']['prep_ms'], gc=run['gc_summary'])), flush=True)
    enabled = {worker: all(r['gc_profiles'][worker]['enabled'] for r in runs) for worker in ['a', 'b']}
    output = dict(scope=__doc__, runs=runs, summary=summarize(runs), rgb_byte_identical=True,
                  exact_previous_frame_results=True, max_center_delta_px=0, collector_disabled=not all(enabled.values()),
                  collector_enabled=enabled, agent_changed_gc_policy=False,
                  unique_source_frames=unique_source_frames, trace_repeats=a.trace_repeats,
                  tracking_time_shifted_across_replays=a.trace_repeats > 1, source_pts_preserved=True,
                  fixture_sha256=sha(a.bundle/'fixture.json'), reference_sha256=sha(a.reference),
                  library_sha256=sha(a.library), npu_model_sha256=sha(a.npu_model), source_hz=a.source_hz,
                  source_sha256={name: sha(Path(__file__).parent/name) for name in ['benchmark_glint_buffers.py',
                      'benchmark_glint_pipeline.py', 'white_glint_native.py', 'reusable_yolo_input.py',
                      'gc_timing_probe.py', 'yolo26_head_decode.py', 'shared_stage_mailbox.py', 'owned_frame_copy.py', 'white_glint.py']})
    a.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(summary=output['summary'], agreement=True)), flush=True)


if __name__ == '__main__':
    main()
