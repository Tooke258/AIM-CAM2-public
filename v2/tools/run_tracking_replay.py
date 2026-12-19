"""Reproducible PC comparison: frozen v0.5.1, direct glint, parallel PC model.

This command never opens a camera, contacts CAM2 or installs an App.
Existing ONNX model/runtime must be supplied; no downloads or training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict

import cv2
import numpy as np

from async_yolo import LatestYolo
from glint_priority_tracker import GlintPriorityTracker, GlintPriorityConfig
from pc_yolo26_backend import PcYolo26, create_pc_backend
from replay_dataset import ReplayDataset, pixel_sha256, read_jsonl, summarize_rows, statistics
from roi_geometry import scene_for_roi
from tracking_replay_metrics import compare_rows, evaluate_annotations, review_candidates


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def freeze_runtime(package, destination):
    """Verify the entire real App ZIP, then extract only its unmodified Python."""
    destination.mkdir(exist_ok=False)
    with zipfile.ZipFile(package) as archive:
        manifests = [n for n in archive.namelist() if n.endswith('/manifest.json')]
        if len(manifests) != 1:
            raise ValueError('Expected one App manifest')
        prefix = manifests[0][:-len('manifest.json')]
        manifest = json.loads(archive.read(manifests[0]))
        yaml = archive.read(prefix+'app.yaml').decode()
        if 'version: 0.5.1' not in yaml.splitlines():
            raise ValueError('Frozen reference must be the original v0.5.1 package')
        copied = {}
        for name, digest in manifest['files'].items():
            payload = archive.read(prefix+name)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError('Frozen package manifest mismatch: '+name)
            if name.startswith('runtime/') and name.endswith('.py'):
                leaf = name[len('runtime/'):]
                if Path(leaf).name != leaf:
                    raise ValueError('Unexpected nested frozen module')
                (destination/leaf).write_bytes(payload)
                copied[leaf] = digest
        if 'benchmark_glint_pipeline.py' not in copied:
            raise ValueError('Frozen reference runtime missing')
        result = dict(package=str(package.resolve()), package_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
                      verified_payload_files=len(manifest['files']), runtime_sha256=copied,
                      frozen_model_sha256={n: h for n, h in manifest['files'].items() if n.endswith('.axmodel')})
        write_json(destination/'frozen-manifest.json', result)
        return result


def make_cache(source, backend, destination):
    with destination.open('w', encoding='utf-8') as out:
        for sample, raw in source.frames():
            result = backend(raw, sample['frame_id'], sample['read_return_ns'])
            result.update(input_identity=source.identity, pixel_sha256=pixel_sha256(raw))
            out.write(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    return read_jsonl(destination)


def candidate_rows(source, model, output, parallel, threads):
    roi = source.roi
    offset = np.array(roi[:2], float)
    scene = scene_for_roi(roi)
    corridor = [scene[0]-roi[0], scene[1]-roi[1], scene[2]-roi[0], scene[3]-roi[1]]
    tracker = GlintPriorityTracker(corridor, config=GlintPriorityConfig(nominal_frame_interval_s=1/source.fps))
    branch = None
    rows = []
    metadata = dict(mode='real PC parallel model' if parallel else 'PC glint only', corridor_full=scene,
                    tracker_config=asdict(tracker.config), detector_config=asdict(tracker.detector_config))
    try:
        if parallel:
            branch = LatestYolo((roi[3]*3//2, roi[2]), create_pc_backend,
                                dict(model=str(model), width=roi[2], height=roi[3], threads=threads))
            metadata['backend'] = branch.start()
        epoch = time.monotonic_ns()
        source0 = source.rows[0]['read_return_ns']
        for sample, raw in source.frames():
            due = epoch+sample['read_return_ns']-source0
            # The parallel experiment follows the original *read-return* cadence.
            # It does not infer exposure timing or enforce nominal fixed periods.
            if parallel:
                remaining = (due-time.monotonic_ns())/1e9
                if remaining > 0:
                    time.sleep(remaining)
            dispatched = time.monotonic_ns()
            begin = time.perf_counter_ns()
            bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
            converted = time.perf_counter_ns()
            offer_started = time.perf_counter_ns()
            admitted = branch.offer(raw, sample['frame_id'], sample['read_return_ns']) if branch else False
            offer_done = time.perf_counter_ns()
            result = tracker.step(bgr, sample['frame_id'], sample['read_return_ns'],
                                  async_yolo=branch.lookup if branch else None)
            done = time.perf_counter_ns()
            point = result['raw_glint_center']
            rows.append(dict(schema='aim-tracking-replay-row-v1', strategy='parallel_pc' if parallel else 'glint_v3',
                frame_id=sample['frame_id'], read_return_ns=sample['read_return_ns'],
                point_full=(np.asarray(point)+offset).tolist() if point is not None else None,
                state=result['state'], stage=result['stage'], reason=result['reason'],
                algorithm_ms=(done-offer_done)/1e6, frame_conversion_ms=(converted-begin)/1e6,
                offer_ms=(offer_done-offer_started)/1e6, admitted=admitted,
                wall_dispatch_lateness_ms=max(0., (dispatched-due)/1e6) if parallel else None,
                wall_completion_lateness_ms=max(0., (time.monotonic_ns()-due)/1e6) if parallel else None,
                evidence=result, evidence_coordinate_space='ROI local; point_full is full-source',
                prediction_used=False, ball_center_valid=False, angle_valid=False, identity_qualified=False))
        if branch:
            # Only drain after all timed main-path observations, never per frame.
            time.sleep(.15)
    finally:
        if branch:
            metadata['branch_shutdown'] = branch.close()
    output.write_text(''.join(json.dumps(r, allow_nan=False, separators=(',', ':'))+'\n' for r in rows), encoding='utf-8')
    return rows, metadata


def run(args):
    if args.dependency_dir:
        sys.path.append(str(args.dependency_dir.resolve()))
    cv2.setNumThreads(1)
    with ReplayDataset(args.dataset) as source:
        return run_source(args, source)


def run_source(args, source):
    if source.intake_review.get('use_as_tracking_benchmark') is False and args.role != 'diagnostic':
        raise ValueError('Intake review excludes this material from tracking benchmarks; use --role diagnostic')
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'input-manifest.json', source.manifest())
    frozen = freeze_runtime(args.baseline_zip, args.output/'frozen-v051-runtime')
    backend = PcYolo26(args.model, source.roi[2], source.roi[3], args.model_threads)
    write_json(args.output/'model.json', backend.info)
    cache = make_cache(source, backend, args.output/'model-proposals.jsonl')
    write_json(args.output/'model-proposals-manifest.json', dict(input_identity=source.identity,
        model_sha256=backend.info['model_sha256'], frames=len(cache),
        cache_sha256=hashlib.sha256((args.output/'model-proposals.jsonl').read_bytes()).hexdigest()))
    backend.close()
    command = [sys.executable, str(Path(__file__).with_name('frozen_glint_replay.py')),
        '--dataset', str(source.directory), '--runtime', str(args.output/'frozen-v051-runtime'),
        '--cache', str(args.output/'model-proposals.jsonl'), '--output', str(args.output/'legacy_v051.jsonl')]
    worker = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
    (args.output/'frozen-worker.log').write_text(worker.stdout+worker.stderr, encoding='utf-8')
    if worker.returncode:
        raise RuntimeError('Frozen baseline replay failed: '+worker.stderr[-2000:])
    streams = {'legacy_v051': read_jsonl(args.output/'legacy_v051.jsonl')}
    streams['glint_v3'], direct_meta = candidate_rows(source, args.model, args.output/'glint_v3.jsonl', False, args.model_threads)
    streams['parallel_pc'], parallel_meta = candidate_rows(source, args.model, args.output/'parallel_pc.jsonl', True, args.model_threads)
    expected = [(r['frame_id'], r['read_return_ns']) for r in source.rows]
    for name, rows in streams.items():
        if [(r['frame_id'], r['read_return_ns']) for r in rows] != expected:
            raise ValueError(name+' changed the source frame sequence')
    comparisons = {}
    names = list(streams)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            comparisons[name+'__'+other] = compare_rows(streams[name], streams[other])
    cases = review_candidates(streams, comparisons)
    annotations = read_jsonl(args.annotations) if args.annotations else []
    template = []
    by_id = {r['frame_id']: r for r in source.rows}
    for frame, triggers in sorted(cases.items()):
        template.append(dict(frame_id=frame, read_return_ns=by_id[frame]['read_return_ns'],
            input_identity=source.identity, triggers=sorted(triggers), review_status='unreviewed',
            reference_kind=None, glint_visible=None, ball_region_full_xyxy=None,
            glint_region_full_xyxy=None, glint_center_full=None, manual_uncertainty_px=None, comment=''))
    (args.output/'review-template.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in template), encoding='utf-8')
    for annotation in annotations:
        if annotation.get('input_identity') != source.identity:
            raise ValueError('Annotations belong to a different input sequence')
    source.verify_unchanged()
    summary = dict(schema='aim-tracking-replay-summary-v1', completed=True, input=source.manifest(),
        role=args.role, held_out_independence_verified=False,
        algorithms={name:summarize_rows(rows) for name, rows in streams.items()},
        pairwise=comparisons, manual_review={name:evaluate_annotations(rows, annotations) for name, rows in streams.items()},
        review_cases=len(template), frozen_reference=frozen, direct=direct_meta, parallel=parallel_meta,
        cached_pc_model_ms=statistics([r['model_pipeline_ms'] for r in cache]),
        pc_model_vs_cam2_npu_equivalence_verified=False, camera_opened=False, cam2_contacted=False,
        qualification='Raw glint only; no identity truth, calibrated ball center, angle or metric position',
        timing_scope='PC postprocessing only. Parallel branch is real ORT CPU concurrency; not NPU timing')
    write_json(args.output/'summary.json', summary)
    if not args.no_video:
        from render_tracking_replay import render
        render(source, streams, args.output/'comparison.mp4', cases)
    print(json.dumps(dict(output=str(args.output.resolve()), frames=source.count,
        current={n:s['current_observations'] for n,s in summary['algorithms'].items()},
        review_cases=len(template), cam2_contacted=False)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--baseline-zip', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dependency-dir', type=Path)
    parser.add_argument('--model-threads', type=int, default=2)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--role', choices=('development', 'held-out-candidate', 'diagnostic'), default='development')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.model_threads <= 8:
        parser.error('--model-threads must be 1..8')
    run(args)


if __name__ == '__main__':
    main()
