"""Subprocess-only adapter around an unmodified, hash-checked App runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    frozen = json.loads((args.runtime/'frozen-manifest.json').read_text(encoding='utf-8'))
    for name, digest in frozen['runtime_sha256'].items():
        path = (args.runtime/name).resolve()
        if not path.is_relative_to(args.runtime.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen runtime was modified: '+name)
    # Deliberate isolated process: all old absolute imports must resolve to the
    # archive, never to already-imported candidate modules in the parent.
    sys.path.insert(0, str(args.runtime))
    from benchmark_glint_pipeline import Postprocess
    import benchmark_glint_pipeline
    if Path(benchmark_glint_pipeline.__file__).resolve().parent != args.runtime.resolve():
        raise ValueError('Frozen baseline resolved to another module tree')
    from white_glint import detect_white_glint
    from replay_dataset import ReplayDataset, read_jsonl, pixel_sha256, summarize_rows
    from roi_geometry import scene_for_roi
    cv2.setNumThreads(1)
    source = ReplayDataset(args.dataset)
    cached = read_jsonl(args.cache)
    if len(cached) != source.count:
        raise ValueError('Cached inference does not cover every input frame')
    fixture = dict(crop_xywh=source.roi, scene_xyxy=scene_for_roi(source.roi),
                   diagnostics=True, merge_shared_glint=True, identity_audit=True,
                   detector_config=dict(threshold=240, minimum_peak=245, inner_fraction=.42,
                     minimum_area=3, maximum_box_area_fraction=.15, close_kernel=1,
                     competing_ratio=.8, competing_distance_px=3.))
    post = Postprocess(fixture, detect_white_glint)
    rows = []
    for (sample, raw), cache in zip(source.frames(), cached):
        fid, timestamp = sample['frame_id'], sample['read_return_ns']
        if (cache['frame'] != fid or cache['pts'] != timestamp or cache['pixel_sha256'] != pixel_sha256(raw)
                or cache['input_identity'] != source.identity):
            raise ValueError('Cached inference belongs to a different image or timestamp')
        start = time.perf_counter_ns()
        frame = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
        converted = time.perf_counter_ns()
        old_sample = dict(frame=fid, time_s=timestamp/1e9, pts=timestamp, time_base=[1, 1_000_000_000])
        objects = np.array(cache['objects'], np.float64).reshape(-1, 5)
        result = post(old_sample, frame, objects)
        done = time.perf_counter_ns()
        missing_reason = result['reason'] if result['coarse_center'] is not None else result['lock_reason']
        rows.append(dict(schema='aim-tracking-replay-row-v1', strategy='legacy_v051', frame_id=fid,
            read_return_ns=timestamp, point_full=result['raw_glint_center'], state=result['state'],
            stage='YOLO_GLINT' if result['raw_glint_center'] is not None else 'NONE',
            reason=result['reason'] if result['raw_glint_center'] is not None else missing_reason,
            reason_chain=dict(coarse_gate=result['glint_gate_reason'], association=result['lock_reason'], pixel=result['reason']),
            algorithm_ms=(done-converted)/1e6, frame_conversion_ms=(converted-start)/1e6,
            chosen_box=result.get('chosen_coarse', {}).get('box') if result.get('chosen_coarse') else None,
            evidence=result, prediction_used=False, ball_center_valid=False, angle_valid=False,
            identity_qualified=False, inference_source='PC ONNX cached proposals, not CAM2 NPU'))
    args.output.write_text(''.join(json.dumps(r, allow_nan=False, separators=(',', ':'))+'\n' for r in rows), encoding='utf-8')
    source.close()
    print(json.dumps(summarize_rows(rows), allow_nan=False))


if __name__ == '__main__':
    main()
