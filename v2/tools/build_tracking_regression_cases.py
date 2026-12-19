"""Freeze documented failures as image-bound cases, not invented ground truth."""
import argparse
import json
import math
from pathlib import Path

import cv2
from direct_white_glint import DirectGlintConfig, detect_direct_glint
from replay_dataset import ReplayDataset, read_jsonl, pixel_sha256


def build(source, sparse, results, destination):
    destination.mkdir(parents=True, exist_ok=False)
    (destination/'images').mkdir()
    streams = {name: read_jsonl(results/(name+'.jsonl')) for name in ('legacy_v051', 'glint_v3')}
    cache = read_jsonl(results/'model-proposals.jsonl')
    cases = []
    def add(dataset, index, category, evidence, checks):
        row = dataset.rows[index]
        case_id = '%s-F%06d-%s' % ('continuous' if dataset.continuous else 'sparse', row['frame_id'], category)
        raw = dataset.raw[index]
        path = destination/'images'/(case_id+'.png')
        if not cv2.imwrite(str(path), cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)):
            raise OSError('Case image write failed')
        if not all(checks.values()):
            raise ValueError('Regression evidence no longer reproduces: '+case_id)
        cases.append(dict(case_id=case_id, category=category, frame_id=row['frame_id'],
            read_return_ns=row['read_return_ns'], input_identity=dataset.identity,
            roi_xywh=dataset.roi, source_kind=dataset.kind,
            continuous_replay_available=dataset.continuous, raw_nv21_sha256=pixel_sha256(raw),
            raw_roi_png=str(path.resolve()), evidence=evidence, numerical_checks=checks,
            review_status='unreviewed', independent_identity_ground_truth=False))

    # Old-rule misses have exact same current pixels and a model proposal audit.
    for i, (old, new, model) in enumerate(zip(streams['legacy_v051'], streams['glint_v3'], cache)):
        if old['point_full'] is None and new['point_full'] is not None:
            top = max((p[4] for p in model['objects']), default=None)
            add(source, i, 'coarse-gate-missing',
                dict(old_reason=old['reason'], maximum_decoded_confidence=top,
                     new_current_glint=new['point_full'], source_backend='PC ONNX, not CAM2 NPU'),
                dict(old_has_no_current=True, new_has_current=True,
                     no_proposal_or_below_035=top is None or top < .35))

    # This is geometric support exclusion on a known full-sequence frame.
    for i, row in enumerate(source.rows):
        if row['frame_id'] == 336:
            new = streams['glint_v3'][i]['point_full']
            old_support = [59, 540, 1905, 640]
            add(source, i, 'narrow-corridor',
                dict(old_full_support=old_support, new_current_glint=new,
                     note='A point outside support cannot be observed there; not an independent sphere-center label'),
                dict(new_current_exists=new is not None,
                     new_point_outside_old_support=new is not None and not (
                         old_support[0] <= new[0] < old_support[2] and old_support[1] <= new[1] < old_support[3])))

    old_rows = read_jsonl(sparse.directory/'observations.jsonl')
    by_frame = {r['frame']: r for r in old_rows}
    sample_index = {r['frame_id']: i for i, r in enumerate(sparse.rows)}
    for frame in (497, 1046, 1693):
        if frame not in sample_index:
            continue
        row = by_frame[frame]
        prior = next(r for r in reversed(old_rows[:frame]) if r['raw_glint_center'] is not None)
        age = (row['pts']-prior['pts'])/1e9
        floor = (frame-prior['frame'])/30
        old_limit, floored_limit = 2500*age+8, 2500*max(age, floor)+8
        admitted = []
        for search in row['searches']:
            if search['stage'] != 'YOLO_ASSIST':
                continue
            for candidate in search['candidates']:
                displacement = math.dist(prior['raw_glint_center'], candidate['center'])
                if old_limit < displacement <= floored_limit:
                    admitted.append(dict(point_full=candidate['center'], displacement_px=displacement))
        add(sparse, sample_index[frame], 'compressed-read-motion-gate',
            dict(previous_observed_frame=prior['frame'], read_age_ms=age*1000,
                 old_motion_limit_px=old_limit, nominal_floor_limit_px=floored_limit,
                 candidates_admitted_only_after_floor=admitted,
                 note='Candidate arithmetic, not an exposure interval or manual identity truth'),
            dict(read_interval_is_compressed=age < floor, gate_contradiction_reproduced=bool(admitted)))

    weak_cfg = DirectGlintConfig(maximum_area=256, minimum_mean_excess=0.)
    strong_cfg = DirectGlintConfig(maximum_area=256, minimum_mean_excess=12.)
    for frame in (1697, 1727):
        if frame not in sample_index:
            continue
        index = sample_index[frame]
        row = by_frame[frame]
        local = next(s for s in row['searches'] if s['stage'] == 'LOCAL')
        x, y, _, _ = sparse.roi
        rect = [local['rect'][0]-x, local['rect'][1]-y, local['rect'][2]-x, local['rect'][3]-y]
        image = cv2.cvtColor(sparse.raw[index], cv2.COLOR_YUV2BGR_NV21)
        weak = detect_direct_glint(image, rect, weak_cfg)
        strong = detect_direct_glint(image, rect, strong_cfg)
        unsupported = [c for c in weak['candidates'] if c['mass']/c['area_px'] < 12]
        remaining = {tuple(c['box']) for c in strong['candidates']}
        add(sparse, index, 'weak-white-patch',
            dict(original_local_support_full=local['rect'], weak_candidates=unsupported,
                 strong_candidates=strong['candidates'],
                 note='Same pixels and same search support; mean-brightness rejection only, no continuous replay of sampled frames'),
            dict(weak_patches_present=bool(unsupported),
                 weak_patches_rejected=all(tuple(c['box']) not in remaining for c in unsupported)))

    result = dict(schema='aim-tracking-regression-cases-v1', cases=cases,
        continuous_source=source.manifest(), sparse_source=sparse.manifest(),
        all_numerical_checks_passed=True, manual_identity_ground_truth=False,
        sparse_warning='Only saved event frames are available; do not feed them as a dense original sequence')
    (destination/'cases.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuous', required=True, type=Path)
    parser.add_argument('--sparse', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with ReplayDataset(args.continuous) as source, ReplayDataset(args.sparse, allow_sparse=True) as sparse:
        if sparse.continuous:
            raise ValueError('Expected sparse historical event material')
        result = build(source, sparse, args.results, args.output)
    print(json.dumps(dict(cases=len(result['cases']), numerical_checks_passed=True, manual_truth=False)))


if __name__ == '__main__':
    main()
