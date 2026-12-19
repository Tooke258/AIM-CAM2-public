"""Pairwise observations and explicit, opt-in manual truth evaluation."""
import math

from replay_dataset import statistics


def compare_rows(left, right, disagreement_px=3.):
    if len(left) != len(right):
        raise ValueError('Comparison needs exactly the same frame sequence')
    distances = []
    disagreements = []
    left_only = []
    right_only = []
    for a, b in zip(left, right):
        if (a['frame_id'], a['read_return_ns']) != (b['frame_id'], b['read_return_ns']):
            raise ValueError('Comparison frame/time mismatch')
        pa, pb = a['point_full'], b['point_full']
        if pa is not None and pb is not None:
            delta = math.dist(pa, pb)
            distances.append(delta)
            if delta > disagreement_px:
                disagreements.append(dict(frame_id=a['frame_id'], delta_px=delta))
        elif pa is not None:
            left_only.append(a['frame_id'])
        elif pb is not None:
            right_only.append(a['frame_id'])
    return dict(common_observations=len(distances), point_difference_px=statistics(distances),
                disagreements_over_threshold=disagreements, disagreement_threshold_px=disagreement_px,
                left_only=left_only, right_only=right_only, truth_based=False)


def evaluate_annotations(rows, annotations):
    """No annotation or an unreviewed candidate can establish correctness."""
    by_frame = {r['frame_id']: r for r in rows}
    counts = dict(reviewed_frames=0, visible_misses=0, observed_when_invisible=0,
                  ball_region_mismatch=0, glint_region_mismatch=0, reviewed_observations=0)
    errors = []
    seen = set()
    for annotation in annotations:
        if annotation.get('review_status') != 'reviewed':
            continue
        if annotation.get('reference_kind') != 'manual':
            raise ValueError('Only explicit manual references can score identity or precision')
        frame = annotation['frame_id']
        if frame in seen:
            raise ValueError('Duplicate reviewed frame')
        seen.add(frame)
        if frame not in by_frame:
            raise ValueError('Annotation refers to absent source frame')
        row = by_frame[frame]
        if annotation['read_return_ns'] != row['read_return_ns']:
            raise ValueError('Annotation timestamp mismatch')
        if annotation.get('glint_visible') is not None and type(annotation['glint_visible']) is not bool:
            raise ValueError('Visibility must be explicit boolean or unknown')
        counts['reviewed_frames'] += 1
        point = row['point_full']
        if point is None:
            counts['visible_misses'] += annotation.get('glint_visible') is True
            continue
        counts['reviewed_observations'] += 1
        counts['observed_when_invisible'] += annotation.get('glint_visible') is False
        for field, key in [('ball_region_full_xyxy', 'ball_region_mismatch'),
                           ('glint_region_full_xyxy', 'glint_region_mismatch')]:
            region = annotation.get(field)
            if region is not None:
                if len(region) != 4 or not all(math.isfinite(v) for v in region) or region[2] <= region[0] or region[3] <= region[1]:
                    raise ValueError('Invalid manual reference region')
                counts[key] += not (region[0] <= point[0] < region[2] and region[1] <= point[1] < region[3])
        center = annotation.get('glint_center_full')
        if center is not None:
            if len(center) != 2 or not all(math.isfinite(v) for v in center):
                raise ValueError('Invalid manual glint center')
            errors.append(math.dist(point, center))
    return dict(**counts, glint_center_error_px=statistics(errors),
                identity_correct_rate=None,
                note='Partial reviewed cases are not whole-sequence accuracy; no sphere-center or metric ground truth')


def review_candidates(streams, pairwise):
    """Select cases for humans, never assign automatic correct/incorrect labels."""
    cases = {}
    def add(frame, reason):
        cases.setdefault(frame, set()).add(reason)
    for name, rows in streams.items():
        for i, row in enumerate(rows):
            if row['point_full'] is None:
                add(row['frame_id'], name+':missing')
                if i:
                    add(rows[i-1]['frame_id'], name+':before-missing')
                if i+1 < len(rows):
                    add(rows[i+1]['frame_id'], name+':after-missing')
            elif row['stage'] not in ('LOCAL', 'YOLO_GLINT'):
                add(row['frame_id'], name+':reacquire-or-acquire')
            if row.get('evidence', {}).get('async_yolo', {}).get('used'):
                add(row['frame_id'], name+':async-current-pixel-search')
    for name, comparison in pairwise.items():
        for field in ('left_only', 'right_only'):
            for frame in comparison[field]:
                add(frame, name+':'+field)
        for case in comparison['disagreements_over_threshold']:
            add(case['frame_id'], name+':position-disagreement')
    return cases
