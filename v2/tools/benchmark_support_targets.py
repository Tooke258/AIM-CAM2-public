"""Paired-target replay; tray selection and manual-seed diagnostics stay separate."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from benchmark_support_circle import summary
from refine_support_circle import refine_support_circle


def inside(point, rect):
    x, y, w, h = rect
    return x <= point[0] < x+w and y <= point[1] < y+h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--coarse', type=Path, required=True)
    p.add_argument('--targets', type=Path, required=True)
    p.add_argument('--setting', default='full320')
    p.add_argument('--library', type=Path)
    p.add_argument('--refiner',choices=('circle','ellipse','hybrid'),default='circle')
    p.add_argument('--radius-range',nargs=2,type=int,default=[40,62])
    p.add_argument('--tracking', action='store_true')
    p.add_argument('--manual-seeds', action='store_true', help='Diagnostic only; not detector performance')
    p.add_argument('--verify-candidates', action='store_true', help='Verify up to eight coarse candidates; reject separated valid centers')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.tracking and a.refiner=='ellipse':p.error('Standalone ellipse uses independent acquisition')
    if a.library and a.refiner!='circle':p.error('Native library implements circle only')
    refine = refine_support_circle
    if a.refiner=='ellipse':
        from refine_support_ellipse import refine_support_ellipse
        refine=refine_support_ellipse
    if a.refiner=='hybrid':
        from refine_support_boundary import refine_support_boundary
        refine=refine_support_boundary
    if a.library:
        from support_circle_native import NativeSupportCircle
        refine = NativeSupportCircle(a.library)
    from functools import partial
    refine=partial(refine,radius_range=a.radius_range)
    cv2.setNumThreads(1)
    targets = json.loads(a.targets.read_text())['targets']
    width, height = json.loads((a.capture/'capture.json').read_text())['delivered_size']
    records = json.loads(a.coarse.read_text())['frames']
    detections = {Path(r['path']).stem:r['candidates'] for r in records
                  if r.get('setting', 'full320') == a.setting}
    previous = {t['name']:None for t in targets}
    rows = []
    files = sorted(a.capture.glob('frame_*.nv21'))
    # Warm only kernels, never transfer this state into the measured run.
    if files:
        gray = np.fromfile(files[0], np.uint8, count=width*height).reshape(height, width)
        for t in targets:
            for _ in range(3):
                refine(gray, t['diagnostic_seed'])
    for file in files:
        gray = np.fromfile(file, np.uint8, count=width*height).reshape(height, width)
        for t in targets:
            candidates = []
            for c in detections.get(file.stem, []):
                x, y, z, w = c['box']
                center = ((x+z)/2, (y+w)/2)
                if c['confidence'] >= .20 and 60 <= (z-x+w-y)/2 <= 130 and inside(center, t['tray_rect']):
                    candidates.append(c)
            selected = max(candidates, key=lambda c:c['confidence']) if candidates else None
            seed = t['diagnostic_seed'] if a.manual_seeds else (
                [(selected['box'][0]+selected['box'][2])/2,
                 (selected['box'][1]+selected['box'][3])/2] if selected else None)
            row = dict(frame=file.name, target=t['name'], seed=seed,
                       selected=selected, eligible_candidates=len(candidates),
                       coarse_in_review_rect=inside([(selected['box'][0]+selected['box'][2])/2,
                           (selected['box'][1]+selected['box'][3])/2], t['review_rect']) if selected else False)
            if seed is None:
                previous[t['name']] = None
                rows.append(row | dict(result=[None, 'NO COARSE CANDIDATE'], path='missing'))
                continue
            start = time.perf_counter()
            state = previous[t['name']]
            path = 'acquire'
            attempts = []
            if a.verify_candidates and not a.manual_seeds:
                result = (None, 'NO SUPPORTED CANDIDATE')
                nearby = [c for c in candidates if state and np.linalg.norm(
                    np.array([(c['box'][0]+c['box'][2])/2, (c['box'][1]+c['box'][3])/2])-state['center']) <= 12]
                if a.tracking and nearby:
                    path = 'continue'
                    selected = max(nearby, key=lambda c:c['confidence'])
                    seed = [(selected['box'][0]+selected['box'][2])/2, (selected['box'][1]+selected['box'][3])/2]
                    result = refine(gray, state['center'], support_ring_radius=state['candidates'][0]['support_ring_radius'])
                    attempts.append(dict(seed=state['center'], reason=result[1]))
                    if result[0] and result[0]['center'] is not None and np.linalg.norm(np.array(result[0]['center'])-seed) > 12:
                        result = (None, 'COARSE DISAGREEMENT')
                if not result[0] or result[0]['center'] is None:
                    path = 'reacquire' if state and a.tracking else 'acquire'
                    valid = []
                    for c in sorted(candidates, key=lambda c:-c['confidence'])[:8]:
                        b = c['box']; trial_seed = [(b[0]+b[2])/2, (b[1]+b[3])/2]
                        trial = refine(gray, trial_seed)
                        attempts.append(dict(seed=trial_seed, reason=trial[1]))
                        if trial[0] and trial[0]['center'] is not None:
                            valid.append((trial, c, trial_seed))
                    if valid:
                        result, selected, seed = valid[0]
                        if any(np.linalg.norm(np.array(v[0][0]['center'])-result[0]['center']) > 2 for v in valid[1:]):
                            result = (None, 'AMBIGUOUS TARGETS')
            elif a.tracking and state is not None:
                path = 'continue'
                result = refine(gray, state['center'], support_ring_radius=state['candidates'][0]['support_ring_radius'])
                if not result[0] or result[0]['center'] is None or np.linalg.norm(np.array(result[0]['center'])-seed) > 12:
                    path = 'reacquire'
                    result = refine(gray, seed)
            else:
                result = refine(gray, seed)
            previous[t['name']] = result[0] if result[0] and result[0]['center'] is not None else None
            center = previous[t['name']]['center'] if previous[t['name']] else None
            rows.append(row | dict(result=result, path=path, processing_ms=(time.perf_counter()-start)*1000,
                seed=seed, selected=selected, attempts=attempts,
                coarse_in_review_rect=inside([(selected['box'][0]+selected['box'][2])/2,
                    (selected['box'][1]+selected['box'][3])/2], t['review_rect']) if selected else False,
                seed_in_review_rect=inside(seed, t['review_rect']),
                center_in_review_rect=inside(center, t['review_rect']) if center else False))
    summaries = {}
    for t in targets:
        subset = [r for r in rows if r['target'] == t['name']]
        summaries[t['name']] = summary(subset) | dict(
            coarse_present=sum(r['selected'] is not None for r in subset),
            coarse_in_review_rect=sum(r.get('coarse_in_review_rect', False) for r in subset),
            center_in_review_rect=sum(r.get('center_in_review_rect', False) for r in subset))
    output = dict(setting=a.setting, backend='native' if a.library else 'python', tracking=a.tracking,
                  refiner=a.refiner,
                  manual_seeds_diagnostic=a.manual_seeds, radius_range=a.radius_range, search_px=12,
                  verify_candidates=a.verify_candidates,
                  config=targets, summary=summaries, frames=rows, cv2_version=cv2.__version__)
    a.output.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(summaries), flush=True)


if __name__ == '__main__':
    main()
