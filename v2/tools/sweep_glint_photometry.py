"""Offline photometric sweep on saved NV21 samples; never accesses hardware.

Samples retain their original frame IDs/read-return times. This is neither a
full-frame-rate replay nor a live timing/accuracy qualification. Fixed recorded
searches are counterfactual probes; sparse tracker replays have their own history.
"""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

import cv2
import numpy as np

from centerline_glint_prior import CenterlinePrior, CenterlineGlintDetector
from direct_white_glint import DirectGlintConfig, detect_white_plane
from glint_priority_tracker import GlintPriorityConfig, GlintPriorityTracker


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


class LocalPhotometricHold:
    """Offline candidate: lower mean gate only for recent locked local scans."""
    def __init__(self, detector, corridor, hold_mean):
        self.detector = detector
        self.corridor = list(corridor)
        self.hold_mean = hold_mean
        self.tracker = None
        self.read_ns = None

    def __call__(self, white, rect, config):
        t = self.tracker
        recent = t is not None and self.read_ns is not None and t.observed_pts is not None and (
            0 <= (self.read_ns-t.observed_pts)/1e9 <= t.config.local_max_age_s)
        if recent and t.locked and list(rect) != self.corridor:
            config = replace(config, minimum_mean_excess=self.hold_mean)
        return self.detector(white, rect, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True,
                        help='Directory containing summary.json and preview.raw')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    src, out = args.capture.resolve(), args.output.resolve()
    if src == out or src in out.parents:
        raise ValueError('Keep generated analysis outside original capture')
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((src/'summary.json').read_text(encoding='utf-8'))
    observations = [json.loads(x) for x in (src/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    by_frame = {r['frame']: r for r in observations}
    samples = [json.loads(x) for x in (src/'preview-samples.jsonl').read_text(encoding='utf-8').splitlines()]
    meta = json.loads((src/'preview.json').read_text(encoding='utf-8'))
    raw_shape = tuple(meta['raw_shape'])
    expected = len(samples)*math.prod(raw_shape)
    if (src/'preview.raw').stat().st_size != expected:
        raise ValueError('Incomplete raw sample file')
    raws = np.memmap(src/'preview.raw', np.uint8, mode='r', shape=(len(samples), *raw_shape))
    p = summary['config']['source']['centerline_prior']
    prior = CenterlinePrior(**{k: p[k] for k in (
        'coefficients','width','band_rows','half_width_px','fitted_columns','fit_residual_p95_px')})
    corridor = list(summary['config'].get('corridor', [345,69,1739,150]))
    # Verify the effective recorded corridor rather than assume ROI equals lane.
    corridors = {tuple(s['rect']) for r in observations for s in r.get('searches', []) if s['stage']=='CORRIDOR'}
    if len(corridors) != 1:
        raise ValueError('Expected one frozen corridor')
    corridor = list(next(iter(corridors)))
    roi = meta['source_crop_xywh']
    base = DirectGlintConfig(maximum_area=256, minimum_mean_excess=9., batch_component_filter=True)
    mean_values = [12.,9.,8.,7.,6.,5.,4.,3.,0.]
    configs = [(f'w240-m{v:g}', replace(base, minimum_mean_excess=v)) for v in mean_values]
    configs += [(f'w{w}-m{v:g}', replace(base, threshold=w, minimum_mean_excess=v))
                for w in [236,232,228] for v in [9.,6.,4.]]

    def detector(white, rect, config):
        x0,y0,x1,y1 = rect
        return detect_white_plane(white[y0:y1,x0:x1], config, (x0,y0))

    gate = CenterlineGlintDetector(prior, detector)
    trackers = {}
    hold_detectors = {}
    temporal = {}
    # Width/height/motion limits remain those of the deployed tracker defaults.
    # No cached NPU frames are invented for unsaved images.
    pairs = [(9.,h) for h in [9.,8.,7.,6.,5.,4.,3.]]
    pairs += [(a,h) for a,h in [(8.,4.),(7.,4.),(6.,6.),(6.,5.),(6.,4.),(5.,5.),(5.,4.),(4.,4.)]]
    for acquire,hold in pairs:
        name = f'acquire{acquire:g}-hold{hold:g}'
        adaptive = LocalPhotometricHold(gate,corridor,hold)
        priority_config = GlintPriorityConfig(nominal_frame_interval_s=1/summary['config']['fps_requested'])
        trackers[name] = GlintPriorityTracker(corridor, replace(base,minimum_mean_excess=acquire), priority_config, detector=adaptive)
        adaptive.tracker = trackers[name]
        hold_detectors[name] = adaptive
        temporal[name] = []

    results = {name: [] for name,_ in configs}
    references = []
    review_frames = []
    for i,(sm,raw) in enumerate(zip(samples, raws)):
        frame = int(sm['frame'])
        row = by_frame[frame]
        bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
        white = bgr.min(axis=2)
        for name,config in configs:
            # Keep original search rectangles fixed; preserve stage ordering.
            probes = [gate(white, s['rect'], config) for s in row.get('searches', [])]
            chosen = next((r for r in probes if r['center'] is not None), None)
            lane = gate(white, corridor, config)
            results[name].append(dict(frame=frame, recorded_search_center=chosen['center'] if chosen else None,
                corridor_center=lane['center'], candidates=lane['candidates'], reason=lane['reason'],
                competing=len(lane['candidates'])>1))
        for name,tracker in trackers.items():
            hold_detectors[name].read_ns = row['pts']
            r = tracker.step(white, frame, int(row['pts']))
            temporal[name].append({k:r[k] for k in ['frame','pts','raw_glint_center','state','stage']})
        refs = row.get('raw_glint_center')
        references.append(dict(frame=frame, full_image_center=refs,
            roi_center=None if refs is None else [refs[0]-roi[0],refs[1]-roi[1]]))
        relaxed = results['w240-m0'][-1]
        cs = relaxed['candidates']
        ref = references[-1]['roi_center']
        if ref is not None:
            center = ref
        elif results['w232-m6'][-1]['corridor_center'] is not None:
            center = results['w232-m6'][-1]['corridor_center']
        else:
            center = [(corridor[0]+corridor[2])/2,(corridor[1]+corridor[3])/2]
        # Review crops do not establish pixel-accurate ball-center ground truth.
        x,y = map(round, center)
        x0,x1=max(0,x-40),min(white.shape[1],x+41)
        y0,y1=max(0,y-40),min(white.shape[0],y+41)
        tile = cv2.resize(bgr[y0:y1,x0:x1], (122,122), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(tile,(61,61),(0,0,255),cv2.MARKER_CROSS,7,1)
        top = np.zeros((24,122,3),np.uint8)
        cv2.putText(top,f'F{frame} '+('M' if ref is None else 'V'),(2,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
        review_frames.append(np.vstack([top,tile]))
        if i%9 == 0:
            stripe = cv2.resize(bgr,(960,130))
            cv2.putText(stripe,f'F{frame}',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),1)
            cv2.imwrite(str(out/f'stripe-F{frame:04d}.jpg'),stripe)
        if i%25==0:
            print(f'samples {i+1}/{len(samples)}',flush=True)

    sheet = np.zeros((math.ceil(len(review_frames)/11)*146,11*122,3),np.uint8)
    for i,tile in enumerate(review_frames):
        y,x=divmod(i,11)
        sheet[y*146:(y+1)*146,x*122:(x+1)*122]=tile
    cv2.imwrite(str(out/'review-contact.png'),sheet)
    stripes = sorted(out.glob('stripe-F*.jpg'))
    cv2.imwrite(str(out/'full-strips.jpg'), np.vstack([cv2.imread(str(p)) for p in stripes]))

    report = []
    base_rows=results['w240-m9']
    for name,config in configs:
        rows=results[name]
        shifts=[]
        added=0
        original_matches=0
        for row,baseline,ref in zip(rows,base_rows,references):
            center=row['recorded_search_center']
            reference=ref['roi_center']
            if center is not None and reference is not None:
                distance=math.dist(center,reference)
                shifts.append(distance)
                original_matches+=distance<1e-6
            added += center is not None and baseline['recorded_search_center'] is None
        report.append(dict(name=name,threshold=config.threshold,mean_excess=config.minimum_mean_excess,
            recorded_search_selected=sum(r['recorded_search_center'] is not None for r in rows),
            corridor_selected=sum(r['corridor_center'] is not None for r in rows),
            extra_vs_baseline=added,original_valid_exact_matches=original_matches,
            original_valid_shift_max_px=max(shifts,default=None),
            extra_corridor_candidate_samples=sum(r['competing'] for r in rows)))
    temporal_report=[]
    for name,rows in temporal.items():
        selected=[r['raw_glint_center'] is not None for r in rows]
        gaps=[];previous=None
        for r in rows:
            if r['raw_glint_center'] is not None:
                if previous is not None:gaps.append((r['pts']-previous)/1e6)
                previous=r['pts']
        temporal_report.append(dict(name=name,selected=sum(selected),samples=len(rows),
            lost=sum(r['state']=='LOST' for r in rows),max_observed_sample_gap_ms=max(gaps,default=None)))
    digest={f:hashlib.sha256((src/f).read_bytes()).hexdigest() for f in ['summary.json','preview.raw','preview-samples.jsonl','observations.jsonl']}
    if next(r for r in report if r['name']=='w240-m9')['original_valid_exact_matches'] != sum(r['roi_center'] is not None for r in references):
        raise AssertionError('Cannot reproduce original saved-frame observations')
    dump(out/'results.json',dict(source=str(src),source_sha256=digest,samples=len(samples),corridor=corridor,
        caveat='5 Hz saved samples; no invented intervening frames or NPU; no live latency or true center labels',
        sweep=report,sparse_replay=temporal_report,frames=results,temporal_frames=temporal,references=references))
    dump(out/'summary.json',dict(samples=len(samples),sweep=report,sparse_replay=temporal_report))
    print(json.dumps(dict(samples=len(samples),sweep=report,sparse_replay=temporal_report)),flush=True)


if __name__ == '__main__':
    main()
