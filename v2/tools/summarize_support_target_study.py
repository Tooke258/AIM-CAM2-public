"""Archive paired-tray replay evidence and annotate the first frame without truth-center claims."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np


def inside(point, rect):
    x, y, w, h = rect
    return x <= point[0] < x+w and y <= point[1] < y+h


def candidate_center(candidate):
    x, y, z, w = candidate['box']
    return [(x+z)/2, (y+w)/2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--axmodel', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    coarse_rows, observations, sessions, panels = [], [], [], []
    for index, cap in enumerate(a.captures):
        label = 'before' if index == 0 else 'swapped'
        dest = a.output/label
        dest.mkdir(exist_ok=True)
        targets = json.loads((cap/'targets.json').read_text())['targets']
        capture = json.loads((cap/'capture.json').read_text())
        width, height = capture['delivered_size']
        for file in sorted(cap.glob('*.json')):
            shutil.copy2(file, dest/file.name)
        shutil.copy2(cap/'frames.csv', dest/'capture-frames.csv')
        hashes = [dict(name=f.name, size=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                  for f in sorted(cap.glob('frame_*.nv21'))]
        (dest/'raw-files.json').write_text(json.dumps(dict(root=str(cap), files=hashes), indent=2)+'\n')
        coarse_sources = [('pc-full', cap/'coarse-pc.json'), ('pc-roi', cap/'roi-input/coarse-pc.json'),
                          ('npu-full', cap/'board/yolo26-one2many-raw.json'),
                          ('npu-roi', cap/'board-roi/yolo26-one2many-raw.json')]
        for backend, file in coarse_sources:
            data = json.loads(file.read_text())
            shutil.copy2(file, dest/(backend+'.json'))
            for setting in sorted({r.get('setting', 'full320') for r in data['frames']}):
                records = [r for r in data['frames'] if r.get('setting', 'full320') == setting]
                for t in targets:
                    candidate_frames = true_any = true_top = 0
                    true_scores = []
                    for r in records:
                        cs = [c for c in r['candidates'] if c['confidence'] >= .20 and
                              60 <= ((c['box'][2]-c['box'][0])+(c['box'][3]-c['box'][1]))/2 <= 130 and
                              inside(candidate_center(c), t['tray_rect'])]
                        if cs:
                            candidate_frames += 1
                            true = [c for c in cs if inside(candidate_center(c), t['review_rect'])]
                            true_any += bool(true)
                            true_top += inside(candidate_center(max(cs, key=lambda c:c['confidence'])), t['review_rect'])
                            true_scores += [max(c['confidence'] for c in true)] if true else []
                    times = [sum(r['tile_ms']) for r in records if 'tile_ms' in r]
                    coarse_rows.append(dict(scene=label, backend=backend, setting=setting, target=t['name'],
                        total=len(records), any_eligible_candidate=candidate_frames, ball_vicinity_candidate=true_any,
                        top_candidate_in_ball_vicinity=true_top,
                        ball_candidate_confidence_median=float(np.median(true_scores)) if true_scores else None,
                        all_tiles_inference_p95_ms=float(np.quantile(times, .95)) if times else None))
        fine_files = sorted(cap.glob('native-*.json'))
        fine_summary, fine_timing = {}, {}
        for file in fine_files:
            data = json.loads(file.read_text())
            fine_summary[file.stem] = data['summary']
            totals = {}
            for r in data['frames']:
                totals[r['frame']] = totals.get(r['frame'],0)+r.get('processing_ms',0)
            fine_timing[file.stem] = dict(two_target_processing_p95_ms=float(np.quantile(list(totals.values()),.95)),
                meaning='sum of measured per-target refinement calls on each saved frame; excludes coarse, input/output and camera')
            for row in data['frames']:
                result = row['result'][0]
                center = result['center'] if result else None
                observations.append(dict(scene=label, method=file.stem, frame=row['frame'], target=row['target'],
                    center_x=center[0] if center else None, center_y=center[1] if center else None,
                    reason=row['result'][1], path=row['path'], processing_ms=row.get('processing_ms'),
                    radius_valid=0, offline_replay=1, no_absolute_truth=1))
        track = json.loads((cap/'native-tray-verified-tracking.json').read_text())
        frames = sorted(cap.glob('frame_*.nv21'))
        raw = np.fromfile(frames[0], np.uint8).reshape(height*3//2, width)
        image = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
        detections = json.loads((cap/'board-roi/yolo26-one2many-raw.json').read_text())['frames']
        first = next(r for r in detections if r['path'] == frames[0].name and r['setting'] == 'tray320')
        for c in first['candidates']:
            x,y,z,w = map(round, c['box'])
            cv2.rectangle(image, (x,y), (z,w), (255,140,30), 2)
            cv2.putText(image, f'{c["confidence"]:.2f}', (x,max(20,y-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (200,80,0), 1, cv2.LINE_AA)
        for t in targets:
            r = next(r for r in track['frames'] if r['frame'] == frames[0].name and r['target'] == t['name'])
            result = r['result'][0]
            status = 'NO SUPPORTED CENTER'
            if result and result['center'] is not None:
                center = tuple(map(round, result['center']))
                radius = round(result['candidates'][0]['support_ring_radius'])
                cv2.circle(image, center, radius, (0,220,255), 1, cv2.LINE_AA)
                cv2.drawMarker(image, center, (40,255,40), cv2.MARKER_CROSS, 18, 2)
                status = 'supported center'
            x,y,_,_ = t['tray_rect']
            cv2.putText(image, t['name']+': '+status, (x+12,y+30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,200), 2, cv2.LINE_AA)
        crop = image[270:710,280:1690]
        panel = np.full((crop.shape[0]+58,crop.shape[1],3), 245, np.uint8)
        panel[58:] = crop
        title = f'{label}: frame 0000 | blue: YOLO candidates | green: center | yellow: support ring (radius unresolved)'
        cv2.putText(panel, title, (12,35), cv2.FONT_HERSHEY_SIMPLEX, .62, (25,25,25), 1, cv2.LINE_AA)
        panels.append(panel)
        sessions.append(dict(scene=label, root=str(cap), capture=capture,
            raw_unique_sha256=len({r['sha256'] for r in hashes}), fine=fine_summary,fine_timing=fine_timing))
    cv2.imwrite(str(a.output/'paired-first-frames.png'), np.vstack(panels))
    for name, rows in [('coarse-comparison.csv',coarse_rows), ('observations.csv',observations)]:
        with (a.output/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    sources={}
    for name in ('refine_support_circle.py','support_circle_native.cpp','support_circle_native.py',
                 'benchmark_support_targets.py','prepare_support_target_rois.py','maixcam2_capture.py',
                 'capture_maixcam2_static.py','run_support_circle_board.py','summarize_support_target_study.py'):
        file=Path(__file__).with_name(name)
        sources[name]=hashlib.sha256(file.read_bytes()).hexdigest()
        frozen=a.output/'sources'; frozen.mkdir(exist_ok=True); shutil.copy2(file,frozen/name)
    models={name:dict(path=str(file),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),size=file.stat().st_size)
            for name,file in [('pc_checkpoint',a.weights),('npu_axmodel',a.axmodel)]}
    output=dict(sessions=sessions,coarse=coarse_rows,source_sha256=sources,models=models,
                no_absolute_truth=True,physical_diameter_nominal_mm=10,trained_on_these_images=False,
                interpretation='Repeated static samples, not independent trials. Review rectangles only evaluate identity; no truth centers.')
    (a.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output),coarse_rows=len(coarse_rows),observations=len(observations))),flush=True)


if __name__ == '__main__':
    main()
