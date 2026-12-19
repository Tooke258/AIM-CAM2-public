"""Render timestamped sampled live previews with the complete computed state trace."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from render_boundary_comparisons import Video


def text(im, value, x, y, scale=.65, color=(230, 230, 230)):
    cv2.putText(im, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase-marks',type=Path,help='Optional [{frame,label}] instruction markers; not motion truth')
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    rows = json.loads((a.input/'observations.json').read_text())
    meta = json.loads((a.input/'preview.json').read_text())
    summary = json.loads((a.input/'summary.json').read_text())
    phases=json.loads(a.phase_marks.read_text()) if a.phase_marks else []
    if not isinstance(phases,list) or any(type(m.get('frame')) is not int or not isinstance(m.get('label'),str) for m in phases):raise ValueError('Invalid phase markers')
    phases=sorted(phases,key=lambda m:m['frame'])
    width, height = meta['size']
    data = np.memmap(a.input/'preview.bgr', np.uint8, mode='r')
    assert data.size == len(meta['samples'])*width*height*3
    data = data.reshape(-1, height, width, 3)
    times = (np.asarray([r['pts'] for r in rows], np.int64)-rows[0]['pts'])/1e9
    xs = np.rint(240+(times-times[0])/max(1e-9, times[-1]-times[0])*1640).astype(int)
    base = np.full((1080, 1920, 3), (20, 25, 31), np.uint8)
    text(base, 'LIVE CAM2 | BODY LIGHT ON | YOLO26 + C++ RAW GLINT | TWO OWNED SLOTS', 20, 30, .8)
    text(base, 'Preview is subsampled; every computed frame is shown in the trace. Read-return clock, not exposure.', 20, 1060, .65)
    colors = [(90, 220, 110) if r['raw_glint_center'] is not None else (60, 180, 230) if r['coarse_center'] is not None else (65, 65, 210) for r in rows]
    text(base, 'All computed states', 20, 584)
    # Several computed frames can occupy one output pixel. Keep the worst
    # state in that column so one missing observation cannot be painted green.
    buckets={}
    for x,r in zip(xs,rows):
        severity=0 if r['raw_glint_center'] is not None else 1 if r['coarse_center'] is not None else 2
        buckets[x]=max(buckets.get(x,0),severity)
    palette=[(90,220,110),(60,180,230),(65,65,210)]
    for x,severity in buckets.items():cv2.line(base,(int(x),562),(int(x),592),palette[severity],1)
    text(base, 'Green: current glint | Amber: current coarse only | Red: no current target', 240, 621, .62)
    for axis, name, top, bottom in [(0, 'Source X / px', 665, 805), (1, 'Source Y / px', 855, 995)]:
        values = [r[key][axis] for r in rows for key in ['raw_glint_center', 'coarse_center'] if r[key] is not None]
        lo, hi = (min(values)-5, max(values)+5) if values else (0., 1.)
        text(base, name, 20, top+30)
        text(base, f'{lo:.1f} .. {hi:.1f}', 20, top+62, .55)
        cv2.rectangle(base, (240, top), (1880, bottom), (75, 75, 75), 1)
        for key, color in [('coarse_center', (150, 150, 150)), ('raw_glint_center', (90, 220, 110))]:
            previous = None
            for x, r in zip(xs, rows):
                point = r[key]
                current = (x, round(bottom-(point[axis]-lo)/(hi-lo)*(bottom-top))) if point is not None else None
                if previous is not None and current is not None:
                    cv2.line(base, previous, current, color, 1, cv2.LINE_AA)
                previous = current
    video = Video(a.output/'live-glint-status.mp4')
    x0, y0, rw, rh = summary['config']['fixture']['crop_xywh']
    vx,vy,vw,vh=meta.get('image_rect',[0,0,width,height])
    snapshots = {0, len(meta['samples'])//4, len(meta['samples'])//2, 3*len(meta['samples'])//4, len(meta['samples'])-1}
    for sample_index, sample in enumerate(meta['samples']):
        index = sample['frame']
        row = rows[index]
        assert row['frame'] == index and row['pts'] == sample['source_ns']
        canvas = base.copy()
        preview = cv2.resize(data[sample['preview_index']], (1920, 384))
        def screen(point):
            return (round((vx+(point[0]-x0)*vw/rw)*1920/width),round((vy+(point[1]-y0)*vh/rh)*384/height))
        for candidate in row.get('candidates', []):
            bb = candidate['box']
            cv2.rectangle(preview, screen(bb[:2]), screen(bb[2:]), (130, 130, 170), 1)
        if row.get('chosen_coarse'):
            bb = row['chosen_coarse']['box']
            cv2.rectangle(preview, screen(bb[:2]), screen(bb[2:]), (60, 190, 245), 2)
        if row['coarse_center'] is not None:
            cv2.circle(preview, screen(row['coarse_center']), 6, (240, 240, 240), 2)
        if row['raw_glint_center'] is not None:
            cv2.drawMarker(preview, screen(row['raw_glint_center']), (80, 240, 110), cv2.MARKER_CROSS, 24, 2)
        canvas[80:464] = preview
        text(canvas, f'F{index:04d} | t={times[index]:.3f}s | {row["state"]} | {row["reason"]}', 20, 64, .7, colors[index])
        active=[m for m in phases if m['frame']<=index]
        if active:text(canvas,'Instruction: '+active[-1]['label'],1120,64,.7)
        text(canvas, f'Read rate {summary["read_cadence"]["hz"]:.2f} Hz | NPU {row["npu_forward_ms"]:.2f} ms | read-to-result {row["source_age_ms"]:.2f} ms', 20, 499, .7)
        point = row['raw_glint_center']
        label = 'none' if point is None else f'{point[0]:.2f}, {point[1]:.2f}'
        text(canvas, f'Raw glint: {label} | White ring: YOLO box center | Ball center / angle UNCALIBRATED', 20, 535, .65)
        cv2.line(canvas, (xs[index], 555), (xs[index], 1005), (235, 235, 235), 2)
        video.push(canvas, (sample['source_ns']-rows[0]['pts'])/1e9, 'live')
        if sample_index in snapshots:
            cv2.imwrite(str(a.output/f'F{index:04d}.jpg'), canvas)
    exported = video.close()
    exported.update(computed_frames=len(rows), previews=len(meta['samples']), preview_subsampled=True,
                    source_read_pts_preserved=True, ball_center_qualified=False,phase_marks=phases,
                    timeline_pixel_policy='worst_state_per_column')
    (a.output/'export.json').write_text(json.dumps(exported, indent=2)+'\n')
    print(json.dumps(exported))


if __name__ == '__main__':
    main()
