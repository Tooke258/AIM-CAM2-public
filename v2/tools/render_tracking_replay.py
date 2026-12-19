"""Every-source-frame comparison video, with complete state/position timelines."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from replay_dataset import ReplayDataset, read_jsonl

COLORS = ((80, 220, 250), (245, 210, 90), (120, 235, 120))  # BGR
TITLES = dict(legacy_v051='v0.5.1 frozen rules / PC ONNX',
              glint_v3='Direct glint V3 / no per-frame model gate',
              parallel_pc='Glint + parallel PC ONNX / current-pixel assist')
BG = (37, 25, 17)


def put(canvas, value, x, y, color=(235, 240, 245), scale=.48):
    cv2.putText(canvas, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def timelines(source, streams):
    canvas = np.full((232, 1280, 3), BG, np.uint8)
    count = source.count
    first = source.rows[0]['read_return_ns']
    span = max(1, source.rows[-1]['read_return_ns']-first)
    xpos = [25+round(1230*(r['read_return_ns']-first)/span) for r in source.rows]
    put(canvas, 'FULL RECORD: green = current / red = missing / amber = identity unresolved; not identity correctness', 18, 19, scale=.44)
    for i, (name, rows) in enumerate(streams.items()):
        y = 33+i*26
        cv2.rectangle(canvas, (25, y), (1255, y+16), (68, 65, 61), -1)
        # Any missing state wins over green at the same compressed time column.
        for missing in (False, True):
            for j, row in enumerate(rows):
                if (row['point_full'] is None) != missing:
                    continue
                end = xpos[j+1] if j+1 < count else xpos[j]+2
                bar_color=(85,105,245) if missing else ((40,170,235) if row['state']=='IDENTITY_UNRESOLVED' else (80,155,80))
                cv2.rectangle(canvas, (xpos[j], y), (max(xpos[j]+1, end), y+16),bar_color,-1)
        put(canvas, name, 35, y+12, COLORS[i], .35)
    put(canvas, 'RAW GLINT U vs time (gaps stay blank)', 18, 127, scale=.42)
    for i, rows in enumerate(streams.values()):
        previous = None
        for x, row in zip(xpos, rows):
            point = row['point_full']
            if point is None:
                previous = None
                continue
            y = 215-round(np.clip(point[0]/1920, 0, 1)*76)
            if previous is not None:
                cv2.line(canvas, previous, (x, y), COLORS[i], 1)
            previous = x, y
    return canvas, xpos


def comparison_frame(source, streams, rows_at, bgr, frame_index, chart, xpos, case=False, presentation=None):
    presentation = presentation or {}
    canvas = np.full((960, 1280, 3), BG, np.uint8)
    timestamp = source.rows[frame_index]['read_return_ns']
    elapsed = (timestamp-source.rows[0]['read_return_ns'])/1e9
    fid = source.rows[frame_index]['frame_id']
    put(canvas, 'SAME RAW FRAMES | F%d / %d | read +%.3fs | ROI %s' %
        (fid, source.rows[-1]['frame_id'], elapsed, source.roi), 15, 26, scale=.58)
    if case:
        put(canvas, 'REVIEW CASE - UNREVIEWED', 905, 26, (100, 170, 250), .48)
    roi_x, roi_y, w, h = source.roi
    scale = min(1280/w, 178/h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    left = (1280-sw)//2
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
    for i, (name, row) in enumerate(zip(streams, rows_at)):
        base = 42+i*224
        color = COLORS[i]
        present = row['point_full'] is not None
        title = presentation.get('titles', TITLES).get(name, name)
        phase = ' | WARMUP' if row.get('warmup') else ''
        put(canvas, title+' | '+row['state']+' / '+row['stage']+phase, 14, base+18, color, .5)
        put(canvas, 'reason: '+row['reason']+' | '+presentation.get('timing_label', 'PC post')+' %.2fms'%row['algorithm_ms'], 14, base+37,
            (200, 205, 210) if present else (100, 130, 250), .43)
        top = base+43+(178-sh)//2
        canvas[top:top+sh, left:left+sw] = small
        tile = canvas[top:top+sh, left:left+sw]
        def point(p):
            return round((p[0]-roi_x)*scale), round((p[1]-roi_y)*scale)
        box = row.get('chosen_box')
        if box is not None:
            cv2.rectangle(tile, point(box[:2]), point(box[2:]), color, 1)
        evidence = row.get('evidence', {})
        if present:
            p = point(row['point_full'])
            cv2.drawMarker(tile, p, color, cv2.MARKER_CROSS, 17, 2)
            cv2.circle(tile, p, 11, color, 1)
            put(canvas, 'raw glint (%.2f, %.2f)' % tuple(row['point_full']), 940, base+18, color, .4)
        else:
            put(tile, 'NO CURRENT OBSERVATION', 20, max(25, sh//2), (100, 130, 250), .6)
        cached = evidence.get('async_yolo', {})
        if cached.get('used'):
            put(canvas, 'hint F%s | age %.1fms' % (cached['source_frame'], cached['source_age_s']*1000),
                940, base+37, color, .4)
        # Opt-in same-frame zoom for identity audits; default baseline layout is unchanged.
        zoom_box = row.get('diagnostic_ball_box_full') if presentation.get('identity_zoom') else None
        if zoom_box is not None:
            cx=(zoom_box[0]+zoom_box[2])/2-roi_x;cy=(zoom_box[1]+zoom_box[3])/2-roi_y
            span=max(24.,.75*max(zoom_box[2]-zoom_box[0],zoom_box[3]-zoom_box[1]))
            zx0=max(0,int(cx-span));zy0=max(0,int(cy-span))
            zx1=min(w,int(cx+span+1));zy1=min(h,int(cy+span+1))
            if zx1>zx0 and zy1>zy0:
                zoom=cv2.resize(bgr[zy0:zy1,zx0:zx1],(166,166),interpolation=cv2.INTER_NEAREST)
                if present:
                    px=round((row['point_full'][0]-roi_x-zx0)*166/(zx1-zx0))
                    py=round((row['point_full'][1]-roi_y-zy0)*166/(zy1-zy0))
                    if 0<=px<166 and 0<=py<166:cv2.drawMarker(zoom,(px,py),color,cv2.MARKER_CROSS,15,1)
                canvas[base+48:base+214,1104:1270]=zoom
                cv2.rectangle(canvas,(1103,base+47),(1271,base+215),color,1)
    canvas[714:946] = chart
    cv2.line(canvas, (xpos[frame_index], 739), (xpos[frame_index], 940), (245, 245, 245), 1)
    put(canvas, presentation.get('footer', 'SDK READ TIME != EXPOSURE | RAW GLINT != CALIBRATED BALL CENTER | PC MODEL != CAM2 NPU'),
        15, 958, (180, 190, 200), .39)
    return canvas


def render(source, streams, destination, cases, presentation=None):
    import av
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if len(streams) != 3:
        raise ValueError('This layout expects exactly three comparison policies')
    expected = [(r['frame_id'], r['read_return_ns']) for r in source.rows]
    for rows in streams.values():
        if [(r['frame_id'], r['read_return_ns']) for r in rows] != expected:
            raise ValueError('Video streams refer to different source frames')
    review_dir = destination.parent/'review-frames'
    review_dir.mkdir(exist_ok=True)
    chart, xpos = timelines(source, streams)
    origin = source.rows[0]['read_return_ns']
    keep = {0, source.count//2, source.count-1}
    # Representative contact panels include missing/disagreement cases first.
    risky = [i for i, sample in enumerate(source.rows) if sample['frame_id'] in cases
             and any('missing' in t or 'disagreement' in t for t in cases[sample['frame_id']])]
    keep.update(risky[::max(1, len(risky)//6)][:6])
    panels = []
    container = av.open(str(destination), mode='w')
    try:
        stream = container.add_stream('libx264', rate=source.fps)
        stream.width, stream.height, stream.pix_fmt = 1280, 960, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
        stream.options = {'crf': '18', 'preset': 'fast'}
        previous_pts = None
        for index, (sample, raw) in enumerate(source.frames()):
            bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)
            fid = sample['frame_id']
            rows_at = [rows[index] for rows in streams.values()]
            canvas = comparison_frame(source, streams, rows_at, bgr, index, chart, xpos, fid in cases, presentation)
            if fid in cases:
                path = review_dir/('F%06d.png' % fid)
                if path.exists():
                    if not np.array_equal(cv2.imread(str(path)), bgr):
                        raise ValueError('Review image belongs to a different raw frame')
                elif not cv2.imwrite(str(path), bgr):
                    raise OSError('Review PNG write failed')
            if index in keep:
                panels.append(cv2.resize(canvas, (640, 480)))
                cv2.imwrite(str(destination.parent/('panel-F%06d.png' % fid)), canvas)
            pts = round((sample['read_return_ns']-origin)/1000)
            if previous_pts is not None and pts <= previous_pts:
                raise ValueError('Source timestamps cannot be represented in microsecond video timebase')
            previous_pts = pts
            frame = av.VideoFrame.from_ndarray(canvas, format='bgr24')
            frame.pts, frame.time_base = pts, Fraction(1, 1_000_000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    if panels:
        while len(panels) % 3:
            panels.append(np.full((480, 640, 3), BG, np.uint8))
        contact = np.concatenate([np.concatenate(panels[i:i+3], axis=1) for i in range(0, len(panels), 3)], axis=0)
        cv2.imwrite(str(destination.parent/'comparison-contact.png'), contact)
    wanted = [(r['read_return_ns']-origin)/1e9 for r in source.rows]
    decoded_count = 0
    max_pts_error = 0.
    with av.open(str(destination)) as container:
        for frame in container.decode(video=0):
            if decoded_count >= source.count:
                raise ValueError('Video contains extra frames')
            max_pts_error = max(max_pts_error, abs(float(frame.pts*frame.time_base)-wanted[decoded_count]))
            decoded_count += 1
    if decoded_count != source.count or max_pts_error > 1e-5:
        raise ValueError('Decoded video does not preserve every source frame and PTS')
    validation = dict(video=str(destination), frames=decoded_count, all_source_frames_rendered=True,
        max_pts_error_s=max_pts_error,
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), raw_review_images=len(cases),
        identity_reviewed=False, timestamp_event='SDK read return')
    (destination.parent/'video-validation.json').write_text(json.dumps(validation, indent=2)+'\n', encoding='utf-8')
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    source = ReplayDataset(args.dataset)
    summary = json.loads((args.results/'summary.json').read_text())
    if source.identity != summary['input']['identity']:
        raise ValueError('Results refer to another input sequence')
    streams = {name: read_jsonl(args.results/(name+'.jsonl')) for name in ('legacy_v051', 'glint_v3', 'parallel_pc')}
    template = read_jsonl(args.results/'review-template.jsonl')
    cases = {r['frame_id']: set(r['triggers']) for r in template}
    try:
        print(json.dumps(render(source, streams, args.video or args.results/'comparison.mp4', cases)))
    finally:
        source.close()


if __name__ == '__main__':
    main()
