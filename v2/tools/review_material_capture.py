"""Inspect raw material integrity; export native PNGs or a timestamped review MP4."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from material_dataset import MaterialDataset


def review_canvas(dataset, row, bgr):
    import cv2
    import numpy as np
    canvas = np.full((720, 1280, 3), (37, 25, 17), np.uint8)
    h, w = bgr.shape[:2]
    scale = min(1280/w, 510/h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (1280-sw)//2, 105+(510-sh)//2
    canvas[top:top+sh, left:left+sw] = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_NEAREST)
    elapsed = (row['read_return_ns']-dataset.rows[0]['read_return_ns'])/1e9
    delta = ((row['read_return_ns']-dataset.rows[row['frame_id']-1]['read_return_ns'])/1e6
             if row['frame_id'] else 0.)
    lines = ['RAW MATERIAL | NO TRACKER | ' + dataset.meta['settings']['label'],
             'F%d/%d | read +%.3fs | interval %.2fms | ROI %s' %
             (row['frame_id'], dataset.count-1, elapsed, delta, dataset.roi)]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (18, 32+i*39), cv2.FONT_HERSHEY_SIMPLEX, .67, (173, 235, 100), 1, cv2.LINE_AA)
    settings=dataset.meta['settings'];source_fps=settings.get('source_fps',0) or settings['fps']
    info='1920x1080 NV21 | CAM %d / SAVE %d | SDK read != exposure'%(source_fps,settings['fps'])
    if 'sdk_read_index' in row:info+=' | SDK #%d'%row['sdk_read_index']
    cv2.putText(canvas, info,(18, 646), cv2.FONT_HERSHEY_SIMPLEX, .52, (194, 175, 152), 1, cv2.LINE_AA)
    if dataset.count > 1:
        first = dataset.rows[0]['read_return_ns']
        duration = dataset.rows[-1]['read_return_ns']-first
        cv2.rectangle(canvas, (18, 677), (1260, 700), (100, 80, 60), -1)
        for i in range(1, dataset.count):
            current = dataset.rows[i]['read_return_ns']
            if current-dataset.rows[i-1]['read_return_ns'] > 1.5e9/dataset.meta['settings']['fps']:
                xx = 18+round(1242*(current-first)/duration)
                cv2.line(canvas, (xx, 677), (xx, 700), (100, 130, 250), 2)
        xx = 18+round(1242*(row['read_return_ns']-first)/duration)
        cv2.line(canvas, (xx, 672), (xx, 705), (173, 235, 100), 3)
    return canvas


def export(dataset, png_dir=None, video=None, stride=1):
    import cv2
    if png_dir is not None:
        png_dir = Path(png_dir)
        png_dir.mkdir(parents=True, exist_ok=False)
    container = stream = None
    count = 0
    try:
        if video is not None:
            import av
            video = Path(video)
            if video.exists():
                raise FileExistsError(video)
            video.parent.mkdir(parents=True, exist_ok=True)
            container = av.open(str(video), mode='w')
            stream = container.add_stream('libx264', rate=dataset.meta['settings']['fps'])
            stream.width, stream.height, stream.pix_fmt = 1280, 720, 'yuv420p'
            stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
            stream.options = {'crf': '18', 'preset': 'fast'}
        origin = dataset.rows[0]['read_return_ns'] if dataset.count else 0
        for row, pixels in dataset.frames(stride):
            bgr = cv2.cvtColor(pixels, cv2.COLOR_YUV2BGR_NV21)
            if png_dir is not None:
                if not cv2.imwrite(str(png_dir/('F%06d.png' % row['frame_id'])), bgr):
                    raise OSError('PNG write failed')
            if stream is not None:
                frame = av.VideoFrame.from_ndarray(review_canvas(dataset, row, bgr), format='bgr24')
                frame.pts = round((row['read_return_ns']-origin)/1000)
                frame.time_base = Fraction(1, 1_000_000)
                for packet in stream.encode(frame):
                    container.mux(packet)
            count += 1
        if stream is not None:
            for packet in stream.encode():
                container.mux(packet)
    finally:
        if container is not None:
            container.close()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--verify', action='store_true', help='Also verify complete payload and index SHA256')
    parser.add_argument('--png-dir', type=Path, help='Lossless native-resolution ROI frames, without overlays')
    parser.add_argument('--video', type=Path, help='Review MP4 with read-return PTS and full acquisition timeline')
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('--stride must be >=1')
    dataset = MaterialDataset(args.session, verify_hashes=args.verify)
    report = dataset.report()
    if args.png_dir or args.video:
        report['exported_frames'] = export(dataset, args.png_dir, args.video, args.stride)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
