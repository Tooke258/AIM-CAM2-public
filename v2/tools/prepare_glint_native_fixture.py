"""Prepare hashed ROI parity cases and an ordered fixed-profile saved-video run."""
import argparse
import hashlib
import json
from pathlib import Path
import av
import cv2
import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(exist_ok=False)
    (a.output / 'rois').mkdir()
    (a.output / 'frames').mkdir()
    cases = []

    def add_case(image, box, name, stratum):
        path = a.output / 'rois' / (name + '.png')
        assert cv2.imwrite(str(path), image)
        cases.append(dict(id=name, stratum=stratum, path=path.relative_to(a.output).as_posix(),
                          sha256=sha(path), box=box, shape=list(image.shape)))

    old = a.base / 'cam2-white-glint-20261121/board-bundle'
    config = read(old / 'model.json')['detector_config']
    for s in read(old / 'fixture.json')['samples']:
        add_case(cv2.imread(str(old / s['patch'])), s['box_local'],
                 'desk-' + s['id'], 'desk_normal')
    body = a.base / 'cam2-body-light-batch-20261121/board-bundle'
    for s in read(body / 'fixture.json')['samples']:
        if s['patch']:
            add_case(cv2.imread(str(body / s['patch'])), s['box_local'],
                     'body-' + s['id'], s['stratum'])

    distance = a.base / 'cam2-distance-glint-20261121'
    observations = read(distance / 'multi-scene-active/observations.json')
    available = [r for r in observations if r['chosen_coarse']]
    wanted = {available[i]['frame']: available[i]
              for i in np.linspace(0, len(available)-1, 32).round().astype(int)}
    with av.open(str(distance / 'source.mp4')) as video:
        for i, f in enumerate(video.decode(video=0)):
            if i not in wanted:
                continue
            im = f.to_ndarray(format='bgr24')
            box = np.asarray(wanted[i]['chosen_coarse']['box'])
            lo = np.maximum(0, np.floor(box[:2]).astype(int))
            hi = np.minimum([im.shape[1], im.shape[0]], np.ceil(box[2:]).astype(int))
            add_case(im[lo[1]:hi[1], lo[0]:hi[0]], (box-np.tile(lo, 2)).tolist(),
                     f'distance-F{i:04d}', 'distance_selected_roi')

    # Three ordered segments include acquisition, known missing detections and
    # the right-hand area. Gaps retain original timestamps and reset stale lock.
    source = a.base / 'cam2-body-light-batch-20261121/clip1/source.mp4'
    wanted = set(range(40)) | set(range(340, 380)) | set(range(610, 650))
    frames = []
    with av.open(str(source)) as video:
        for i, f in enumerate(video.decode(video=0)):
            if i not in wanted:
                continue
            crop = f.to_ndarray(format='bgr24')[440:700, 400:1700]
            path = a.output / 'frames' / f'F{i:04d}.png'
            assert cv2.imwrite(str(path), crop)
            frames.append(dict(frame=i, path=path.relative_to(a.output).as_posix(), sha256=sha(path),
                               time_s=float(f.pts*f.time_base), pts=f.pts,
                               time_base=[f.time_base.numerator, f.time_base.denominator]))
    assert len(frames) == 120
    manifest = dict(roi_cases=cases, frames=frames, detector_config=config,
                    source_sha256=sha(source), crop_xywh=[400, 440, 1300, 260],
                    scene_xyxy=[440, 480, 1660, 660], npu_size=320,
                    npu_model_sha256='5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c',
                    scope='Saved crops simulate front-end hardware cropping; actual NPU proposals, no camera/display/decode/mapping/physical-error measurement.')
    (a.output / 'fixture.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(rois=len(cases), frames=len(frames), manifest_sha256=sha(a.output/'fixture.json'))))


if __name__ == '__main__':
    main()
