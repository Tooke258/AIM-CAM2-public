"""Paired saved-ROI Python/C++ agreement and timing; no inference or mapping."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import hashlib
import json
import platform
import time
import zlib
from pathlib import Path
import cv2
import numpy as np
from white_glint import GlintConfig, CONFIGS, detect_white_glint
from white_glint_native import NativeWhiteGlint


def stats(values):
    return dict(n=len(values), mean=float(np.mean(values)), p50=float(np.median(values)),
                p95=float(np.quantile(values, .95)), max=float(np.max(values)))


def compare(a, b):
    assert set(a) == set(b), (set(a), set(b))
    assert a['reason'] == b['reason']
    assert len(a['candidates']) == len(b['candidates'])
    maximum = 0.
    for x, y in zip(a['candidates'], b['candidates']):
        assert set(x) == set(y)
        for key in x:
            np.testing.assert_allclose(x[key], y[key], atol=1e-8, rtol=1e-10)
        maximum = max(maximum, float(np.linalg.norm(np.asarray(x['center'])-y['center'])))
    assert (a['center'] is None) == (b['center'] is None)
    if 'peak' in a:
        assert a['peak'] == b['peak']
    return maximum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['bundle', 'library', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cycles', type=int, default=3)
    a = p.parse_args()
    if a.output.exists() or a.cycles < 1:
        raise ValueError('New output and positive cycles required')
    cv2.setNumThreads(1)
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    fixture = json.loads((a.bundle/'fixture.json').read_text())
    config = GlintConfig(**fixture['detector_config'])
    inputs = []
    for sample in fixture['roi_cases']:
        path = a.bundle/sample['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sample['sha256']
        im = cv2.imread(str(path))
        assert list(im.shape) == sample['shape']
        inputs.append((sample, im, dict(box=sample['box']), zlib.crc32(im)))
    native = NativeWhiteGlint(a.library, os.environ.get('AIM_TRACKING_CPU_DLL_DIRS', '').split(';') if os.name == 'nt' else ())
    maximum = 0.
    # All six frozen configurations, including morphology, on real steel balls.
    for sample, im, box, crc in inputs:
        for cfg in CONFIGS.values():
            maximum = max(maximum, compare(detect_white_glint(im, box, cfg), native(im, box, cfg)))
        assert zlib.crc32(im) == crc
    for _ in range(12):
        detect_white_glint(inputs[0][1], inputs[0][2], config)
        native(inputs[0][1], inputs[0][2], config)
    rows = []
    for cycle in range(a.cycles):
        # ABBA reduces ordering bias. Inputs identical; no decode in timing.
        for mode in ['python', 'native', 'native', 'python']:
            fn = detect_white_glint if mode == 'python' else native
            for sample, im, box, crc in inputs:
                begin = time.perf_counter_ns()
                g = fn(im, box, config)
                end = time.perf_counter_ns()
                rows.append(dict(id=sample['id'], stratum=sample['stratum'], cycle=cycle,
                                 mode=mode, ms=(end-begin)/1e6, reason=g['reason'], center=g['center'],
                                 native_inner_ms=native.last_native_ms if mode == 'native' else None))
                assert zlib.crc32(im) == crc
    result = dict(scope=__doc__, rows=rows, max_candidate_center_delta_px=maximum,
                  all_six_configs_agree=True, input_unchanged=True,
                  environment=dict(platform=platform.platform(), python=platform.python_version(),
                                   numpy=np.__version__, python_opencv=cv2.__version__, native_opencv=native.opencv_version,
                                   affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None),
                  fixture_sha256=hashlib.sha256((a.bundle/'fixture.json').read_bytes()).hexdigest(),
                  library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),
                  summary={s: {mode: stats([r['ms'] for r in rows if r['mode'] == mode and r['stratum'] == s])
                               for mode in ['python', 'native']} for s in sorted({r['stratum'] for r in rows})})
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    native.close()
    print(json.dumps({k: result[k] for k in ['summary', 'max_candidate_center_delta_px', 'environment']}), flush=True)


if __name__ == '__main__':
    main()
