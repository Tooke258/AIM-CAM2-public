"""One strict frame contract for new captures and historical continuous NV21.

History/event sampling is never silently promoted to a continuous sequence.
All time fields remain SDK read-return time, not exposure time.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from material_dataset import MaterialDataset, sha256_file
from roi_geometry import validate_roi


class ReplayDataset:
    def __init__(self, directory, allow_sparse=False):
        self.directory = Path(directory).resolve()
        review = self.directory/'intake-review.json'
        self.intake_review = json.loads(review.read_text(encoding='utf-8')) if review.exists() else {}
        self.material = None
        if (self.directory/'session.json').exists():
            self.material = MaterialDataset(self.directory, verify_hashes=True)
            self.roi = self.material.roi
            self.rows = self.material.rows
            self.files = [self.directory/n for n in ('session.json', 'frames.jsonl', 'frames.nv21')]
            if self.material.meta.get('sdk_reads_sha256'):
                self.files.append(self.directory/'sdk_reads.jsonl')
            self.kind = 'material-v1'
            self.continuous = True
            self.fps = self.material.meta['settings']['fps']
            self.raw_path = self.directory/'frames.nv21'
        else:
            summary = json.loads((self.directory/'summary.json').read_text(encoding='utf-8'))
            if summary.get('completed') is not True:
                raise ValueError('Historical acquisition did not complete')
            samples = read_jsonl(self.directory/'preview-samples.jsonl')
            observations = read_jsonl(self.directory/'observations.jsonl')
            self.roi = validate_roi(summary['config']['roi'])
            self.fps = summary['config']['fps_requested']
            self.raw_path = self.directory/'preview.raw'
            self.files = [self.directory/n for n in ('summary.json', 'preview-samples.jsonl', 'observations.jsonl', 'preview.raw')]
            full = (summary.get('frames') == len(observations) == len(samples)
                    and summary.get('capped_previews', 0) == 0
                    and all(s['frame'] == i == o['frame'] and s['source_ns'] == o['pts']
                            for i, (s, o) in enumerate(zip(samples, observations))))
            self.continuous = full
            self.kind = 'historical-continuous' if full else 'historical-sparse-events'
            observed = {r['frame']: r['pts'] for r in observations}
            self.rows = []
            for i, sample in enumerate(samples):
                if sample['preview_index'] != i or observed.get(sample['frame']) != sample['source_ns']:
                    raise ValueError('Historical frame ownership / timestamp mismatch')
                self.rows.append(dict(frame_id=sample['frame'], read_return_ns=sample['source_ns'],
                                      source_frame_id=None, exposure_timestamp_ns=None))
        self.count = len(self.rows)
        if not self.count:
            raise ValueError('Replay needs at least one saved frame')
        self.frame_bytes = self.roi[2]*self.roi[3]*3//2
        if self.raw_path.stat().st_size != self.count*self.frame_bytes:
            raise ValueError('Raw image bytes do not match frame count and ROI')
        previous = None
        for row in self.rows:
            pair = row['frame_id'], row['read_return_ns']
            if any(type(v) is not int or v < 0 for v in pair) or (previous is not None and (pair[0] <= previous[0] or pair[1] <= previous[1])):
                raise ValueError('Frame IDs and source timestamps must strictly increase')
            previous = pair
        if not self.continuous and not allow_sparse:
            raise ValueError('Sparse sampled images cannot be replayed as continuous tracking')
        h, w = self.roi[3], self.roi[2]
        self.raw = np.memmap(self.raw_path, np.uint8, mode='r', shape=(self.count, h*3//2, w))
        self.file_hashes = {p.name: sha256_file(p) for p in self.files}
        contract = dict(roi=self.roi, count=self.count, files=self.file_hashes, kind=self.kind)
        self.identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()

    def frames(self):
        if self.raw is None:
            raise RuntimeError('Replay dataset is closed')
        for i, row in enumerate(self.rows):
            yield dict(row), self.raw[i]

    def close(self):
        """Release Windows file mapping. Borrowed pixel views expire on close."""
        if self.raw is not None:
            raw, self.raw = self.raw, None
            raw._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def manifest(self):
        return dict(schema='aim-replay-input-v1', directory=str(self.directory), identity=self.identity,
                    roi_xywh=self.roi, source_size=[1920, 1080], frame_count=self.count,
                    requested_fps=self.fps, kind=self.kind, continuous_software_sequence=self.continuous,
                    file_sha256=self.file_hashes, intake_review=self.intake_review, timestamp_event='SDK read return',
                    independent_exposure_count_verified=False, exposure_timestamp_valid=False)

    def verify_unchanged(self):
        if any(sha256_file(path) != self.file_hashes[path.name] for path in self.files):
            raise ValueError('Input files changed during replay')
        return True


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def pixel_sha256(raw):
    return hashlib.sha256(memoryview(raw).cast('B')).hexdigest()


def statistics(values):
    if not values:
        return None
    a = np.asarray(values, float)
    return dict(n=len(a), mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max()))


def missing_runs(rows):
    runs = []
    start = None
    for i in range(len(rows)+1):
        missing = i < len(rows) and rows[i]['point_full'] is None
        if missing and start is None:
            start = i
        if not missing and start is not None:
            end = i-1
            before = rows[start-1] if start else None
            after = rows[i] if i < len(rows) else None
            runs.append(dict(first_frame=rows[start]['frame_id'], last_frame=rows[end]['frame_id'],
                             frames=end-start+1,
                             missing_timestamp_span_ms=(rows[end]['read_return_ns']-rows[start]['read_return_ns'])/1e6,
                             bounded_observation_gap_ms=(after['read_return_ns']-before['read_return_ns'])/1e6 if before and after else None,
                             leading=before is None, trailing=after is None))
            start = None
    return runs


def summarize_rows(rows):
    from collections import Counter
    runs = missing_runs(rows)
    current = sum(r['point_full'] is not None for r in rows)
    observed = [r for r in rows if r['point_full'] is not None]
    gaps = [(b['read_return_ns']-a['read_return_ns'])/1e6 for a, b in zip(observed, observed[1:])]
    return dict(frames=len(rows), current_observations=current,
                current_coverage=current/len(rows), states=dict(Counter(r['state'] for r in rows)),
                stages=dict(Counter(r['stage'] for r in rows)),
                missing_reasons=dict(Counter(r['reason'] for r in rows if r['point_full'] is None)),
                longest_missing_frames=max((r['frames'] for r in runs), default=0), missing_runs=runs,
                largest_gap_between_observations_ms=max(gaps, default=None),
                algorithm_only_pc_ms=statistics([r['algorithm_ms'] for r in rows]),
                frame_conversion_pc_ms=statistics([r['frame_conversion_ms'] for r in rows]),
                identity_correct_rate=None, glint_center_error_px=None,
                metric_note='Coverage is not correctness; PC postprocess timing excludes cached inference, camera, USB and display')
