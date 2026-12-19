"""Strict PC reader for lossless CAM2 material sessions; no board dependencies."""
import hashlib
import json
from pathlib import Path

import numpy as np

from roi_geometry import validate_roi


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


class MaterialDataset:
    def __init__(self, directory, verify_hashes=False):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory/'session.json').read_text(encoding='utf-8'))
        m = self.meta
        if m.get('schema') != 'aim-material-nv21-v1' or m.get('state') != 'complete':
            raise ValueError('Not a completed material session; check partial save on device')
        if m.get('source_size') != [1920, 1080] or m.get('pixel_format') != 'NV21':
            raise ValueError('Unsupported source geometry or pixel format')
        self.roi = validate_roi(m['settings']['roi'])
        self.count = m['frame_count']
        if type(self.count) is not int or self.count < 0:
            raise ValueError('Invalid frame count')
        self.frame_bytes = self.roi[2]*self.roi[3]*3//2
        if m['frame_bytes'] != self.frame_bytes or m['payload_bytes'] != self.count*self.frame_bytes:
            raise ValueError('Payload metadata does not match frame geometry')
        self.payload = self.directory/'frames.nv21'
        index_path = self.directory/'frames.jsonl'
        if self.payload.stat().st_size != self.count*self.frame_bytes:
            raise ValueError('Raw payload length mismatch')
        self.rows = [json.loads(line) for line in index_path.read_text(encoding='utf-8').splitlines()]
        if len(self.rows) != self.count:
            raise ValueError('Frame index count mismatch')
        previous = None
        for i, row in enumerate(self.rows):
            if (row['frame_id'] != i or row['offset_bytes'] != i*self.frame_bytes
                    or row['length_bytes'] != self.frame_bytes):
                raise ValueError('Frame index / raw offset mismatch')
            start, returned, copied = [row[k] for k in ('read_start_ns', 'read_return_ns', 'copy_done_ns')]
            if any(type(v) is not int for v in (start, returned, copied)) or not 0 <= start <= returned <= copied:
                raise ValueError('Invalid frame timing')
            if previous is not None and returned <= previous:
                raise ValueError('Non-increasing read-return timestamp')
            if row.get('source_frame_id') is not None or row.get('exposure_timestamp_ns') is not None:
                raise ValueError('This schema does not qualify source IDs or exposure timestamps')
            previous = returned
        if verify_hashes:
            for path, key in [(self.payload, 'payload_sha256'), (index_path, 'index_sha256')]:
                if sha256_file(path) != m[key]:
                    raise ValueError('SHA256 mismatch: ' + path.name)
        self.read_events = None
        if 'sdk_reads_sha256' in m:
            self._validate_read_audit(verify_hashes)

    def _validate_read_audit(self, verify_hashes):
        m=self.meta
        selection=m.get('selection',{})
        stride=selection.get('stride')
        source_count=selection.get('successful_sdk_reads')
        if type(stride) is not int or stride not in (1,2) or type(source_count) is not int or source_count<0:
            raise ValueError('Invalid SDK selection metadata')
        saved_fps=m['settings']['fps'];camera_fps=m['settings'].get('source_fps',0) or saved_fps
        if (camera_fps!=saved_fps*stride or selection.get('camera_fps_requested')!=camera_fps
                or selection.get('saved_fps_requested')!=saved_fps or selection.get('selected_frames')!=self.count
                or selection.get('intentional_skips')!=source_count-(source_count+stride-1)//stride
                or selection.get('unsaved_selected_reads')!=(source_count+stride-1)//stride-self.count):
            raise ValueError('Inconsistent SDK selection metadata')
        path=self.directory/'sdk_reads.jsonl'
        events=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(events)!=source_count:
            raise ValueError('SDK read audit count mismatch')
        previous=-1;saved=[]
        for i,event in enumerate(events):
            a,b=event.get('read_start_ns'),event.get('read_return_ns')
            if (event.get('sdk_read_index')!=i or any(type(v) is not int for v in (a,b))
                    or not 0<=a<=b or b<=previous):
                raise ValueError('Invalid SDK read audit timestamp/index')
            previous=b
            fid=event.get('saved_frame_id')
            if fid is None:
                expected='intentional_skip' if i%stride else 'selected_copy_failed'
                if event.get('decision')!=expected:
                    raise ValueError('SDK read skip decision mismatch')
                continue
            if type(fid) is not int or fid!=len(saved) or fid>=self.count or i%stride:
                raise ValueError('Invalid saved frame in SDK read audit')
            row=self.rows[fid]
            if (row.get('sdk_read_index')!=i or row['read_start_ns']!=a or row['read_return_ns']!=b
                    or event.get('decision')!='saved'):
                raise ValueError('Saved frame / SDK read timestamp mismatch')
            saved.append(i)
        if len(saved)!=self.count:
            raise ValueError('Saved SDK read count mismatch')
        if verify_hashes and sha256_file(path)!=m['sdk_reads_sha256']:
            raise ValueError('SHA256 mismatch: sdk_reads.jsonl')
        self.read_events=events

    def frames(self, stride=1):
        if type(stride) is not int or stride < 1:
            raise ValueError('Stride must be a positive integer')
        w, h = self.roi[2:]
        with self.payload.open('rb') as stream:
            for i in range(0, self.count, stride):
                stream.seek(i*self.frame_bytes)
                pixels = stream.read(self.frame_bytes)
                if len(pixels) != self.frame_bytes:
                    raise ValueError('Payload was truncated during reading')
                yield self.rows[i], np.frombuffer(pixels, np.uint8).reshape(h*3//2, w)

    def report(self):
        return dict(path=str(self.directory.resolve()), frames=self.count, roi=self.roi,
                    source_size=self.meta['source_size'], requested_fps=self.meta['settings']['fps'],
                    label=self.meta['settings']['label'], stop_reason=self.meta['stop_reason'],
                    capture_error=self.meta.get('capture_error'),
                    selection=self.meta.get('selection'),
                    requested_duration_completed=self.meta['requested_duration_completed'],
                    timing=self.meta.get('timing'), timestamp_event=self.meta['timestamp_event'],
                    exposure_timestamp_valid=False)
